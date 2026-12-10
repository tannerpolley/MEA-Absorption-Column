"""Symbolic commercial MEA capture-island costing in 2018 USD (issue #121)."""

from dataclasses import dataclass
from math import pi

import casadi as ca

from .accounts import (
    ACCOUNTS,
    ADMIN_LABOR_FRACTION,
    CHEMICAL_INVENTORY_TPC_FRACTION,
    COMPRESSION_ADDERS,
    ESCALATION_2021_TO_2018,
    HOURS_PER_YEAR,
    LVC_INSTALLED_ACCOUNTS,
    M3_PER_US_GAL,
    MAINTENANCE_FRACTION,
    MAINTENANCE_LABOR_SHARE,
    OTHER_OWNER_FRACTION,
    RAW_WATER_USD_PER_US_GAL,
    TAX_INSURANCE_FRACTION,
    TPC_FACTOR,
    CaptureIslandBoundary,
    EconomicBasis,
)
from .heat_exchangers import CW_COLD_K as _CW_COLD_K, CW_HOT_K as _CW_HOT_K, HXGeometry, HXStreams, dynamic_sizing

Scalar = float | ca.DM | ca.SX | ca.MX

_WASH_GAS_ACCOUNTS = ("1.6", "1.9", "1.13", "1.16", "55.1", "57.1")
_WASH_ACCOUNTS = (*_WASH_GAS_ACCOUNTS, "6.3", "7.3")
_SHARED_EQUIPMENT = ("19.3", "34.1", "35.1", "60.1", "61.1", "62.1")
_SHARED_SERVICES = (*(f"{i}.1" for i in range(22, 32)), "33.1")
_LEAN_FLOW_ACCOUNTS = ("18.3", "51.1", "52.1", "53.1", "54.1", "58.1", "59.1")
_GPM_PER_M3_S = 60.0 / M3_PER_US_GAL
_ACFM_PER_M3_S = 60.0 / 0.3048**3
_W_PER_HP = 745.70
_CW_DT = _CW_HOT_K - _CW_COLD_K
_CW_W_PER_M3_S = 996.38 * 4181.47 * _CW_DT
_CW_MAKEUP_FRACTION = 0.008 * _CW_DT / 5.5 * (1 + 1 / 3) + 0.00001
_CW_FAN_AND_PUMP_W_PER_GPM = (4_580_000 + 2_370_000) / 223629.5473
_CW_TREATMENT_USD_PER_DAY_PER_GPM = 10.2 * 550 / 4773
CO2_KG_MOL = 0.04401
_DESIGN_BASIS = EconomicBasis()
_DESIGN_BOUNDARY = CaptureIslandBoundary()
# Common 185 kPa saturated reference, 223619.8061 kg/h captured CO₂, four trains (#133).
COMPRESSION_TEG_REFERENCE_KG_H = 277.94089192154877
COMPRESSION_COOLER_REFERENCE_W = 12502204.440060973
COMPRESSION_MOTOR_EFFICIENCY = .95
HX_ACCOUNTS = {"cross_hx": "9.3", "reboiler": "13.3", "condenser": "12.3", "trim_cooler": "16.3"}
FIXED_HX_U = {"cross_hx": 1000., "reboiler": 1050., "condenser": 375., "trim_cooler": 850.}


@dataclass(frozen=True)
class CompressionObservables:
    """Per-train solved power, positive heat duties and dryer water removal."""

    shaft_work_w: Scalar
    intercooler_reject_w: Scalar
    aftercooler_reject_w: Scalar
    teg_water_removed_kg_s: Scalar
    teg_regeneration_w: Scalar
    teg_reject_w: Scalar


@dataclass(frozen=True)
class PretreatmentObservables:
    """Optional per-train wash sizing, DCC/wash cooling load and DCC pump power."""

    absorber_offgas_kg_s: Scalar
    cooling_load_w: Scalar
    dcc_pump_power_w: Scalar


@dataclass(frozen=True)
class IntercoolerObservables:
    """Per-train absorber side-loop temperatures, signed duty and operating draw."""

    inlet_k: Scalar
    return_k: Scalar
    duty_w: Scalar
    draw_m3_s: Scalar


@dataclass(frozen=True)
class LeanVaporObservables:
    """Per-train LVC utilities and sizes on the active split."""

    lean_hot_k: Scalar
    shaft_work_w: Scalar
    boost_work_w: Scalar
    liquid_m3_s: Scalar
    drum_m3: Scalar
    compressor_cost_multiplier: float = 1.


@dataclass(frozen=True)
class CostObservables:
    """Per-train EO scalars. Positive reboiler/cross-HX and negative cooling duties.

    Use solved stream volumes: rich at absorber bottom, lean before makeup,
    and flue gas at blower suction. The trim inlet temperature is after water
    makeup. Supply the solved rich cross-HX pressure as `rich_hx_pa`;
    omitting it uses the original hydraulic head estimate.
    """

    dry_co2_mol_s: Scalar
    flue_gas_m3_s: Scalar
    rich_solvent_m3_s: Scalar
    lean_solvent_m3_s: Scalar
    rich_density_kg_m3: Scalar
    lean_density_kg_m3: Scalar
    lean_mea_kg_s: Scalar
    absorber_bottom_pa: Scalar
    absorber_top_pa: Scalar
    reboiler_pa: Scalar
    reboiler_duty_w: Scalar
    cross_hx_duty_w: Scalar
    condenser_duty_w: Scalar
    trim_duty_w: Scalar
    reboiler_k: Scalar
    rich_hot_k: Scalar
    rich_absorber_k: Scalar
    lean_cold_k: Scalar
    overhead_vapor_k: Scalar
    condenser_k: Scalar
    trim_inlet_k: Scalar
    lean_inlet_k: Scalar
    pretreatment: PretreatmentObservables | None = None
    rich_hx_pa: Scalar | None = None
    compression: CompressionObservables | None = None
    intercoolers: tuple[IntercoolerObservables, ...] = ()
    lean_vapor: LeanVaporObservables | None = None
    rich_split_fraction: Scalar | None = None
    hx_geometry: HXGeometry | None = None
    hx_streams: HXStreams | None = None
    mea_degradation: dict[str, Scalar] | None = None


def _guard_approach(d: Scalar) -> Scalar:
    """Extend a terminal difference below 1 K with matching first and second derivatives."""
    t = ca.fmin(d - 1, 0)
    return ca.if_else(d >= 1, d, 1 / (1 - t + t**2))


def _guard_positive(x: Scalar, scale: float) -> Scalar:
    """C²-smooth strictly positive extension below `scale`, exact identity for `x >= scale`."""
    t = ca.fmin((x - scale) / scale, 0)
    return ca.if_else(x >= scale, x, scale / (1 - t + t**2))


def smooth_lmtd(a: Scalar, b: Scalar) -> Scalar:
    """C² logarithmic mean with guarded trial approaches and a smooth equality limit."""
    a, b = _guard_approach(a), _guard_approach(b)
    x = (a - b) / (a + b)
    x2 = x * x
    lower, upper = 5e-4, 1e-3
    series = 1 - x2 / 3 - 4 * x2**2 / 45 - 44 * x2**3 / 945
    # Keep the inactive exact branch differentiable at equality.
    exact_x = ca.if_else(ca.fabs(x) <= lower, lower, x)
    exact = exact_x / ca.atanh(exact_x)
    t = ca.fmin(1, ca.fmax(0, (ca.fabs(x) - lower) / (upper - lower)))
    blend = t**3 * (10 - 15 * t + 6 * t**2)
    return (a + b) / 2 * (series + blend * (exact - series))


def account_bec_tpc(account_id: str, size: Scalar) -> tuple[Scalar, Scalar]:
    """Return a FEED account's BEC and TPC, in 2018 USD and catalog sizing units."""
    account = ACCOUNTS[account_id]
    bec = (account.bec_reference_usd_2021 * ESCALATION_2021_TO_2018
           * (size / account.reference_size) ** account.exponent)
    return bec, bec * TPC_FACTOR


def _compression_tpc(hp, capture_kg_h):
    sizes = (hp, capture_kg_h, capture_kg_h / 0.45359237)
    return {
        account_id: cost * (size / reference_size) ** exponent
        for (account_id, (cost, reference_size, exponent)), size
        in zip(COMPRESSION_ADDERS.items(), sizes, strict=True)
    }


def equipment_sizing(
    o: CostObservables, H_a: Scalar, D_a: Scalar, H_s: Scalar, D_s: Scalar, *,
    basis: EconomicBasis = _DESIGN_BASIS, boundary: CaptureIslandBoundary = _DESIGN_BOUNDARY,
) -> tuple[dict[str, Scalar], dict[str, Scalar], Scalar]:
    """Return account sizes, plant-wide auxiliary powers (W), and total CW load (W)."""
    sizes, power, cw_load, _ = _equipment_sizing(o, H_a, D_a, H_s, D_s, basis, boundary)
    return sizes, power, cw_load


def _equipment_sizing(o, H_a, D_a, H_s, D_s, basis, boundary):
    if boundary.idaes_replay_mode:
        raise ValueError("Pass frozen IDAES sizing inputs to idaes_replay_totals.")
    n = basis.n_trains
    capture_kg_h = o.dry_co2_mol_s * CO2_KG_MOL * 3600
    plant_mea_kg_h = n * capture_kg_h / 1000 * basis.mea_kg_t_co2
    if o.mea_degradation is not None:
        loss = o.mea_degradation
        plant_mea_kg_h = _guard_positive(n * 3600 * (loss["thermal_kg_s_train"] + loss["oxidative_kg_s_train"]), 1e-6)
    fg_acfm = o.flue_gas_m3_s * _ACFM_PER_M3_S
    rich_gpm = o.rich_solvent_m3_s * _GPM_PER_M3_S
    lean_gpm = o.lean_solvent_m3_s * _GPM_PER_M3_S
    abs_volume = pi / 4 * D_a**2 * (H_a + boundary.H_w)
    strip_volume = pi / 4 * D_s**2 * H_s

    steam_approach = 424.15 - o.reboiler_k
    q_desuperheat = o.reboiler_duty_w / 7.9
    reboiler_area = (
        q_desuperheat / smooth_lmtd(581.15 - o.reboiler_k, steam_approach)
        + (o.reboiler_duty_w - q_desuperheat) / _guard_approach(steam_approach)
    ) / FIXED_HX_U["reboiler"]

    efficiency = 0.75 * 0.95
    lean_hot_k = o.reboiler_k if o.lean_vapor is None else o.lean_vapor.lean_hot_k
    hx_duty = o.cross_hx_duty_w
    if o.lean_vapor is not None or o.rich_split_fraction is not None:
        hx_duty = _guard_positive(hx_duty, 1e-3)
    rich_hx_pa = o.rich_hx_pa
    if rich_hx_pa is None:
        rich_hx_pa = o.reboiler_pa + o.rich_density_kg_m3 * 9.80665 * H_s + 25_000 + 30_000 + 50_000
    rich_head = rich_hx_pa - o.absorber_bottom_pa
    lean_head = (o.absorber_top_pa - o.reboiler_pa + o.lean_density_kg_m3 * 9.80665 * H_a
                 + 25_000 + 25_000 + 30_000)
    # Smooth positive head with a 1 Pa joining scale, negligible on pump scales.
    lean_head = (lean_head + ca.sqrt(lean_head**2 + 1)) / 2
    power = {
        "blower": n * o.flue_gas_m3_s * (o.absorber_bottom_pa + 5000 - 105_000) / efficiency,
        "rich_pump": n * o.rich_solvent_m3_s * rich_head / efficiency,
        "lean_pump": n * o.lean_solvent_m3_s * lean_head / efficiency,
        "reflux_pump": n * capture_kg_h / 290676 * 21_277,
        "lean_pump_2": n * lean_gpm / 21166 * 1_071_350,
    }
    sizes = {
        "1.3": power["blower"] / (n * _W_PER_HP),
        "2.3": 1.325 * abs_volume, "3.3": abs_volume,
        "8.3": 1.1 * rich_gpm, "15.3": 1.1 * lean_gpm,
        "9.3": hx_duty / (FIXED_HX_U["cross_hx"] * smooth_lmtd(
            lean_hot_k - o.rich_hot_k, o.lean_cold_k - o.rich_absorber_k)),
        "10.3": 1.325 * strip_volume, "11.3": strip_volume,
        "12.3": -o.condenser_duty_w / (FIXED_HX_U["condenser"] * smooth_lmtd(
            o.overhead_vapor_k - _CW_HOT_K, o.condenser_k - _CW_COLD_K)),
        "13.3": reboiler_area,
        "14.3": capture_kg_h, "50.3": capture_kg_h, "65.1": capture_kg_h,
        "16.3": -o.trim_duty_w / (FIXED_HX_U["trim_cooler"] * smooth_lmtd(
            o.trim_inlet_k - _CW_HOT_K, o.lean_inlet_k - _CW_COLD_K)),
        # IDAES sizes each train's reclaimer on the plant-wide purchase rate.
        "17.3": plant_mea_kg_h, "56.1": o.reboiler_duty_w / 1e6,
        **dict.fromkeys(_LEAN_FLOW_ACCOUNTS, lean_gpm),
        "19.3": n * lean_gpm, "35.1": n * lean_gpm,
        "34.1": n * fg_acfm, "60.1": n * fg_acfm, "62.1": n * fg_acfm,
        "61.1": n * lean_gpm,
    }
    exchanger_details = None
    if o.hx_geometry is not None:
        exchanger_details = dynamic_sizing(o, o.hx_geometry, smooth_lmtd)
        sizes.update({HX_ACCOUNTS[name]: rated["area_m2"] for name, rated in exchanger_details.items()})
        sizes["56.1"] = _guard_positive(sizes["56.1"], 1e-9)
    cw_load = -n * (o.condenser_duty_w + o.trim_duty_w)
    if o.lean_vapor is not None:
        lvc = o.lean_vapor
        sizes.update(lvc_drum=_guard_positive(lvc.drum_m3, 1e-2),
                     lvc_compressor=_guard_positive(lvc.shaft_work_w, 1.) / COMPRESSION_MOTOR_EFFICIENCY,
                     lvc_lean_booster=1.1 * _guard_positive(lvc.liquid_m3_s, 1e-9) * _GPM_PER_M3_S)
        power.update(lvc_compressor=n * sizes["lvc_compressor"],
                     lvc_lean_booster=n * _guard_positive(lvc.boost_work_w, 1e-6) / COMPRESSION_MOTOR_EFFICIENCY)
    for stage, ic in enumerate(o.intercoolers, 1):
        cooling_w = _guard_positive(-ic.duty_w, 1e-3)
        draw_m3_s = _guard_positive(ic.draw_m3_s, 1e-9)
        sizes[f"4.3.{stage}"] = cooling_w / (850 * smooth_lmtd(ic.inlet_k - _CW_HOT_K, ic.return_k - _CW_COLD_K))
        sizes[f"5.3.{stage}"] = 1.1 * draw_m3_s * _GPM_PER_M3_S
        # Same-elevation side loop: 25 kPa exchanger plus 30 kPa line allowance.
        power[f"intercooler_pump_{stage}"] = n * draw_m3_s * 55_000 / efficiency
        cw_load += n * cooling_w
    if boundary.include_wash_and_pretreatment:
        pre = o.pretreatment
        if pre is None:
            raise ValueError("Wash/DCC costing requires per-train PretreatmentObservables.")
        sizes.update(dict.fromkeys(_WASH_GAS_ACCOUNTS, fg_acfm))
        sizes["6.3"] = 1.1 * pre.absorber_offgas_kg_s / 1000 * _GPM_PER_M3_S
        sizes["7.3"] = 20 * fg_acfm / 930909
        power.update(dcc_pump=n * pre.dcc_pump_power_w, wash_pump=n * 71_000 * fg_acfm / 930909)
        cw_load += n * pre.cooling_load_w
    sizes.update(dict.fromkeys(_SHARED_SERVICES, sum(power.values()) / 1000))
    if boundary.include_compression_drying and o.compression is not None:
        comp = o.compression
        power["compression"] = n * comp.shaft_work_w / COMPRESSION_MOTOR_EFFICIENCY
        cw_load += n * (comp.intercooler_reject_w + comp.aftercooler_reject_w + comp.teg_reject_w)
    elif boundary.include_compression_drying:
        ratio = n * capture_kg_h / COMPRESSION_ADDERS["5.5"][1]
        power["compression"] = _W_PER_HP * COMPRESSION_ADDERS["5.4"][1] * ratio
        cw_load += 4 * 16_058_955 * ratio
    return sizes, power, cw_load, exchanger_details


def _equipment_ledger(sizes, n_trains, lean_vapor=None):
    bec, tpc = {}, {}
    for account, size in sizes.items():
        if account in LVC_INSTALLED_ACCOUNTS:
            installed, reference, exponent = LVC_INSTALLED_ACCOUNTS[account]
            tpc[account] = installed * (size / reference)**exponent
            if account == "lvc_compressor":
                tpc[account] *= lean_vapor.compressor_cost_multiplier
        else:
            bec[account], tpc[account] = account_bec_tpc("15.3" if account == "lvc_lean_booster" else account, size)
    per_train = sum(cost for account, cost in tpc.items()
                    if account not in (*_SHARED_EQUIPMENT, *_SHARED_SERVICES))
    removal_equipment = n_trains * per_train + sum(tpc[k] for k in _SHARED_EQUIPMENT)
    bec["32.1"], tpc["32.1"] = account_bec_tpc("32.1", removal_equipment)
    return {
        "bec_usd": bec, "tpc_usd": tpc,
        "ccs_tpc_per_train_usd": per_train,
        "removal_system_equipment_tpc_usd": removal_equipment,
        "removal_system_tpc_usd": removal_equipment + tpc["32.1"] + sum(tpc[k] for k in _SHARED_SERVICES),
    }


def _fixed_om(tpc, operating_labor):
    maintenance_labor = tpc * MAINTENANCE_FRACTION * MAINTENANCE_LABOR_SHARE
    maintenance_materials = tpc * MAINTENANCE_FRACTION * (1 - MAINTENANCE_LABOR_SHARE)
    labor = (operating_labor + maintenance_labor) * (1 + ADMIN_LABOR_FRACTION)
    return labor, maintenance_materials, labor + tpc * TAX_INSURANCE_FRACTION


def _capital(toc, fcf, tasc_toc_factor):
    tasc = toc * tasc_toc_factor
    return {"toc_usd": toc, "tasc_usd": tasc, "annualized_capital_usd": fcf * tasc}


def capture_island_cost(
    observables: CostObservables, H_a: Scalar, D_a: Scalar, H_s: Scalar, D_s: Scalar, *,
    basis: EconomicBasis = _DESIGN_BASIS, boundary: CaptureIslandBoundary = _DESIGN_BOUNDARY,
) -> dict:
    """Build the annual and per-tonne cost ledger from metre-scale geometry.

    Minimize `c_cap_usd_per_t` in the EO problem. Individual account costs
    use the catalog's per-train or shared basis; annual costs and totals
    include all trains.
    """
    sizes, power, cw_load, exchangers = _equipment_sizing(observables, H_a, D_a, H_s, D_s, basis, boundary)
    n = basis.n_trains
    hours = HOURS_PER_YEAR * basis.capacity_factor
    capture_kg_h = n * observables.dry_co2_mol_s * CO2_KG_MOL * 3600
    annual_capture_t = capture_kg_h / 1000 * hours
    fill = 5 * 3600 * n * observables.lean_mea_kg_s * basis.mea_usd_kg
    ledger = _equipment_ledger(sizes, n, observables.lean_vapor)
    comp = observables.compression if boundary.include_compression_drying else None
    if comp is not None:
        drivers = {
            "5.4": (n * comp.shaft_work_w / _W_PER_HP, COMPRESSION_ADDERS["5.4"][1]),
            "5.5": (n * 3600 * comp.teg_water_removed_kg_s, COMPRESSION_TEG_REFERENCE_KG_H),
            "5.12": (n * comp.aftercooler_reject_w, COMPRESSION_COOLER_REFERENCE_W),
        }
        compression = {k: COMPRESSION_ADDERS[k][0] * (size / reference) ** COMPRESSION_ADDERS[k][2]
                       for k, (size, reference) in drivers.items()}
    else:
        compression = (_compression_tpc(power["compression"] / _W_PER_HP, capture_kg_h)
                       if boundary.include_compression_drying else {})
    removal_tpc = ledger["removal_system_tpc_usd"] + fill
    tpc = removal_tpc + sum(compression.values())
    operating_labor = basis.operators_per_shift * basis.labor_usd_h * (1 + basis.labor_burden) * HOURS_PER_YEAR
    labor, materials, fixed = _fixed_om(tpc, operating_labor)

    cw_m3_s = cw_load / _CW_W_PER_M3_S
    raw_water_m3_s = cw_m3_s * _CW_MAKEUP_FRACTION
    if basis.cooling_water_usd_m3 is None:
        cw_chem = raw_water_m3_s * _GPM_PER_M3_S * _CW_TREATMENT_USD_PER_DAY_PER_GPM / 24
        cw_water = raw_water_m3_s * 3600 * basis.raw_water_usd_m3
        power["cooling_water"] = cw_m3_s * _GPM_PER_M3_S * _CW_FAN_AND_PUMP_W_PER_GPM
        cw_hourly = cw_water + cw_chem
    else:
        cw_chem = 0
        cw_hourly = cw_m3_s * 3600 * basis.cooling_water_usd_m3
    mea_hourly = basis.mea_usd_kg * basis.mea_kg_t_co2 * capture_kg_h / 1000
    degradation = observables.mea_degradation
    if degradation is not None:
        mea_hourly = (basis.mea_usd_kg * n * 3600
                      * (degradation["thermal_kg_s_train"] + degradation["oxidative_kg_s_train"]))
    variable_hourly = {
        "steam": 3.6 * basis.steam_usd_gj * n * observables.reboiler_duty_w / 1e6,
        "electricity": basis.electricity_usd_mwh * sum(power.values()) / 1e6,
        "cooling_water": cw_hourly,
        "mea": mea_hourly,
    }
    if comp is not None:
        variable_hourly["steam"] += 3.6 * basis.steam_usd_gj * n * comp.teg_regeneration_w / 1e6
    startup = HOURS_PER_YEAR * (sum(variable_hourly.values()) / 12 + (cw_chem + mea_hourly) / 6)
    toc = tpc * (1 + OTHER_OWNER_FRACTION + CHEMICAL_INVENTORY_TPC_FRACTION) + labor / 2 + materials / 12 + startup
    capital = _capital(toc, basis.fcf, basis.tasc_toc_factor)
    annual = {
        "capital": capital["annualized_capital_usd"],
        "fixed_om": fixed,
        "maintenance_materials": basis.capacity_factor * materials,
        **{name: hours * rate for name, rate in variable_hourly.items()},
    }
    cost_per_t = {key: value / annual_capture_t for key, value in annual.items()}
    return {
        **ledger, **capital, "tpc_total_usd": tpc, "initial_mea_fill_usd": fill,
        "removal_5_1_tpc_usd": removal_tpc,
        "compression_tpc_usd": compression, "sizes": sizes, "auxiliary_power_w": power,
        "cooling_water_load_w": cw_load, "cooling_water_m3_s": cw_m3_s,
        "raw_water_m3_s": raw_water_m3_s,
        "annual_capture_t": annual_capture_t, "annual_cost_usd": annual, "cost_per_t": cost_per_t,
        "c_cap_usd_per_t": sum(annual.values()) / annual_capture_t,
        **({"heat_exchangers": exchangers} if exchangers is not None else {}),
        **({"mea_degradation": {
            **degradation, "reclaimer_driver_kg_h_plant_applied_per_train": sizes["17.3"],
            **{f"{kind}_usd_t": degradation[f"{kind}_kg_t"] * basis.mea_usd_kg
               for kind in ("thermal", "oxidative", "total")},
        }} if degradation is not None else {}),
    }


@dataclass(frozen=True)
class IdaesReplayInputs:
    """Frozen IDAES account sizes and integrated-plant O&M drivers.

    Capture flow, fill, compression and host TPC are whole-plant quantities.
    DCC and condenser duties and train equipment loads are per train.
    Compressor cooling follows the upstream negative-duty convention.
    """

    sizes: dict[str, float]
    absorber_height_m: float
    absorber_diameter_m: float
    wash_height_m: float
    capture_kg_h: float
    initial_mea_fill_kg: float
    compressor_hp: float
    compressor_cooling_w: float
    compressor_power_w: float
    host_equipment_tpc_usd: dict[str, float]
    host_equipment_nocap_tpc_usd: dict[str, float]
    mea_kg_t_co2: float
    gas_mmbtu_h: float
    trains: int
    steam_fraction: float
    dcc_duty_w: float
    condenser_duty_w: float
    blower_power_w: float
    dcc_pump_power_w: float
    rich_pump_power_w: float
    lean_pump_power_w: float


def _replay_process(inputs: IdaesReplayInputs) -> dict:
    """Replay the host and capture auxiliary expressions from mea-flowsheet@4474496."""
    # Keep the historical signed compressor contribution in the tower duty.
    capture_cooling = -inputs.trains * (inputs.dcc_duty_w + inputs.condenser_duty_w)
    capture_cooling += inputs.compressor_cooling_w
    steam_fraction = inputs.steam_fraction
    host_condenser_w = (1301.66 - 1139.70 * steam_fraction) * 1e6 * 1055.056 / 3600
    tower_duty = capture_cooling + 146e9 / 3600 + host_condenser_w
    circulation = tower_duty / _CW_W_PER_M3_S * _GPM_PER_M3_S
    withdrawal = circulation * _CW_MAKEUP_FRACTION
    wash_kw = inputs.sizes["1.6"] / 930909 * 71
    reflux_kw = inputs.capture_kg_h / inputs.trains / 290676 * 21.277
    second_lean_pump_kw = inputs.sizes["18.3"] / 21166 * 1071.35
    supplied_train_kw = (inputs.blower_power_w + inputs.dcc_pump_power_w
                         + inputs.rich_pump_power_w + inputs.lean_pump_power_w) / 1000
    capture_aux_kw = inputs.trains * (supplied_train_kw + wash_kw + reflux_kw + second_lean_pump_kw)
    compression_kw = inputs.compressor_power_w / 1000
    host_aux_kw = 1020 + 170 + 4830 + 2 + 200 + 2200 + 570
    aux_kw = (capture_aux_kw + compression_kw + host_aux_kw + withdrawal / 4773 * 430
              + circulation * _CW_FAN_AND_PUMP_W_PER_GPM / 1000)
    gross_kw = 1000 * (469.56 + 0.987186 * (119.564 - 106.134 * steam_fraction + 54.54 + 85.51))
    return {
        "capture_compression_cooling_w": capture_cooling,
        "cooling_tower_duty_w": tower_duty,
        "circulation_gpm": circulation,
        "raw_water_gpm": withdrawal,
        "aux_load_ccs_kw": capture_aux_kw,
        "aux_load_compression_kw": compression_kw,
        "aux_load_kw": aux_kw,
        "plant_gross_power_kw": gross_kw,
        "plant_net_power_mw": (gross_kw - aux_kw) / 1000,
    }


_IDAES_REPLAY_BOUNDARY = CaptureIslandBoundary(
    include_wash_and_pretreatment=True, include_compression_drying=True, idaes_replay_mode=True,
)


def idaes_replay_totals(
    inputs: IdaesReplayInputs, *, boundary: CaptureIslandBoundary = _IDAES_REPLAY_BOUNDARY,
) -> dict:
    """Replay IDAES B31B equipment and both NGCC QGESS reporting bases.

    Boundary variants hold the supplied host and water/power drivers fixed.
    See the B31B fixture for the exact upstream equations and frozen basis.
    """
    if not boundary.idaes_replay_mode:
        raise ValueError("Set idaes_replay_mode to replay frozen IDAES inputs.")
    sizes = {k: value for k, value in inputs.sizes.items()
             if boundary.include_wash_and_pretreatment or k not in _WASH_ACCOUNTS}
    if boundary.H_w != inputs.wash_height_m:
        ratio = (inputs.absorber_height_m + boundary.H_w) / (inputs.absorber_height_m + inputs.wash_height_m)
        for k in ("2.3", "3.3"):
            sizes[k] *= ratio
    ledger = _equipment_ledger(sizes, inputs.trains)
    compression = (_compression_tpc(inputs.compressor_hp, inputs.capture_kg_h)
                   if boundary.include_compression_drying else {})
    basis = _DESIGN_BASIS
    fill = inputs.initial_mea_fill_kg * basis.mea_usd_kg
    removal_tpc = ledger["removal_system_tpc_usd"] + fill
    cleanup_tpc = removal_tpc + sum(compression.values())
    host_tpc = sum(inputs.host_equipment_tpc_usd.values())
    host_nocap_tpc = sum(inputs.host_equipment_nocap_tpc_usd.values())
    tpc = host_tpc + cleanup_tpc
    process = _replay_process(inputs)
    # The capture block treats the gross kW number as its nameplate MW value.
    capture_ratio = process["plant_net_power_mw"] / process["plant_gross_power_kw"]
    # QGESS keeps the existing net_power variable even when passed the separate 727 MW value.
    no_capture_ratio = process["plant_net_power_mw"] / 740
    # Pyomo's Pint year is 365.25 days. QGESS uses a literal 8760 h for labor.
    days = 365.25
    glycol_gal_day = (394 * inputs.capture_kg_h / (493588 * 0.45359237)
                      if boundary.include_compression_drying else 0.0)
    no_capture_resources = {
        "natural_gas": 205630 * 22500 * 1e-6 * 4.42 * 24 * days,
        "water": 2902 * RAW_WATER_USD_PER_US_GAL * 60 * 24 * days,
        "water_treatment_chemicals": 6.22 * 550 * days,
        "SCR_catalyst": 3.10 * 150 * days,
        "ammonia": 3.5 * 300 * days,
        "SCR_catalyst_waste": 3.10 * 2.50 * days,
    }
    raw_water_gpm = process["raw_water_gpm"]
    capture_resources = {
        **no_capture_resources,
        "natural_gas": inputs.gas_mmbtu_h * 4.42 * 24 * days,
        "water": raw_water_gpm * RAW_WATER_USD_PER_US_GAL * 60 * 24 * days,
        "water_treatment_chemicals": raw_water_gpm * _CW_TREATMENT_USD_PER_DAY_PER_GPM * days,
        "solvent": inputs.mea_kg_t_co2 * inputs.capture_kg_h / 1000 * basis.mea_usd_kg * 24 * days,
        "triethylene_glycol": glycol_gal_day * 6.80 * days,
        "triethylene_glycol_waste": glycol_gal_day * 0.35 * days,
        "amine_purification_unit waste": 6.11 * 38 * days,
        "thermal_reclaimer_unit_waste": 0.543 * 38 * days,
    }
    return {
        **ledger, "sizes": sizes, "initial_mea_fill_usd": fill,
        "compression_tpc_usd": compression,
        "compression_cooling_load_w": -inputs.compressor_cooling_w if compression else 0.0,
        "removal_5_1_tpc_usd": removal_tpc, "flue_gas_cleanup_tpc_usd": cleanup_tpc,
        "host_tpc_usd": host_tpc, "host_tpc_nocap_usd": host_nocap_tpc,
        "integrated_plant_tpc_usd": tpc, "process": process,
        **_replay_annual_costs(tpc, basis.operators_per_shift, capture_ratio, capture_resources),
        "no_capture": _replay_annual_costs(host_nocap_tpc, 5, no_capture_ratio, no_capture_resources),
    }


def _replay_annual_costs(tpc, operators, net_to_nameplate, resources):
    basis = _DESIGN_BASIS
    operating_labor = operators * basis.labor_usd_h * (1 + basis.labor_burden) * HOURS_PER_YEAR
    labor, materials, fixed = _fixed_om(tpc, operating_labor)
    materials *= net_to_nameplate / basis.capacity_factor
    nonfuel = sum(resources.values()) - resources["natural_gas"]
    waste = sum(cost for name, cost in resources.items() if "waste" in name)
    chemical_inventory = sum(resources.get(name, 0) for name in (
        "water_treatment_chemicals", "solvent", "ammonia", "triethylene_glycol"))
    six_month_chemicals = (chemical_inventory + resources["SCR_catalyst"]) / 2
    fuel_inventory = resources["natural_gas"] * 2.25 / 12
    owner_costs = {
        "six_month_labor": labor / 2,
        "chemical_inventory": chemical_inventory / 6 + CHEMICAL_INVENTORY_TPC_FRACTION * tpc,
        "one_month_maintenance_materials": materials / 12,
        "one_month_nonfuel": nonfuel / 12,
        "one_month_waste": waste / 12,
        "fuel_inventory": fuel_inventory,
        "six_month_chemicals": six_month_chemicals,
        "land": 300_000,
        "other": OTHER_OWNER_FRACTION * tpc,
    }
    capital = _capital(tpc + sum(owner_costs.values()), basis.fcf, basis.tasc_toc_factor)
    # The upstream LCOE report backs these amounts out of raw annualized Cost.
    adjusted_annualized = capital["annualized_capital_usd"] - basis.fcf * basis.tasc_toc_factor * (
        fuel_inventory * 2 / 2.25 + chemical_inventory / 2)
    variable = sum(resources.values()) + materials
    return {
        **capital, "plant_tpc_usd": tpc, "owner_costs_usd": owner_costs,
        "maintenance_materials_full_load_usd_per_year": materials,
        "adjusted_annualized_capital_usd": adjusted_annualized,
        "fixed_om_usd_per_year": fixed, "variable_om_usd_per_year": variable * basis.capacity_factor,
        "variable_om_full_load_usd_per_year": variable, "variable_resources_full_load_usd_per_year": resources,
    }
