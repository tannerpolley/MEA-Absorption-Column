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
    MAINTENANCE_FRACTION,
    MAINTENANCE_LABOR_SHARE,
    OTHER_OWNER_FRACTION,
    TAX_INSURANCE_FRACTION,
    TPC_FACTOR,
    CaptureIslandBoundary,
    EconomicBasis,
)

Scalar = float | ca.DM | ca.SX | ca.MX

_WASH_GAS_ACCOUNTS = ("1.6", "1.9", "1.13", "1.16", "55.1", "57.1")
_WASH_ACCOUNTS = (*_WASH_GAS_ACCOUNTS, "6.3", "7.3")
_SHARED_EQUIPMENT = ("19.3", "34.1", "35.1", "60.1", "61.1", "62.1")
_SHARED_SERVICES = (*(f"{i}.1" for i in range(22, 32)), "33.1")
_LEAN_FLOW_ACCOUNTS = ("18.3", "51.1", "52.1", "53.1", "54.1", "58.1", "59.1")
_GPM_PER_M3_S = 60.0 / 0.003785411784
_ACFM_PER_M3_S = 60.0 / 0.3048**3
_W_PER_HP = 745.70
_CW_COLD_K, _CW_HOT_K = 289.15, 300.15
_CW_DT = _CW_HOT_K - _CW_COLD_K
_CW_W_PER_M3_S = 996.38 * 4181.47 * _CW_DT
_CO2_KG_MOL = 0.04401
_MEA_MAKEUP_KG_M3 = 1012.0  # neat liquid MEA, approximately at ambient temperature
_DESIGN_BASIS = EconomicBasis()
_DESIGN_BOUNDARY = CaptureIslandBoundary()


@dataclass(frozen=True)
class PretreatmentObservables:
    """Optional per-train wash sizing, DCC/wash cooling load and DCC pump power."""

    absorber_offgas_kg_s: Scalar
    cooling_load_w: Scalar
    dcc_pump_power_w: Scalar


@dataclass(frozen=True)
class CostObservables:
    """Per-train EO scalars. Positive reboiler/cross-HX and negative cooling duties.

    Use solved stream volumes: rich at absorber bottom, lean before makeup,
    and flue gas at blower suction. The trim inlet temperature is after water
    makeup. The NLP supplies strictly positive HX terminal differences and
    operates in the commercial positive-flow domain.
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


def smooth_lmtd(a: Scalar, b: Scalar) -> Scalar:
    """Logarithmic mean for positive terminal differences, including equality."""
    x = (a - b) / (a + b)
    x2 = x * x
    near = x2 < 1e-6
    series = (a + b) / 2 * (1 - x2 / 3 - 4 * x2**2 / 45)
    # Guard the inactive denominator too, for expanded SX derivatives at a = b.
    log_ratio = ca.log(ca.if_else(near, 2.0, ca.fmax(a, b) / ca.fmin(a, b)))
    return ca.if_else(near, series, ca.fabs(a - b) / log_ratio)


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
    if boundary.idaes_replay_mode:
        raise ValueError("Pass frozen IDAES sizing inputs to idaes_replay_totals.")
    n = basis.n_trains
    capture_kg_h = o.dry_co2_mol_s * _CO2_KG_MOL * 3600
    mea_kg_h = capture_kg_h / 1000 * basis.mea_kg_t_co2
    fg_acfm = o.flue_gas_m3_s * _ACFM_PER_M3_S
    rich_gpm = o.rich_solvent_m3_s * _GPM_PER_M3_S
    lean_gpm = o.lean_solvent_m3_s * _GPM_PER_M3_S
    abs_volume = pi / 4 * D_a**2 * (H_a + boundary.H_w)
    strip_volume = pi / 4 * D_s**2 * H_s

    steam_approach = 424.15 - o.reboiler_k
    q_desuperheat = o.reboiler_duty_w / 7.9
    reboiler_area = (
        q_desuperheat / smooth_lmtd(581.15 - o.reboiler_k, steam_approach)
        + (o.reboiler_duty_w - q_desuperheat) / steam_approach
    ) / 1050

    efficiency = 0.75 * 0.95
    rich_head = (o.reboiler_pa - o.absorber_bottom_pa + o.rich_density_kg_m3 * 9.80665 * H_s
                 + 25_000 + 30_000 + 50_000)
    lean_head = (o.absorber_top_pa - o.reboiler_pa + o.lean_density_kg_m3 * 9.80665 * H_a
                 + 25_000 + 25_000 + 30_000)
    # Smooth positive head with a 1 Pa joining scale, negligible on pump scales.
    lean_head = (lean_head + ca.sqrt(lean_head**2 + 1)) / 2
    power = {
        "blower": n * o.flue_gas_m3_s * (o.absorber_bottom_pa - o.absorber_top_pa + 5000) / efficiency,
        "rich_pump": n * o.rich_solvent_m3_s * rich_head / efficiency,
        "lean_pump": n * o.lean_solvent_m3_s * lean_head / efficiency,
        "reflux_pump": n * capture_kg_h / 290676 * 21_277,
        "lean_pump_2": n * lean_gpm / 21166 * 1_071_350,
    }
    sizes = {
        "1.3": power["blower"] / (n * _W_PER_HP),
        "2.3": 1.325 * abs_volume, "3.3": abs_volume,
        "8.3": 1.1 * rich_gpm, "15.3": 1.1 * lean_gpm,
        "9.3": o.cross_hx_duty_w / (1000 * smooth_lmtd(
            o.reboiler_k - o.rich_hot_k, o.lean_cold_k - o.rich_absorber_k)),
        "10.3": 1.325 * strip_volume, "11.3": strip_volume,
        "12.3": -o.condenser_duty_w / (375 * smooth_lmtd(
            o.overhead_vapor_k - _CW_HOT_K, o.condenser_k - _CW_COLD_K)),
        "13.3": reboiler_area,
        "14.3": capture_kg_h, "50.3": capture_kg_h, "65.1": capture_kg_h,
        "16.3": -o.trim_duty_w / (850 * smooth_lmtd(
            o.trim_inlet_k - _CW_HOT_K, o.lean_inlet_k - _CW_COLD_K)),
        "17.3": mea_kg_h, "56.1": o.reboiler_duty_w / 1e6,
        **dict.fromkeys(_LEAN_FLOW_ACCOUNTS, lean_gpm),
        "19.3": n * lean_gpm, "35.1": n * lean_gpm,
        "34.1": n * fg_acfm, "60.1": n * fg_acfm, "62.1": n * fg_acfm,
        "61.1": n * mea_kg_h / (3600 * _MEA_MAKEUP_KG_M3) * _GPM_PER_M3_S,
    }
    cw_load = -n * (o.condenser_duty_w + o.trim_duty_w)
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
    if boundary.include_compression_drying:
        ratio = n * capture_kg_h / COMPRESSION_ADDERS["5.5"][1]
        power["compression"] = _W_PER_HP * COMPRESSION_ADDERS["5.4"][1] * ratio
        cw_load += 4 * 16_058_955 * ratio
    return sizes, power, cw_load


def _equipment_ledger(sizes, n_trains):
    bec, tpc = {}, {}
    for account, size in sizes.items():
        bec[account], tpc[account] = account_bec_tpc(account, size)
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


def _capital(tpc, owner_cost, fcf, tasc_toc_factor):
    toc = tpc * (1 + OTHER_OWNER_FRACTION + CHEMICAL_INVENTORY_TPC_FRACTION) + owner_cost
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
    sizes, power, cw_load = equipment_sizing(observables, H_a, D_a, H_s, D_s, basis=basis, boundary=boundary)
    n = basis.n_trains
    hours = HOURS_PER_YEAR * basis.capacity_factor
    capture_kg_h = n * observables.dry_co2_mol_s * _CO2_KG_MOL * 3600
    annual_capture_t = capture_kg_h / 1000 * hours
    fill = 5 * 3600 * n * observables.lean_mea_kg_s * basis.mea_usd_kg
    ledger = _equipment_ledger(sizes, n)
    compression = (_compression_tpc(power["compression"] / _W_PER_HP, capture_kg_h)
                   if boundary.include_compression_drying else {})
    tpc = ledger["removal_system_tpc_usd"] + sum(compression.values())
    operating_labor = basis.operators_per_shift * basis.labor_usd_h * (1 + basis.labor_burden) * HOURS_PER_YEAR
    labor, materials, fixed = _fixed_om(tpc, operating_labor)

    cw_m3_s = cw_load / _CW_W_PER_M3_S
    if basis.cooling_water_usd_m3 is None:
        cw_gpm = cw_m3_s * _GPM_PER_M3_S
        # IDAES QGESS makeup: evaporation, drift and blowdown (four cycles).
        makeup_fraction = 0.008 * _CW_DT / 5.5 * (1 + 1 / 3) + 0.00001
        cw_chem = cw_gpm * makeup_fraction / 4773 * 10.2 * 550 / 24
        cw_water = cw_m3_s * makeup_fraction * 3600 * basis.raw_water_usd_m3
        power["cooling_water"] = cw_gpm / 223629.5473 * (4_580_000 + 2_370_000)
        cw_hourly = cw_water + cw_chem
    else:
        cw_chem = 0
        cw_hourly = cw_m3_s * 3600 * basis.cooling_water_usd_m3
    mea_hourly = basis.mea_usd_kg * basis.mea_kg_t_co2 * capture_kg_h / 1000
    startup = (cw_chem + mea_hourly) * HOURS_PER_YEAR * (1 / 6 + 1 / 12)
    capital = _capital(tpc, fill + labor / 2 + materials / 12 + startup, basis.fcf, basis.tasc_toc_factor)
    annual = {
        "capital": capital["annualized_capital_usd"],
        "fixed_om": fixed + materials,
        "steam": hours * 3.6 * basis.steam_usd_gj * n * observables.reboiler_duty_w / 1e6,
        "electricity": hours * basis.electricity_usd_mwh * sum(power.values()) / 1e6,
        "cooling_water": hours * cw_hourly,
        "mea": hours * mea_hourly,
    }
    cost_per_t = {key: value / annual_capture_t for key, value in annual.items()}
    return {
        **ledger, **capital, "tpc_total_usd": tpc, "initial_mea_fill_usd": fill,
        "compression_tpc_usd": compression, "sizes": sizes, "auxiliary_power_w": power,
        "cooling_water_load_w": cw_load, "cooling_water_m3_s": cw_m3_s,
        "annual_capture_t": annual_capture_t, "annual_cost_usd": annual, "cost_per_t": cost_per_t,
        "c_cap_usd_per_t": sum(annual.values()) / annual_capture_t,
    }


@dataclass(frozen=True)
class IdaesReplayInputs:
    """Frozen IDAES account sizes and integrated-plant O&M drivers.

    Capture flow, fill and host TPC are whole-plant quantities. Account 32.1
    is sized from removal equipment TPC. Compressor cooling follows the
    upstream negative-duty convention. Raw water and the historical
    net-to-nameplate ratio include the upstream host plant and auxiliaries.
    """

    sizes: dict[str, float]
    absorber_height_m: float
    absorber_diameter_m: float
    wash_height_m: float
    capture_kg_h: float
    initial_mea_fill_kg: float
    compressor_hp: float
    compressor_cooling_w: float
    host_tpc_usd: float
    net_to_nameplate_as_reported: float
    raw_water_gpm: float
    mea_kg_t_co2: float
    gas_mmbtu_h: float
    trains: int


_IDAES_REPLAY_BOUNDARY = CaptureIslandBoundary(
    include_wash_and_pretreatment=True, include_compression_drying=True, idaes_replay_mode=True,
)


def idaes_replay_totals(
    inputs: IdaesReplayInputs, *, boundary: CaptureIslandBoundary = _IDAES_REPLAY_BOUNDARY,
) -> dict:
    """Replay IDAES B31B equipment and NGCC-with-capture QGESS reporting basis.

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
    basis = EconomicBasis(operators_per_shift=6.3)
    fill = inputs.initial_mea_fill_kg * basis.mea_usd_kg
    tpc = inputs.host_tpc_usd + ledger["removal_system_tpc_usd"] + fill + sum(compression.values())
    operating_labor = basis.operators_per_shift * basis.labor_usd_h * (1 + basis.labor_burden) * HOURS_PER_YEAR
    labor, materials, fixed = _fixed_om(tpc, operating_labor)
    materials *= inputs.net_to_nameplate_as_reported / basis.capacity_factor

    # Pyomo's Pint year is 365.25 days. QGESS uses a literal 8760 h for labor.
    days = 365.25
    glycol_gal_day = (394 * inputs.capture_kg_h / (493588 * 0.45359237)
                      if boundary.include_compression_drying else 0.0)
    resources = {
        "natural_gas": inputs.gas_mmbtu_h * 4.42 * 24 * days,
        "water": inputs.raw_water_gpm * 0.00190 * 60 * 24 * days,
        "water_treatment_chemicals": inputs.raw_water_gpm / 4773 * 10.2 * 550 * days,
        "solvent": inputs.mea_kg_t_co2 * inputs.capture_kg_h / 1000 * basis.mea_usd_kg * 24 * days,
        "SCR_catalyst": 3.10 * 150 * days,
        "ammonia": 3.5 * 300 * days,
        "triethylene_glycol": glycol_gal_day * 6.80 * days,
        "SCR_catalyst_waste": 3.10 * 2.50 * days,
        "triethylene_glycol_waste": glycol_gal_day * 0.35 * days,
        "amine_purification_unit waste": 6.11 * 38 * days,
        "thermal_reclaimer_unit_waste": 0.543 * 38 * days,
    }
    nonfuel = sum(resources.values()) - resources["natural_gas"]
    waste = sum(cost for name, cost in resources.items() if "waste" in name)
    chemical_inventory = sum(resources[name] for name in (
        "water_treatment_chemicals", "solvent", "ammonia", "triethylene_glycol"))
    six_month_chemicals = (chemical_inventory + resources["SCR_catalyst"]) / 2
    fuel_inventory = resources["natural_gas"] * 2.25 / 12
    owner_cost = (300_000 + labor / 2 + (materials + nonfuel + waste) / 12
                  + chemical_inventory / 6 + six_month_chemicals + fuel_inventory)
    capital = _capital(tpc, owner_cost, basis.fcf, basis.tasc_toc_factor)
    # The upstream LCOE report backs these amounts out of raw annualized Cost.
    adjusted_annualized = capital["annualized_capital_usd"] - basis.fcf * basis.tasc_toc_factor * (
        fuel_inventory * 2 / 2.25 + chemical_inventory / 2)
    variable = sum(resources.values()) + materials
    return {
        **ledger, **capital, "sizes": sizes, "plant_tpc_usd": tpc, "initial_mea_fill_usd": fill,
        "compression_tpc_usd": compression,
        "compression_cooling_load_w": -inputs.compressor_cooling_w if compression else 0.0,
        "adjusted_annualized_capital_usd": adjusted_annualized,
        "fixed_om_usd_per_year": fixed, "variable_om_usd_per_year": variable * basis.capacity_factor,
        "variable_om_full_load_usd_per_year": variable, "variable_resources_full_load_usd_per_year": resources,
    }
