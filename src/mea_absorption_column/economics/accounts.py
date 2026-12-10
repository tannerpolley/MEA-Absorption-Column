"""B&V FEED accounts and NETL QGESS costing bases for MEA capture."""

from dataclasses import dataclass
from math import pi
from types import MappingProxyType

CEPCI_2018 = 603.1
CEPCI_2021 = 708.0
ESCALATION_2021_TO_2018 = CEPCI_2018 / CEPCI_2021
ENGINEERING_FEE = 0.175
PROCESS_CONTINGENCY = 0.170
PROJECT_CONTINGENCY = 0.175
TPC_FACTOR = (1 + ENGINEERING_FEE + PROCESS_CONTINGENCY) * (1 + PROJECT_CONTINGENCY)

# QGESSCostingData.build_process_costs / get_fixed_OM_costs, technology 6.
OTHER_OWNER_FRACTION = 0.202
CHEMICAL_INVENTORY_TPC_FRACTION = 0.005
MAINTENANCE_FRACTION = 0.019
MAINTENANCE_LABOR_SHARE = 0.4
ADMIN_LABOR_FRACTION = 0.25
TAX_INSURANCE_FRACTION = 0.02
HOURS_PER_YEAR = 8760.0
M3_PER_US_GAL = 0.003785411784
RAW_WATER_USD_PER_US_GAL = 0.00190

# Installed-cost screening anchors, converted to 2018 USD on the stated source bases.
LVC_INSTALLED_ACCOUNTS = MappingProxyType({
    "lvc_drum": (.57e6 * 1.1422 * CEPCI_2018 / 596.2, pi * 2.44**2 * 7.50 / 4, .60),
    "lvc_compressor": (.60e6 * 4 * 1.3261 * CEPCI_2018 / 550.8, 2.e6, .60),
})


@dataclass(frozen=True)
class CaptureIslandBoundary:
    """Equipment inside the post-DCC to condenser-product boundary."""

    include_wash_and_pretreatment: bool = False
    include_compression_drying: bool = False
    idaes_replay_mode: bool = False

    @property
    def H_w(self) -> float:
        """Additional packed wash height in metres."""
        return 6.0 if self.include_wash_and_pretreatment else 0.0


@dataclass(frozen=True)
class EconomicBasis:
    """B31B train count, financing and utility tariffs in 2018 USD.

    Set `tasc_toc_factor=1` and supply the desired CRF as `fcf` to
    annualize TOC directly. A flat CW tariff includes water and CW power.
    """

    n_trains: int = 4
    capacity_factor: float = 0.85
    fcf: float = 0.0707
    tasc_toc_factor: float = 1.093
    steam_usd_gj: float = 6.0
    electricity_usd_mwh: float = 60.0
    mea_kg_t_co2: float = 1.5
    mea_usd_kg: float = 2.09
    raw_water_usd_m3: float = RAW_WATER_USD_PER_US_GAL / M3_PER_US_GAL
    cooling_water_usd_m3: float | None = None
    labor_usd_h: float = 38.5
    labor_burden: float = 0.30
    operators_per_shift: float = 6.3  # B31B NGCC-with-capture staffing proxy


@dataclass(frozen=True)
class EquipmentAccount:
    label: str
    units: str
    reference_size: float
    bec_reference_usd_2021: float
    exponent: float


# mea-flowsheet@44744965bf1cf4d125ea3fb2131f20be08df88ce,
# flowsheets/FEEDEquipmentDetailsFinal.json, technology 6, CCS B.
ACCOUNTS = MappingProxyType({
    "1.3": EquipmentAccount("B&V FG Blower", "hp", 2984.023, 4856058, 0.6),
    "1.6": EquipmentAccount("B&V DCC Column", "ft**3/min", 930909.15, 12719139, 0.7),
    "1.9": EquipmentAccount("B&V DCC Internals", "ft**3/min", 930909.15, 5013586, 0.7),
    "1.13": EquipmentAccount("B&V DCC Pump", "ft**3/min", 930909.15, 944658, 0.7),
    "1.16": EquipmentAccount("B&V DCC Cooler", "ft**3/min", 930909.15, 569686, 0.7),
    "2.3": EquipmentAccount("B&V Absorber Column", "m**3", 7307.112086, 12318895, 0.6),
    "3.3": EquipmentAccount("B&V Absorber Packing (packing-volume proxy)", "m**3", 3686.641285, 20776230, 1),
    "4.3.1": EquipmentAccount("B&V Absorber Intercooler 1", "m**2", 759.3894, 533653, 1),
    "4.3.2": EquipmentAccount("B&V Absorber Intercooler 2", "m**2", 389.0779, 351753, 1),
    "5.3.1": EquipmentAccount("B&V Absorber IC Pump 1", "gal/min", 11837, 1165306, 0.6),
    "5.3.2": EquipmentAccount("B&V Absorber IC Pump 2", "gal/min", 11614, 1150114, 0.6),
    "6.3": EquipmentAccount("B&V WW Recirc Pump", "gal/min", 4041, 425237, 0.6),
    "7.3": EquipmentAccount("B&V WW Cooler", "m**2", 20.2528, 123327, 1),
    "8.3": EquipmentAccount("B&V Rich Solv Pump", "gal/min", 11564, 1267494, 0.6),
    "9.3": EquipmentAccount("B&V LR HEX", "m**2", 11618.0826, 1064655, 1),
    "10.3": EquipmentAccount("B&V Stripper Column", "m**3", 1596.7346, 3817144, 0.6),
    "11.3": EquipmentAccount("B&V Stripper Packing (packing-volume proxy)", "m**3", 870.946, 4910198, 1),
    "12.3": EquipmentAccount("B&V Stripper Condenser", "m**2", 2063.005, 1379305, 1),
    "13.3": EquipmentAccount("B&V Stripper Reboiler", "m**2", 12840.965, 8389031, 1),
    "14.3": EquipmentAccount("B&V Reflux Accumulator", "kg/hr", 290676, 767081, 0.6),
    "15.3": EquipmentAccount("B&V Lean Solv Pump", "gal/min", 12188, 1204246, 0.6),
    "16.3": EquipmentAccount("B&V Lean Solvent Cooler", "m**2", 767.5649165, 536572, 1),
    "17.3": EquipmentAccount("B&V Solvent Reclaiming System", "kg/hr", 359.0939596, 2570571, 0.7),
    "18.3": EquipmentAccount("B&V Solvent Filtration System", "gal/min", 21166, 212869, 0.7),
    "19.3": EquipmentAccount("B&V Solvent Storage Tank", "gal/min", 42332, 1383126, 0.7),
    "22.1": EquipmentAccount("B&V Station Service Equipment", "kW", 20148, 2694579.982448938, 0.43),
    "23.1": EquipmentAccount("B&V Switchgear & Motor Control", "kW", 20148, 9277937.344595313, 0.43),
    "24.1": EquipmentAccount("B&V Conduit & Cable Tray", "kW", 20148, 810386.1430326912, 0.43),
    "25.1": EquipmentAccount("B&V Wire & Cable", "kW", 20148, 3874074.423684329, 0.43),
    "26.1": EquipmentAccount("B&V Main Power Transformers", "kW", 20148, 622099.473048796, 0.7),
    "27.1": EquipmentAccount("B&V Electrical Foundations", "kW", 20148, 1659009.0230683335, 0.69),
    "28.1": EquipmentAccount("B&V Control Boards, Panels & Racks", "kW", 20148, 208164.45543525717, 0.13),
    "29.1": EquipmentAccount("B&V Distributed Control System Equipment", "kW", 20148, 8300645.320650859, 0.13),
    "30.1": EquipmentAccount("B&V Instrument Wiring & Tubing", "kW", 20148, 1076156.584305287, 0.13),
    "31.1": EquipmentAccount("B&V Other Instrumentation & Controls Equipment", "kW", 20148, 14841450.286255596, 0.13),
    "32.1": EquipmentAccount("B&V Site Improvements", "USD_2018", 337408894.9, 4287211.388110959, 0.2),
    "33.1": EquipmentAccount("B&V Other Buildings & Structures", "kW", 20148, 3669319.869524998, 0),
    "34.1": EquipmentAccount("B&V Foundations", "ft**3/min", 1861818.3, 6527079.016520798, 0.7),
    "35.1": EquipmentAccount("B&V Interconnecting Piping", "gal/min", 42332, 5150586.917519006, 0.7),
    "50.3": EquipmentAccount("B&V Stripper Reflux Pump", "kg/hr", 290676, 157254, 0.6),
    "51.1": EquipmentAccount("B&V Solvent Sump", "gal/min", 21166, 1608114.8678159558, 0.7),
    "52.1": EquipmentAccount("B&V Solvent Sump Pump", "gal/min", 21166, 136337.09429375877, 0.7),
    "53.1": EquipmentAccount("B&V Solvent Sump Filter", "gal/min", 21166, 98152.99668110073, 0.7),
    "54.1": EquipmentAccount("B&V Solvent Sump Pit Pump", "gal/min", 21166, 80758.46419884215, 0.7),
    "55.1": EquipmentAccount("B&V Pre Scrubber Pump", "ft**3/min", 930909.15, 808924.031538143, 0.7),
    "56.1": EquipmentAccount("B&V Reboiler Condensate Pot", "MW", 254.7844, 172251.67730034539, 0.7),
    "57.1": EquipmentAccount("B&V DCC Water Filter", "ft**3/min", 930909.15, 160190.8540359044, 0.7),
    "58.1": EquipmentAccount("B&V Corrosion Inhib Package", "gal/min", 21166, 156083.59198475524, 0.7),
    "59.1": EquipmentAccount("B&V Antifoam Feed Package", "gal/min", 21166, 156083.59198475524, 0.7),
    "60.1": EquipmentAccount("B&V NaOH Makeup Pump (Common)", "ft**3/min", 1861818.3, 104504.84434756359, 0.7),
    "61.1": EquipmentAccount("B&V Solvent Makeup Pump (Common)", "gal/min", 42332, 188654.8940403349, 0.7),
    "62.1": EquipmentAccount("B&V NaOH Storage Tank (Common)", "ft**3/min", 1861818.3, 866275.8600059263, 0.7),
    "65.1": EquipmentAccount("B&V Lean Solvent Pump 2", "kg/hr", 290676, 1215908, 0.6),
})

# NETL B31B integrated-system TPC adders, already in 2018 USD.
# Tuples give reference TPC, reference size, and scaling exponent.
COMPRESSION_ADDERS = MappingProxyType({
    "5.4": (59_674_000, 22_918.0318, 0.41),  # compressor hp
    "5.5": (498_000, 223_619.8061, 0.6),    # captured CO2 kg/h
    "5.12": (1_145_000, 493_482.814, 0.79), # captured CO2 lb/h
})
