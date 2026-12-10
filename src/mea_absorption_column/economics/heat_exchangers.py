"""Opt-in shell-and-tube sizing on the outside tube area basis (issue #136)."""

from dataclasses import dataclass
from math import isfinite, log

import casadi as ca


CW_COLD_K, CW_HOT_K = 289.15, 300.15
CW_CP = 4184.
STEAM_SAT_K, STEAM_IN_K = 424.15, 581.15
STEAM_PRESSURE_PA = 489_000.
WATER_CRITICAL_PA = 22.064e6
WATER_LATENT_J_KG = 2.257e6


@dataclass(frozen=True)
class HXGeometry:
    """Per-train open passage areas, common tube dimensions and baffle geometry.

    Shell geometry is specified by the dimensionless Bell–Delaware area
    ratios and row counts. The shell inlet and outlet baffle spacings equal
    the central spacing. Both fouling inputs use their local area basis.
    """

    cross_tube_m2: float
    cross_shell_m2: float
    trim_tube_m2: float
    trim_shell_m2: float
    steam_tube_m2: float
    overhead_tube_m2: float
    condenser_shell_m2: float
    tube_id_m: float
    tube_od_m: float
    wall_w_m_k: float
    tube_fouling_m2_k_w: float
    shell_fouling_m2_k_w: float
    pitch_ratio: float
    baffle_crossflow_fraction: float
    leakage_to_crossflow: float
    shell_share_of_leakage: float
    bypass_to_crossflow: float
    sealing_strips_per_row: float
    rows_crossed: int
    rohsenow_csf: float

    def __post_init__(self):
        if not all(isfinite(v) and v > 0 for v in vars(self).values()):
            raise ValueError("Dynamic HX geometry requires finite positive dimensions and factors")
        fractions = (self.baffle_crossflow_fraction, self.leakage_to_crossflow,
                     self.shell_share_of_leakage, self.bypass_to_crossflow)
        if (self.tube_od_m <= self.tube_id_m or self.pitch_ratio <= 1.
                or max(fractions) >= 1. or self.sealing_strips_per_row > .5 or self.rows_crossed < 10):
            raise ValueError("Invalid shell and tube geometry")

    @property
    def tube_area_ratio(self):
        return self.tube_od_m / self.tube_id_m

    @property
    def solid_resistance(self):
        return (self.tube_od_m * log(self.tube_area_ratio) / (2 * self.wall_w_m_k)
                + self.tube_area_ratio * self.tube_fouling_m2_k_w + self.shell_fouling_m2_k_w)


@dataclass(frozen=True)
class FilmFluid:
    """Mass flow, mass-specific heat capacity, dynamic viscosity and conductivity in SI."""

    mass_kg_s: object
    cp: object
    mu: object
    conductivity: object

    def mass_flux(self, area):
        # G = rho*u, so density cancels from the Reynolds number.
        return self.mass_kg_s / area

    @property
    def prandtl(self):
        return guard_pos(self.cp * self.mu / self.conductivity, .05, .01)


@dataclass(frozen=True)
class CondenserZone:
    duty_weight_w: object
    hot_k: object
    cold_k: object
    vapor: FilmFluid
    quality: object = None
    pressure_pa: object = None
    sensible_fraction: object = None


@dataclass(frozen=True)
class HXStreams:
    rich: FilmFluid
    lean: FilmFluid
    trim: FilmFluid
    kettle: FilmFluid
    kettle_density_kg_m3: object
    boil_density_kg_m3: object
    kettle_surface_tension_n_m: object
    condenser: tuple[CondenserZone, ...]


def guard_pos(x, floor, scale):
    """Strict positive additive floor with a cancellation-free softplus."""
    z = (x - floor) / scale
    # Protect both CasADi branches, including generated code that evaluates both.
    tail = ca.log1p(ca.exp(ca.if_else(z > 0, -z, z)))
    return floor + scale * ca.if_else(z > 0, z + tail, tail)


def _sigmoid(x, center, width):
    return .5 * (1 + ca.tanh((x - center) / width))


def gnielinski(fluid, area, diameter):
    re = guard_pos(fluid.mass_flux(area) * diameter / fluid.mu, 1., .2)
    pr = fluid.prandtl
    # The low-Re extension is active only outside the turbulent correlation.
    re_t = guard_pos(re, 2300., 75.)
    f8 = (0.79 * ca.log(re_t) - 1.64)**-2 / 8
    turbulent = f8 * (re_t - 1000) * pr / (1 + 12.7 * ca.sqrt(f8) * (pr**(2 / 3) - 1))
    blend = _sigmoid(re, 3000., 350.)
    return fluid.conductivity / diameter * (3.66 + blend * (turbulent - 3.66))


def bell_delaware(fluid, area, geo):
    """Triangular 30-degree bank, with smooth Taborek Colburn-factor regime joins."""
    flux = fluid.mass_flux(area)
    re = guard_pos(flux * geo.tube_od_m / fluid.mu, 1., .2)
    # Taborek Table 3.1 (Engineering Data Book III) spans all five Re rows
    # with a3 = 1.450 and a4 = .519 for the 30-degree layout.
    pitch = (1.33 / geo.pitch_ratio)**(1.45 / (1 + .14 * re**.519))
    j = 1.4 * re**(-.667)
    for threshold, a, b in ((10., 1.36, -.657), (100., .593, -.477), (1e3, .321, -.388)):
        next_j = a * re**b
        j += _sigmoid(ca.log(re / threshold), 0., .12) * (next_j - j)
    jc = .55 + .72 * geo.baffle_crossflow_fraction
    leakage = .44 * (1 - geo.shell_share_of_leakage)
    jl = leakage + (1 - leakage) * ca.exp(-2.2 * geo.leakage_to_crossflow)
    bypass_coefficient = 1.35 - .10 * _sigmoid(re, 100., 15.)
    jb = ca.exp(-bypass_coefficient * geo.bypass_to_crossflow
                * (1 - (2 * geo.sealing_strips_per_row)**(1 / 3)))
    low_re = (10 / geo.rows_crossed)**.18
    jr = low_re + (1 - low_re) * _sigmoid(re, 60., 20.)
    return j * pitch * guard_pos(flux, 1e-5, 1e-5) * fluid.cp / fluid.prandtl**(2 / 3) * jc * jl * jb * jr


def dittus_boelter(fluid, mass_flux, diameter):
    """Single-phase film at a specified mass flux and fluid properties."""
    re = guard_pos(mass_flux * diameter / fluid.mu, 1., .2)
    return .023 * fluid.conductivity / diameter * re**.8 * fluid.prandtl**.4


def shah(liquid, area, diameter, quality, pressure):
    """Shah (1979) liquid-only normalization, saturated pure-fluid film."""
    # Smooth an otherwise sharp clamp over a narrow quality interval.
    x = (1e-4 + guard_pos(quality - 1e-4, 1e-12, 1e-5)
         - guard_pos(quality - (1 - 1e-4), 1e-12, 1e-5))
    x = ca.fmin(1 - 1e-4, ca.fmax(1e-4, x))
    pr = guard_pos(pressure / WATER_CRITICAL_PA, 1e-5, 1e-6)
    h_lo = dittus_boelter(liquid, liquid.mass_flux(area), diameter)
    return h_lo * ((1 - x)**.8 + 3.8 * x**.76 * (1 - x)**.04 / pr**.38)


def rohsenow_flux(resistance, lmtd, coefficient):
    """Solve D = R q'' + (q''/C)^(1/3), where C is the Rohsenow prefactor."""
    # Solve z^3 + z = b for z = sqrt(R*C)*film_delta. This form is
    # cancellation-free at small approaches and needs no new NLP state.
    factor = ca.sqrt(resistance * coefficient)
    delta = guard_pos(lmtd, 1e-8, 1e-9)
    film_delta = 2 / (ca.sqrt(3.) * factor) * ca.sinh(ca.asinh(1.5 * ca.sqrt(3.) * delta * factor) / 3)
    return coefficient * film_delta**3


def condenser_zones(overhead, outlet, pressure, product, reflux, masses, vapor_film,
                    vapor_enthalpy, condensate_enthalpy):
    """Allocate the solved duty by native enthalpy drops on the water dew glide."""
    inlet = product + reflux
    mw_water = masses[1]
    dew_constant = 8.314462618 / (WATER_LATENT_J_KG * mw_water)
    def water_fraction(flow):
        return flow[1] / ca.sum1(flow)

    def dew(flow):
        inverse = 1 / outlet - dew_constant * ca.log(water_fraction(flow) / water_fraction(product))
        return 1 / guard_pos(inverse, 1 / 500., 1e-6)

    dew_in = dew(inlet)
    # Smoothly reduce sensible duty to zero at the phase boundary.
    excess = overhead - dew_in
    superheat = guard_pos(excess, 1e-8, .02)
    cond_in = overhead - superheat
    hot_film = vapor_film((overhead + cond_in) / 2, pressure, inlet)
    h_overhead = vapor_enthalpy(overhead, pressure, inlet)
    h_cond_in = vapor_enthalpy(cond_in, pressure, inlet)
    sensible = guard_pos(h_overhead - h_cond_in, 1e-5, .1)
    zones = [CondenserZone(sensible, overhead, cond_in, hot_film)]
    midpoint = dew(product + reflux / 2)
    # Preserve monotonically ordered zone temperatures at subcooled trial states.
    blend = _sigmoid(dew_in - outlet, .01, .002)
    split = .5 * (1 - blend) + blend * (midpoint - outlet) / guard_pos(dew_in - outlet, 1e-4, 1e-5)
    mid_k = outlet + split * (cond_in - outlet)
    inlet_mass = ca.dot(inlet, masses)
    h_mid = vapor_enthalpy(mid_k, pressure, product + reflux / 2) + .5 * condensate_enthalpy(mid_k, pressure, reflux)
    h_out = vapor_enthalpy(outlet, pressure, product) + condensate_enthalpy(outlet, pressure, reflux)
    for fraction, hot, cold, drop in ((.75, cond_in, mid_k, h_cond_in - h_mid),
                                       (.25, mid_k, outlet, h_mid - h_out)):
        flow = product + fraction * reflux
        fluid = vapor_film((hot + cold) / 2, pressure, flow)
        duty = guard_pos(drop, 1e-5, .1)
        cooling = guard_pos(vapor_enthalpy(hot, pressure, flow) - vapor_enthalpy(cold, pressure, flow), 1e-5, .1)
        zones.append(CondenserZone(duty, hot, cold, fluid, fluid.mass_kg_s / inlet_mass,
                                   water_fraction(flow) * pressure, cooling / duty))
    return tuple(zones)


def dynamic_sizing(o, geo, smooth_lmtd):
    """Return each exchanger's outside area, equivalent U and duty zones."""
    streams = o.hx_streams
    lean_hot = o.reboiler_k if o.lean_vapor is None else o.lean_vapor.lean_hot_k
    cross_dt = smooth_lmtd(lean_hot - o.rich_hot_k, o.lean_cold_k - o.rich_absorber_k)
    trim_dt = smooth_lmtd(o.trim_inlet_k - CW_HOT_K, o.lean_inlet_k - CW_COLD_K)
    cw_span = CW_HOT_K - CW_COLD_K
    d, ratio, solid = geo.tube_id_m, geo.tube_area_ratio, geo.solid_resistance
    def resistance(h_tube, h_shell):
        return ratio / h_tube + solid + 1 / h_shell

    def cooling_water(duty):
        # IAPWS water transport at the 294.65 K mean utility condition.
        return FilmFluid(duty / (CW_CP * cw_span), CW_CP, .00097, .599)

    hx = guard_pos(o.cross_hx_duty_w, 1e-3, 1e-3)
    cross_r = resistance(gnielinski(streams.rich, geo.cross_tube_m2, d),
                         bell_delaware(streams.lean, geo.cross_shell_m2, geo))
    trim = guard_pos(-o.trim_duty_w, 1e-3, 1e-3)
    trim_r = resistance(gnielinski(streams.trim, geo.trim_tube_m2, d),
                        bell_delaware(cooling_water(trim), geo.trim_shell_m2, geo))

    # Legacy desuperheat/condensation duty split. Utility-property anchors
    # at 424.15 K saturation and at mean superheat on the same pressure basis.
    reb = guard_pos(o.reboiler_duty_w, 1e-3, 1e-3)
    steam_flow = reb * (1 - 1 / 7.9) / 2.11e6
    steam = FilmFluid(steam_flow, 2040., 1.73e-5, .0366)
    steam_liquid = FilmFluid(steam_flow, 4290., .000182, .683)
    kettle = streams.kettle
    latent = WATER_LATENT_J_KG * ((647.096 - o.reboiler_k) / (647.096 - 373.15))**.38
    rho_gap = guard_pos(streams.kettle_density_kg_m3 - streams.boil_density_kg_m3, 1., .1)
    sigma = guard_pos(streams.kettle_surface_tension_n_m, .001, .0001)
    coefficient = (kettle.mu * latent * ca.sqrt(9.80665 * rho_gap / sigma)
                   * (kettle.cp / (geo.rohsenow_csf * latent * kettle.prandtl**1.7))**3)
    steam_dt = STEAM_SAT_K - o.reboiler_k
    reb_zones = []
    for name, duty, dt, h_tube in (
        ("desuperheat", reb / 7.9, smooth_lmtd(STEAM_IN_K - o.reboiler_k, steam_dt),
         gnielinski(steam, geo.steam_tube_m2, d)),
        ("condensation", reb * (1 - 1 / 7.9), smooth_lmtd(steam_dt, steam_dt),
         shah(steam_liquid, geo.steam_tube_m2, d, .5, STEAM_PRESSURE_PA)),
    ):
        flux = rohsenow_flux(ratio / h_tube + solid, dt, coefficient)
        reb_zones.append((name, duty, dt, flux / dt))

    cond = guard_pos(-o.condenser_duty_w, 1e-3, 1e-3)
    cond_shell = bell_delaware(cooling_water(cond), geo.condenser_shell_m2, geo)
    total_weights = sum(zone.duty_weight_w for zone in streams.condenser)
    cw_hot = CW_HOT_K
    cond_zones = []
    for name, zone in zip(("sensible", "condensation_hot", "condensation_cold"), streams.condenser, strict=True):
        fraction = zone.duty_weight_w / total_weights
        cw_cold = cw_hot - cw_span * fraction
        dt = smooth_lmtd(zone.hot_k - cw_hot, zone.cold_k - cw_cold)
        if zone.quality is None:
            h_tube = gnielinski(zone.vapor, geo.overhead_tube_m2, d)
        else:
            total_mass = zone.vapor.mass_kg_s / zone.quality
            # Shah (2022), Eq. 25 uses the total mass flux with vapor properties.
            gas = dittus_boelter(zone.vapor, total_mass / geo.overhead_tube_m2, d)
            # Saturated water film at the representative condensate condition.
            liquid = FilmFluid(total_mass, 4184., .00047, .651)
            film = shah(liquid, geo.overhead_tube_m2, d, zone.quality, zone.pressure_pa)
            h_tube = 1 / (1 / film + zone.sensible_fraction / gas)
        cond_zones.append((name, cond * fraction, dt, 1 / resistance(h_tube, cond_shell)))
        cw_hot = cw_cold

    zones = {
        "cross_hx": [("single_phase", hx, cross_dt, 1 / cross_r)],
        "reboiler": reb_zones,
        "condenser": cond_zones,
        "trim_cooler": [("single_phase", trim, trim_dt, 1 / trim_r)],
    }
    result = {}
    for name, parts in zones.items():
        sizes = {zone: dict(duty_w=q, lmtd_k=dt, u_w_m2_k=u, area_m2=q / (u * dt))
                 for zone, q, dt, u in parts}
        area = sum(zone["area_m2"] for zone in sizes.values())
        result[name] = dict(area_m2=area, u_w_m2_k=sum(q / dt for _, q, dt, _ in parts) / area, zones=sizes)
    return result
