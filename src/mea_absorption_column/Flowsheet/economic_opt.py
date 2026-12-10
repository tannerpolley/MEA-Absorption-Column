"""Paper 2 B31B economic problems on the native commercial recycle."""

from dataclasses import dataclass, replace
from itertools import product
from numbers import Integral
from time import perf_counter

import casadi as ca
import numpy as np

from ..config.column import _column_grid
from ..column import _conserved_grid
from ..economics.accounts import CaptureIslandBoundary, EconomicBasis
from ..economics.degradation import degradation_losses
from ..economics.heat_exchangers import HXGeometry
from ..economics.mea_costing import (
    CO2_KG_MOL, CompressionObservables, CostObservables, HX_ACCOUNTS, IntercoolerObservables, LeanVaporObservables,
    PretreatmentObservables, capture_island_cost,
)
from .closed_loop import B31B_TRAIN_COUNT, ClosedLoop, b31b_reference_inputs
from .compression import CompressionTrain
from .lean_vapor import LeanVaporCompression, MIN_PRESSURE_DROP_PA, PRESSURE_BOUNDS_PA
from .stripper import Equations, TOLERANCE
from .units import (
    COMMERCIAL_PRESSURE_SCALE, COMMERCIAL_TEMPERATURE_MIN, INTERCOOLER_DRAW_MIN, INTERCOOLER_RETURN_MIN,
    TEMPERATURE_MAX,
)

DESIGN_NAMES = ("alpha_lean", "p_reb_pa", "dt_hx_k", "h_a_m", "d_a_m", "h_s_m", "d_s_m")
B31B_REV1_INITIAL_DESIGN = (.22, 150e3, 10., 20., 12.25, 12., 4.)
B31B_PREFLIGHT_DESIGN = (.22, 150e3, 10., 20., 14., 12., 6.5)
DESIGN_SCALES = (1., 2e5, 10., 20., 10., 20., 10.)
HARDWARE_NAMES = (*DESIGN_NAMES[3:], "hx_area_m2")
HX_AREA_SCALE = 4000.
DESIGN_BOUNDS = ((.14, .36), (110e3, 220e3), (3., 25.), (8., 35.), (6., 18.), (4., 25.), (2., 10.))
FLASH_BRANCHES = {"flashing": "two_phase", "subcooled": "liquid"}
_FREE = {
    "preflight": (),
    "preflight_diagnostic": (),
    "stage1_thermal": DESIGN_NAMES[:3],
    "stage2_fixed_geom_econ": DESIGN_NAMES[:3],
    "stage3_full_7dof": DESIGN_NAMES,
    "stage3_transfer_regret": DESIGN_NAMES[:3],
    "stage4_sensitivity": DESIGN_NAMES,
    "stage4_fixed_design_film": DESIGN_NAMES[2:3],
    "fixed_design": (),
    "fixed_kettle_pressure": tuple(name for name in DESIGN_NAMES if name != "p_reb_pa"),
}
_TRANSFER = ("stage3_transfer_regret", "stage4_fixed_design_film")
KKT_TOLERANCE = 1e-6
RSS_BOUNDS = (0., .35)


@dataclass(frozen=True)
class EconomicProblem:
    """Explicit design specification. The design supplies constants and free-variable starts.

    Transferred hardware uses four column dimensions and the cross-HX area.
    The hot approach remains a bounded dependent variable in both transfer modes.
    """

    mode: str
    design: tuple[float, ...] = B31B_PREFLIGHT_DESIGN
    hx_area_m2: float | None = None
    nodes: tuple[int, int] = (17, 17)
    absorber_film: str = "enhancement_reference"
    stripper_film: str = "enhancement_reference"
    flash_branch: str = "flashing"
    t_reb_max_k: float = TEMPERATURE_MAX
    f_flood_max: float = .80
    basis: EconomicBasis = EconomicBasis()
    boundary: CaptureIslandBoundary = CaptureIslandBoundary()
    # Fixed per-train loads from the pinned B31B IDAES reference for the wash/DCC boundary.
    pretreatment_cooling_w: float | None = None
    dcc_pump_power_w: float | None = None

    quadrature_points: int = 5
    mea_diffusivity_anchors: bool = False
    compression_model: str = "fixed_proxy"
    intercooler_stages: int = 0
    cooler_seed_depression_k: float | None = None
    rss: bool = False
    lvc: bool = False
    rss_fixed_fraction: float | None = None
    lvc_fixed_pressure_pa: float | None = None
    lvc_compressor_cost_multiplier: float = 1.
    dynamic_hx_u: bool = False
    hx_geometry: HXGeometry | None = None
    degradation_model: str = "constant"
    kettle_residence_min: float = 5.
    oxidative_mea_kg_t: float = .5
    degradation_rate_multiplier: float = 1.

    def __post_init__(self):
        if isinstance(self.hx_geometry, dict):
            object.__setattr__(self, "hx_geometry", HXGeometry(**self.hx_geometry))
        if not isinstance(self.dynamic_hx_u, bool) or (
            self.dynamic_hx_u and not isinstance(self.hx_geometry, HXGeometry)
        ):
            raise ValueError("Dynamic heat transfer requires declared exchanger geometry")
        if self.degradation_model not in ("constant", "temperature_dependent"):
            raise ValueError("Unknown MEA degradation model")
        if not all(np.isfinite(v) and v > 0 for v in (
            self.kettle_residence_min, self.oxidative_mea_kg_t, self.degradation_rate_multiplier,
        )):
            raise ValueError("MEA degradation scenario inputs must be finite and positive")
        if (isinstance(self.quadrature_points, bool) or not isinstance(self.quadrature_points, Integral)
                or self.quadrature_points < 2):
            raise ValueError("quadrature_points must be an integer >= 2")
        if not isinstance(self.mea_diffusivity_anchors, bool):
            raise ValueError("mea_diffusivity_anchors must be Boolean")
        if self.mode not in _FREE or self.flash_branch not in FLASH_BRANCHES:
            raise ValueError("Unknown Paper 2 mode or flash branch")
        if not isinstance(self.rss, bool) or not isinstance(self.lvc, bool):
            raise ValueError("RSS and LVC switches must be Boolean")
        if self.rss_fixed_fraction is not None and not (
            self.rss and RSS_BOUNDS[0] <= self.rss_fixed_fraction <= RSS_BOUNDS[1]
        ):
            raise ValueError("Fixed RSS needs an active split within its bounds")
        if self.lvc_fixed_pressure_pa is not None and not (
            self.lvc and PRESSURE_BOUNDS_PA[0] <= self.lvc_fixed_pressure_pa <= PRESSURE_BOUNDS_PA[1]
        ):
            raise ValueError("Fixed lean flash pressure requires an active LVC within its bounds")
        if not np.isfinite(self.lvc_compressor_cost_multiplier) or self.lvc_compressor_cost_multiplier <= 0.:
            raise ValueError("LVC compressor installed-cost multiplier must be finite positive")
        if (isinstance(self.intercooler_stages, bool) or not isinstance(self.intercooler_stages, Integral)
                or self.intercooler_stages not in (0, 1, 2)):
            raise ValueError("Select zero, one or two absorber intercoolers")
        if self.cooler_seed_depression_k is not None:
            if not (self.intercooler_stages and self.mode == "fixed_design" and self.f_flood_max == 1.
                    and self.cooler_seed_depression_k in (0., 1.)):
                raise ValueError("Intercooler continuation requires fixed design, 0 or 1 K depression and seed flood cap")
        elif self.intercooler_stages and self.mode != "stage3_full_7dof":
            raise ValueError("Free intercoolers require Stage 3 design optimization")
        if self.compression_model not in ("fixed_proxy", "pressure_coupled"):
            raise ValueError("Unknown compression model")
        if self.compression_model == "pressure_coupled" and not self.boundary.include_compression_drying:
            raise ValueError("Pressure-coupled compression requires the compression/drying cost boundary")
        if len(self.design) != len(DESIGN_NAMES) or not all(
            low <= value <= high for value, (low, high) in zip(self.design, DESIGN_BOUNDS, strict=True)
        ):
            raise ValueError("Paper 2 design values must be within the declared bounds")
        if self.mode == "preflight" and self.design != B31B_PREFLIGHT_DESIGN:
            raise ValueError("B31B admission uses the common fixed design")
        if self.mode == "preflight_diagnostic" and self.design != B31B_REV1_INITIAL_DESIGN:
            raise ValueError("The preflight diagnostic uses the original Revision 1 design")
        if self.mode in ("stage1_thermal", "stage2_fixed_geom_econ") and self.design[3:] != B31B_PREFLIGHT_DESIGN[3:]:
            raise ValueError("Stages 1 and 2 use the common fixed geometry")
        if self.mode in _TRANSFER:
            if self.hx_area_m2 is None or not 0. < self.hx_area_m2 < np.inf:
                raise ValueError("Transferred hardware requires a positive cross-HX area")
        elif self.hx_area_m2 is not None:
            raise ValueError("A fixed cross-HX area belongs to a transfer or fixed-design film case")
        if len(self.nodes) != 2 or min(self.nodes) < 3:
            raise ValueError("Supply at least three nodes per bed")
        if not COMMERCIAL_TEMPERATURE_MIN < self.t_reb_max_k <= TEMPERATURE_MAX:
            raise ValueError("Kettle ceiling must be within the commercial caloric interval")
        if not 0. < self.f_flood_max <= 1. or self.basis.n_trains != B31B_TRAIN_COUNT:
            raise ValueError("Paper 2 requires a physical flood cap and the four-train B31B basis")
        if self.boundary.include_wash_and_pretreatment and not all(
            value is not None and np.isfinite(value) and value >= 0.
            for value in (self.pretreatment_cooling_w, self.dcc_pump_power_w)
        ):
            raise ValueError("The wash/DCC comparison requires declared B31B pretreatment loads")

    @property
    def dof(self):
        return (len(_FREE[self.mode]) - (self.mode in _TRANSFER)
                + (2 * self.intercooler_stages if self.cooler_seed_depression_k is None else 0)
                + (self.rss and self.rss_fixed_fraction is None)
                + (self.lvc and self.lvc_fixed_pressure_pa is None))

    @property
    def objective_scale(self):
        return 4. if self.mode == "stage1_thermal" else 50.


def _absorber_mesh(nodes, stages):
    # Only stage count matters for the fixed, equal-height split.
    return _conserved_grid(1., {"nodes": nodes, "end_clustering": 1.}, {},
                           cooler_controls=[(.5, INTERCOOLER_RETURN_MIN)] * stages)[0]


def warm_blocks(attempt, nodes, intercooler_stages=0):
    """Read a result's physical blocks and interpolate profiles onto the requested mesh."""
    if attempt is None:
        return None
    try:
        blocks = {name: np.array(values, dtype=float, copy=True) for name, values in attempt["blocks"].items()}
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise ValueError("The seed must contain numerical flowsheet blocks") from error
    if any(not np.isfinite(values).all() for values in blocks.values()):
        raise ValueError("The seed contains nonfinite flowsheet states")
    for name, count in zip(("absorber", "stripper"), nodes, strict=True):
        profile = blocks.get(name)
        if profile is None or profile.ndim != 2 or profile.shape[0] != 12 or profile.shape[1] < 3:
            raise ValueError(f"The seed requires a twelve-state {name} profile with at least three nodes")
        if name == "absorber" and (intercooler_stages or "absorber_mesh" in attempt):
            mesh = attempt.get("absorber_mesh")
            old_beds = 1 if mesh is None else mesh["beds"]
            if not isinstance(old_beds, Integral) or old_beds not in (1, 2, 3):
                raise ValueError("Declare one, two or three absorber beds in the seed")
            old_count, remainder = divmod(profile.shape[1], old_beds)
            if remainder or old_count < 3:
                raise ValueError("Absorber seed topology disagrees with the profile width")
            old = _absorber_mesh(old_count, old_beds - 1)
            if mesh is not None and not np.array_equal(mesh["normalized_elevations"], old):
                raise ValueError("Absorber seed elevations disagree with the declared topology")
            new_beds = intercooler_stages + 1
            if old_beds not in (1, new_beds):
                raise ValueError("Seed each intercooled topology from its own beds or an adiabatic profile")
            if (old_beds, old_count) != (new_beds, count):
                new = _absorber_mesh(count, intercooler_stages)
                def interpolate(target, source, states):
                    return np.stack([np.interp(target, source, row) for row in states])

                if old_beds == 1:
                    blocks[name] = interpolate(new, old, profile)
                else:
                    blocks[name] = np.hstack([
                        interpolate(target, source, states) for target, source, states in zip(
                            np.split(new, new_beds), np.split(old, old_beds), np.hsplit(profile, old_beds), strict=True)
                    ])
        elif profile.shape[1] != count:
            old, new = (_column_grid(1., n, 1.) for n in (profile.shape[1], count))
            blocks[name] = np.stack([np.interp(new, old, row) for row in profile])
    return blocks


def _cost_inputs(o, problem):
    pre = None
    if problem.boundary.include_wash_and_pretreatment:
        pre = PretreatmentObservables(o["absorber_offgas_kg_s"], problem.pretreatment_cooling_w,
                                      problem.dcc_pump_power_w)
    comp = None
    if problem.compression_model == "pressure_coupled":
        comp = CompressionObservables(*(o[key] for key in (
            "shaft_work_w", "intercooler_reject_w", "aftercooler_reject_w",
            "teg_water_removed_kg_s", "teg_regeneration_w", "teg_reject_w",
        )))
    lvc = None
    if problem.lvc:
        lvc = LeanVaporObservables(*(o[key] for key in (
            "lvc_lean_hot_temperature_k", "lvc_shaft_work_w", "lvc_boost_work_w",
            "lvc_liquid_volume_m3_s", "lvc_drum_volume_m3",
        )), compressor_cost_multiplier=problem.lvc_compressor_cost_multiplier)
    degradation = None
    if problem.degradation_model == "temperature_dependent":
        degradation = degradation_losses(
            o["reboiler_temperature_k"], o["kettle_co2_loading"], o["lean_mea_kg_s"],
            o["dry_co2_mol_s"] * CO2_KG_MOL,
            residence_min=problem.kettle_residence_min, oxidative_kg_t=problem.oxidative_mea_kg_t,
            multiplier=problem.degradation_rate_multiplier,
        )
    return CostObservables(
        dry_co2_mol_s=o["dry_co2_mol_s"], flue_gas_m3_s=o["flue_gas_suction_volume_m3_s"],
        rich_solvent_m3_s=o["rich_volume_m3_s"], lean_solvent_m3_s=o["lean_volume_m3_s"],
        rich_density_kg_m3=o["rich_density_kg_m3"], lean_density_kg_m3=o["lean_density_kg_m3"],
        lean_mea_kg_s=o["lean_mea_kg_s"], absorber_bottom_pa=o["absorber_bottom_pressure_pa"],
        absorber_top_pa=o["absorber_top_pressure_pa"], reboiler_pa=o["reboiler_pressure_pa"],
        reboiler_duty_w=o["reboiler_duty_w"], cross_hx_duty_w=o["hx_duty_w"],
        condenser_duty_w=o["condenser_duty_w"], trim_duty_w=o["trim_duty_w"],
        reboiler_k=o["reboiler_temperature_k"], rich_hot_k=o["rich_hot_temperature_k"],
        rich_absorber_k=o["rich_absorber_temperature_k"], lean_cold_k=o["lean_cold_temperature_k"],
        overhead_vapor_k=o["overhead_vapor_temperature_k"], condenser_k=o["condenser_temperature_k"],
        trim_inlet_k=o["trim_inlet_k"], lean_inlet_k=o["lean_inlet_temperature_k"],
        rich_hx_pa=o["rich_hx_pa"], pretreatment=pre, compression=comp,
        intercoolers=tuple(IntercoolerObservables(*(o[f"ic_{stage}_{key}"] for key in (
            "inlet_k", "return_k", "duty_w", "draw_m3_s",
        ))) for stage in range(1, problem.intercooler_stages + 1)),
        lean_vapor=lvc,
        rich_split_fraction=o.get("rss_fraction"),
        hx_geometry=problem.hx_geometry if problem.dynamic_hx_u else None,
        hx_streams=o.get("hx_streams"),
        mea_degradation=degradation,
    )


def _ledger_items(ledger, path=()):
    for name, value in ledger.items():
        if isinstance(value, dict):
            yield from _ledger_items(value, (*path, name))
        else:
            yield "/".join((*path, name)), value


class EconomicNLP:
    """One smooth phase branch of a commercial feasibility or optimization problem."""

    def __init__(self, dataset, transport_inputs, problem, *, seed=None, seed_specification=None,
                 wall_limit_s=300., hsl_library=None, checkpoint=None):
        if not np.isfinite(wall_limit_s) or wall_limit_s <= 0.:
            raise ValueError("The NLP requires a finite positive wall limit")
        self.problem = problem
        self.wall_limit_s = wall_limit_s
        self.hsl_library = hsl_library
        self.checkpoint = checkpoint
        alpha, pressure, approach, ha, da, hs, ds = problem.design
        inputs = b31b_reference_inputs(transport_inputs, loading=alpha)
        inputs.update(height_m=ha, area_m2=np.pi * da**2 / 4,
                      stripper_height_m=hs, stripper_area_m2=np.pi * ds**2 / 4)
        stages = problem.intercooler_stages
        if stages and seed is None:
            raise ValueError("Intercooled optimization requires a recycle seed")
        if (seed is not None and seed_specification and seed_specification.get("intercooler_stages", 0)
                and "absorber_mesh" not in seed):
            raise ValueError("An intercooled recycle seed requires explicit absorber mesh metadata")
        warm = warm_blocks(seed, problem.nodes, stages)
        if warm is not None and not problem.lvc:
            warm = {name: value for name, value in warm.items() if not name.startswith("lvc_")}
        if warm is not None and "flash_liquid" in warm:
            source_fraction = float(warm.get("rss_fraction", [0.])[0])
            start_fraction = 0.
            if problem.rss:
                start_fraction = source_fraction if problem.rss_fixed_fraction is None else problem.rss_fixed_fraction
            if start_fraction != source_fraction:
                warm["flash_liquid"] *= (1. - start_fraction) / (1. - source_fraction)
        cooler_starts = ()
        if stages:
            indices = np.arange(stages, 0, -1) * problem.nodes[0]
            draw = warm.get("ic_draw_fraction", np.full(stages, .5))
            depression = problem.cooler_seed_depression_k
            returned = (warm["absorber"][4, indices] - depression if depression is not None else
                        warm.get("ic_return_k", warm["absorber"][4, indices] - 1.))
            cooler_starts = tuple(zip(draw, np.clip(returned, INTERCOOLER_RETURN_MIN, TEMPERATURE_MAX), strict=True))
        reseed = []
        if warm is not None and seed_specification is not None:
            for bed in ("absorber", "stripper"):
                target = getattr(problem, f"{bed}_film")
                if target != "enhancement_reference" and (
                    target != seed_specification[f"{bed}_film"]
                    or tuple(seed_specification["nodes"]) != problem.nodes
                    or seed_specification.get("quadrature_points", 5) != problem.quadrature_points
                    or seed_specification.get("mea_diffusivity_anchors", False) != problem.mea_diffusivity_anchors
                ):
                    reseed.append(bed)
            if problem.flash_branch == "subcooled" and seed.get("flash_branch") != "subcooled":
                warm["flash_beta"] = np.zeros(1)
                warm["flash_gap"] = np.maximum(warm.get("flash_gap", [0.]), 0.)
        # The retained equilibrium-manifold closure is exposed as reactive_film.
        stripper_film = "reactive_film" if problem.stripper_film == "equilibrium_manifold" else problem.stripper_film
        self.loop = ClosedLoop(
            dataset, inputs, pressure, loading=alpha, approach=approach, warm=warm,
            absorber_nodes=problem.nodes[0], stripper_nodes=problem.nodes[1], wall_limit_s=wall_limit_s,
            flash_branch=FLASH_BRANCHES[problem.flash_branch],
            flood_max=None if problem.mode == "preflight_diagnostic" else problem.f_flood_max,
            absorber_film=problem.absorber_film, stripper_film=stripper_film,
            enforce_absorber_re_l_max=True, enforce_stripper_re_l_min=True,
            quadrature_points=problem.quadrature_points, mea_diffusivity_anchors=problem.mea_diffusivity_anchors,
            reseed_interfaces=reseed, hsl_library=hsl_library, checkpoint=checkpoint,
            absorber_intercoolers=cooler_starts,
        )
        self.compression = (CompressionTrain(self.loop.stripper.vapor, self.loop.stripper.condensate, self.loop.water)
                            if problem.compression_model == "pressure_coupled" else None)
        self.lvc = LeanVaporCompression(self.loop.liquid, self.loop.stripper.vapor) if problem.lvc else None
        self.system = system = Equations(common_commercial_scales=True)
        free = _FREE[problem.mode]
        decisions = [
            system.variable(name, value, scale, low, high) if name in free else value
            for name, value, scale, (low, high) in zip(
                DESIGN_NAMES, problem.design, DESIGN_SCALES, DESIGN_BOUNDS, strict=True
            )
        ]
        alpha, pressure, approach, ha, da, hs, ds = decisions
        rss = None
        if problem.rss and problem.rss_fixed_fraction != 0.:
            rss = (system.variable("rss_fraction", self.loop.seed.get("rss_fraction", [0.]), 1., *RSS_BOUNDS)
                   if problem.rss_fixed_fraction is None else problem.rss_fixed_fraction)
        lvc_pressure, lvc_seed = None, None
        if self.lvc is not None:
            start_pressure = problem.lvc_fixed_pressure_pa
            if start_pressure is None:
                start_pressure = self.loop.seed.get("lvc_flash_pressure", [problem.design[1] - MIN_PRESSURE_DROP_PA])[0]
            lvc_seed = self.loop.seed
            if "lvc_work" not in lvc_seed:
                lvc_seed = self.lvc.seed(problem.design[1], start_pressure, lvc_seed)
            lvc_pressure = system.variable("lvc_flash_pressure", [start_pressure], COMMERCIAL_PRESSURE_SCALE,
                                           *PRESSURE_BOUNDS_PA)
            if problem.lvc_fixed_pressure_pa is not None:
                system.add(lvc_pressure - start_pressure, COMMERCIAL_PRESSURE_SCALE, name="lvc_fixed_flash_pressure_pa")
        cooler_controls = None
        if cooler_starts:
            draw, returned = zip(*cooler_starts, strict=True)
            if depression is None:
                draw = system.variable("ic_draw_fraction", draw, 1., INTERCOOLER_DRAW_MIN, 1.)
            else:
                draw = [.5] * stages
            returned = system.variable("ic_return_k", returned, 100., INTERCOOLER_RETURN_MIN, TEMPERATURE_MAX)
            cooler_controls = [(draw[i], returned[i]) for i in range(stages)]
        self.observables = o = self.loop.build(
            system, alpha, pressure=pressure, approach=approach, absorber_geometry=(ha, da),
            stripper_geometry=(hs, ds), reboiler_temperature_max=problem.t_reb_max_k,
            compression=self.compression,
            cooler_controls=cooler_controls, cooler_seed_depression=problem.cooler_seed_depression_k,
            rss=rss, lvc=self.lvc, lvc_pressure=lvc_pressure, lvc_seed=lvc_seed,
            dynamic_hx_u=problem.dynamic_hx_u, kettle_degradation=problem.degradation_model == "temperature_dependent",
        )
        inputs = _cost_inputs(o, problem)
        o.pop("hx_streams", None)
        self.ledger = capture_island_cost(
            inputs, ha, da, hs, ds, basis=problem.basis, boundary=problem.boundary,
        )
        hx_area = self.ledger["sizes"]["9.3"]
        if problem.hx_area_m2 is not None:
            system.add(hx_area - problem.hx_area_m2, HX_AREA_SCALE, name="fixed_cross_hx_area_m2")
        o.update(zip(DESIGN_NAMES, decisions, strict=True))
        o.update(hx_area_m2=hx_area, c_cap_usd_per_t=self.ledger["c_cap_usd_per_t"])
        if self.compression is not None:
            capture = capture_island_cost(
                inputs, ha, da, hs, ds, basis=problem.basis,
                boundary=replace(problem.boundary, include_compression_drying=False),
            )
            o.update(c_total_usd_per_t=o["c_cap_usd_per_t"], c_cap_usd_per_t=capture["c_cap_usd_per_t"])
            o["c_total_delivered_usd_per_t"] = o["c_total_usd_per_t"] * o["dry_co2_mol_s"] / o["pipeline_co2_mol_s"]
        self.objective = 0.
        if problem.dof:
            target = o["q_reb_gj_per_t"] if problem.mode == "stage1_thermal" else self.ledger["c_cap_usd_per_t"]
            self.objective = target / problem.objective_scale

    def solve(self):
        start = perf_counter()
        ledger = {f"ledger/{key}": value for key, value in _ledger_items(self.ledger)}
        result = self.system.solve(
            self.wall_limit_s, self.objective, expected_dof=self.problem.dof, audit_kkt=True,
            observables={**self.observables, **ledger}, hsl_library=self.hsl_library, checkpoint=self.checkpoint,
        )
        result.update(initialization=self.loop.initialization, flash_branch=self.problem.flash_branch,
                      objective_scale=self.problem.objective_scale)
        self._audit_multipliers(result)
        if "observables" in result:
            obs = result["observables"]
            result["design"] = dict(zip(DESIGN_NAMES, (obs[name] for name in DESIGN_NAMES), strict=True))
            result["c_cap_usd_per_t"], result["hx_area_m2"] = obs["c_cap_usd_per_t"], obs["hx_area_m2"]
            if self.compression is not None:
                result["c_total_usd_per_t"] = obs["c_total_usd_per_t"]
            result["ledger"] = {key.removeprefix("ledger/"): obs.pop(key) for key in ledger}
        blocks = result["blocks"]
        if self.problem.rss_fixed_fraction:
            blocks["rss_fraction"] = np.array([self.problem.rss_fixed_fraction])
        stages = self.problem.intercooler_stages
        cooler_controls = None
        if stages:
            cooler_controls = tuple(zip(blocks.get("ic_draw_fraction", [.5] * stages), blocks["ic_return_k"], strict=True))
            result["absorber_mesh"] = dict(beds=stages + 1, normalized_elevations=_absorber_mesh(self.problem.nodes[0], stages))
        values = [float(blocks[name][0]) if name in blocks else initial
                  for name, initial in zip(DESIGN_NAMES, self.problem.design, strict=True)]
        _, pressure, _, ha, da, hs, ds = values
        try:
            rss = None
            if self.problem.rss and self.problem.rss_fixed_fraction != 0.:
                rss = float(blocks["rss_fraction"][0]) if self.problem.rss_fixed_fraction is None else self.problem.rss_fixed_fraction
            result.update(self.loop.certificate(
                blocks, pressure=pressure, absorber_geometry=(ha, da), stripper_geometry=(hs, ds),
                compression=self.compression, cooler_controls=cooler_controls, rss=rss, lvc=self.lvc,
            ))
            result["flash_branch"] = self.problem.flash_branch
        except (ValueError, RuntimeError) as error:
            result.update(plant_accepted=False, certificate_error=str(error))
        self._acceptance(result)
        if self.problem.cooler_seed_depression_k is not None:
            result["seed_only"] = True
        if self.problem.mode == "preflight_diagnostic":
            result["accepted_without_flood_limit"] = result["accepted"]
            result["flood_violation"] = {
                bed: max(0., details["all"]["flood_max"] - self.problem.f_flood_max)
                for bed, details in result["re_l_branch"].items()
            }
            result.update(accepted=False, failure_signature=[
                *result["failure_signature"], "diagnostic_flood_limit_not_enforced",
            ])
        result["elapsed_s"] = perf_counter() - start
        return result

    def _audit_multipliers(self, result):
        """Return named active sides and unsqueezed physical multipliers in NLP order."""
        system, scale = self.system, self.problem.objective_scale
        result["physical_lam_g"] = scale * result["lam_g"] / np.concatenate(system.row_scales)
        result["physical_lam_x"] = scale * result["lam_x"] / np.concatenate([
            block[3].ravel(order="F") for block in system.blocks
        ])

        def active(name, value, lower, upper, row_scale, dual):
            sides = []
            for side, bound in (("lower", lower), ("upper", upper)):
                for i in np.flatnonzero(np.isfinite(bound) & (lower != upper)
                                        & (abs(value - bound) <= KKT_TOLERANCE)):
                    sides.append(dict(name=name, index=int(i), side=side, value=float(value[i] * row_scale[i]),
                                      bound=float(bound[i] * row_scale[i]), multiplier=float(dual[i])))
            return sides

        cursor = 0
        bounds = []
        for name, _, initial, variable_scale, lower, upper in system.blocks:
            row = slice(cursor, cursor + initial.size)
            flatten = lambda x: x.ravel(order="F")
            bounds.extend(active(
                name, flatten(result["blocks"][name] / variable_scale), flatten(lower / variable_scale),
                flatten(upper / variable_scale), flatten(variable_scale), result["physical_lam_x"][row],
            ))
            cursor = row.stop
        result["active_bounds"] = bounds
        if self.problem.dof and self.problem.mode != "stage1_thermal":
            result.update(_temperature_ceiling_sensitivities(bounds))
        if "scaled_rows" not in result:
            return
        cursor = 0
        constraints = []
        flood_multiplier = 0.
        for name, (lower, upper), row_scale in zip(
            system.row_names, system.row_bounds, system.row_scales, strict=True
        ):
            row = slice(cursor, cursor + len(lower))
            dual = result["physical_lam_g"][row]
            if name and name.endswith("_flooding_fraction"):
                flood_multiplier += float(np.sum(np.maximum(0., dual)))
            constraints.extend(active(name, result["scaled_rows"][row], lower, upper, row_scale, dual))
            cursor = row.stop
        result["active_constraints"] = constraints
        result["lambda_f_flood"] = flood_multiplier

    def _acceptance(self, result):
        obs = result.get("observables", {})
        reasons = []
        reynolds = result.get("reynolds_regime_accepted", {})
        for bed in ("absorber", "stripper"):
            if not reynolds.get(bed):
                reasons.append(f"{bed}_reynolds_regime")
        scaled_kkt = ("scaled_kkt_stationarity_inf", "scaled_kkt_complementarity_inf", "scaled_kkt_dual_sign_inf")
        numerical_kkt = (
            result["numerical_accepted"] and result.get("equality_jacobian_rank") == result["equality_count"]
            and all(result.get(key) is not None and result[key] <= KKT_TOLERANCE for key in scaled_kkt)
        )
        result["kkt_accepted"] = bool(numerical_kkt and not reasons)
        if not numerical_kkt:
            reasons.append("KKT")
        if not result["plant_accepted"]:
            reasons.append("plant_certificate")
        if not np.isfinite(result.get("c_cap_usd_per_t", np.nan)):
            reasons.append("cost")
        if self.problem.dynamic_hx_u:
            ledger = result.get("ledger", {})
            for name, account in HX_ACCOUNTS.items():
                area = ledger.get(f"sizes/{account}", np.nan)
                u = ledger.get(f"heat_exchangers/{name}/u_w_m2_k", np.nan)
                if not all(np.isfinite(value) and value > 0 for value in (area, u)):
                    reasons.append(f"{name}_sizing")
        vapor = np.asarray(obs.get("flash_vapor_flow_mol_s", [np.nan, np.nan]))
        beta, gap = obs.get("flash_beta", np.nan), obs.get("flash_gap", np.nan)
        if self.problem.flash_branch == "flashing":
            phase_stable = np.all(vapor > 0.)
            incipient = abs(beta) <= TOLERANCE
        else:
            phase_stable = (abs(beta) <= TOLERANCE and result.get("flash_bubble_pressure_pa", np.inf)
                            <= obs.get("stripper_top_pressure_pa", -np.inf) + COMMERCIAL_PRESSURE_SCALE * TOLERANCE)
            incipient = abs(gap) <= TOLERANCE
        if not phase_stable:
            reasons.append("flash_phase_stability")
        if incipient:
            reasons.append("flash_incipience_requires_one_sided_check")
        result.update(flash_phase_stable=bool(phase_stable), flash_incipience=bool(incipient))
        absorber_nodes, stripper_nodes = self.problem.nodes
        packed_nodes = (absorber_nodes * (1 + self.problem.intercooler_stages), stripper_nodes)
        result["re_l_branch"] = {
            bed: _hydraulic_summary(audit, nodes)
            for bed, nodes in zip(("absorber", "stripper"), packed_nodes, strict=True)
            if (audit := result.get("hydraulic_audit", {}).get(bed)) is not None
        }
        result.update(accepted=not reasons, failure_signature=reasons)


def _temperature_ceiling_sensitivities(bounds):
    upper = {(b["name"], b["index"]): b for b in bounds if b["side"] == "upper"}
    kettle = upper.get(("reboiler_temperature", 0))
    # The six bulk-flow/temperature slots of the first stripper node end at bottom vapor.
    bottom_vapor = upper.get(("stripper", 5))
    both_active = kettle is not None and bottom_vapor is not None and kettle["bound"] == bottom_vapor["bound"]
    return dict(
        common_ceiling_usd_per_t_k=kettle["multiplier"] + bottom_vapor["multiplier"] if both_active else None,
        common_ceiling_sensitivity="tightening_both_active_bounds" if both_active else None,
        kettle_only_relaxation_usd_per_t_k=(-kettle["multiplier"] if kettle is not None else 0.)
        if bottom_vapor is None else None,
        kettle_only_relaxation_reason="bottom_vapor_bound_active" if bottom_vapor is not None else None,
    )


def _hydraulic_summary(audit, nodes):
    def location(selection):
        re = audit["reynolds_l"][selection]
        gradient = float(max(abs(audit["pressure_gradient_pa_m"][selection])))
        return dict(re_l_min=float(min(re)), re_l_max=float(max(re)),
                    regime="low" if max(re) < 5. else "high" if min(re) >= 5. else "crosses_5",
                    approaches_5=bool(np.any(np.abs(re - 5.) <= .01)),
                    crosses_5=bool(min(re) < 5. <= max(re)),
                    flood_max=float(max(audit["flooding_fraction"][selection])),
                    min_wetting_m_s=float(min(audit["velocity_l_m_s"][selection])),
                    max_pressure_drop_pa_m=gradient, exceeds_1200_pa_m=gradient > 1200.)

    return dict(nodes=location(slice(0, nodes)), midpoints=location(slice(nodes, None)), all=location(slice(None)))


def select_flash_candidate(attempts):
    """Select a certified branch, requiring both one-sided KKT checks at incipience."""
    boundary_rules = {"flash_incipience_requires_one_sided_check", "flash_phase_stability"}
    eligible = [
        [result for result in attempts if result["flash_branch"] == branch
         and result.get("flash_incipience") and result["kkt_accepted"] and result["plant_accepted"]
         and set(result["failure_signature"]) <= boundary_rules]
        for branch in FLASH_BRANCHES
    ]
    units = dict(zip(DESIGN_NAMES, DESIGN_SCALES, strict=True))
    limit = KKT_TOLERANCE
    for flashing, subcooled in product(*eligible):
        if not subcooled["flash_phase_stable"] or flashing["blocks"].keys() != subcooled["blocks"].keys():
            continue
        if all(np.allclose(values, subcooled["blocks"][name], rtol=limit, atol=limit * units.get(name, 1.))
               for name, values in flashing["blocks"].items()):
            subcooled.update(accepted=True, failure_signature=[], flash_boundary_one_sided_kkt=True)
            if "attempt_id" in flashing and "attempt_id" in subcooled:
                pair = {
                    "flashing": flashing["attempt_id"], "subcooled": subcooled["attempt_id"],
                }
                subcooled["flash_boundary_attempt_ids"] = pair
                pairs = subcooled.setdefault("flash_boundary_pairs", [])
                if pair not in pairs:
                    pairs.append(pair)
    accepted = [result for result in attempts if result["accepted"]]
    return min(accepted, key=lambda result: result["objective"]) if accepted else None
