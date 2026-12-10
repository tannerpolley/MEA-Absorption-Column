"""B1 checks on true MDEA species at 40 bar, including two neutral orderings."""

import io
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from mea_absorption_column.Thermodynamics.casadi_reactive import build_loading_path_function
from mea_absorption_column.Thermodynamics.film_phase import FilmPhase
from mea_absorption_column.Thermodynamics.reactive_bundle import engine_liquid
from mea_absorption_column.Transport.shahid_transport import MdeaFilmTransport, ShahidTransport

ROOT = Path(__file__).resolve().parents[1]
R2 = ROOT / 'analyses/mdea_shahid_r2/results/runs/issue102_exploratory_r2'
DECL = ROOT / 'analyses/bvp_solution_methods/results/runs/issue85_stage4_20261030/declared/declaration.json'
B1 = ROOT / 'src/mea_absorption_column/data/epcsaft_datasets/MDEA_B1_217026ab'
IONS = ROOT / 'analyses/rigorous_film_inputs/transport/ionic_diffusivities.json'
sys.path.insert(0, str(ROOT / 'analyses/species_film/scripts'))
from film_cases import FilmSolve, conservation


@pytest.fixture(scope="module", params=[False, True], ids=["declared", "permuted"])
def phase(request):
    return make_phase(request.param)


def make_phase(permuted):
    decl = json.loads(DECL.read_text())
    if permuted:
        indices = [6, 3, 7, 2, 0, 5, 1, 4]
        decl['species_order'] = [decl['species_order'][i] for i in indices]
        decl['components']['rows'] = [[row[i] for i in indices] for row in decl['components']['rows']]
    liquid = engine_liquid(
        B1,
        B1 / 'caloric.json',
        declarations=decl,
        reaction_path=R2 / 'liquid-reactions.json',
        row_tolerance=1e-10,
    )
    return FilmPhase(liquid)


def inputs(phase, t, loading):
    feed = [loading, 12.0, 1.0]
    bulk = phase.bulk(t, 4e6, feed)
    x = bulk.concentrations / bulk.concentrations.sum()
    return feed, bulk, np.r_[t, 4e6, x]


def test_mdea_standalone_loading_path_preserves_enthalpy(phase):
    liquid = phase.liquid
    feed, _, _ = inputs(phase, 325., .40)
    bulk = np.array([325., 4e6, *feed])
    loading = .15
    surface = bulk.copy()
    surface[liquid.co2_input] *= np.exp(loading)
    full = build_loading_path_function(liquid)
    values, _ = full(bulk, loading)
    assert values.numel() == liquid.output_index["total-enthalpy"] + 1
    native = liquid.actions(surface, (liquid.enthalpy,))[0]
    expected = native * float(np.sum(values[:liquid.amount_count]))
    assert float(values[-1]) / 1e6 == pytest.approx(expected / 1e6, abs=1e-12, rel=0.)


@pytest.mark.parametrize("t", [303.15, 325.0, 348.0])
@pytest.mark.parametrize("loading", [0.01, 0.40, 0.85])
def test_native_affinities_and_actions(phase, t, loading):
    feed, bulk, u = inputs(phase, t, loading)
    np.testing.assert_allclose(
        phase.stoichiometry @ bulk.log_activities - bulk.log_constants,
        bulk.native_affinities,
        rtol=0,
        atol=1e-12,
    )
    x = u[2:]
    gamma = np.asarray(phase.thermodynamic_factors(u)).ravel()
    for i, factor in zip(phase.neutrals, gamma, strict=True):
        endpoints = []
        for sign in (-1, 1):
            composition = x.copy()
            composition[i] *= 1 + sign * 1e-4
            composition /= composition.sum()
            values = phase.actions(np.r_[u[:2], composition], ())
            endpoints.append([values[i], np.log(composition[i] * values[-1])])
        da, dc = np.diff(endpoints, axis=0)[0]
        assert factor == pytest.approx(da / dc, rel=1e-5)
    # Fractional perturbations keep the trace ions positive. Compare
    # logarithmic composition actions on their own species amount scale.
    axes = [(0, 0.002, 1.0), (1, 40.0, 1.0)]
    axes.extend((i + 2, x[i] * 1e-4, x[i]) for i in phase.solutes if i != phase.meah)
    for j, h, scale in axes:
        direction = phase._direction(j)
        step = h * np.r_[direction.temperature, direction.pressure, direction.composition]
        for fun in (phase, phase.thermodynamic_factors):
            evaluate = (lambda u, d=(): phase.actions(u, (), d)) if fun is phase else fun.evaluate
            exact = evaluate(u, (j,))
            fd = (evaluate(u + step) - evaluate(u - step)) / (2 * h)
            np.testing.assert_allclose(scale * exact, scale * fd, atol=1e-5, rtol=1e-5)


def film_case(phase):
    t = 323.15
    feed, bulk, u = inputs(phase, t, 0.4)
    transport = MdeaFilmTransport(phase, ShahidTransport(), IONS)
    d, delta, rates, ha = transport.coefficients(t, feed, bulk.concentrations, 1e-4)
    return dict(
        tp=u[:2],
        bulk=bulk,
        diffusion=np.asarray(d).ravel(),
        thickness=float(delta),
        forward=np.asarray(rates).ravel(),
        hatta=float(ha),
    )


def solve(phase, case, drive, factor=1.0, **options):
    solver = FilmSolve(phase, 24, case, **options)
    u, v, result = solver.solve(case["bulk"].fugacity_pa + drive, 2e-6, io.StringIO(), 40.0, factor)
    assert result['residual_inf'] <= 1e-6, result
    checks = conservation(solver, v)
    for key in ('omitted_balance_scaled', 'charge_scaled', 'current_scaled', 'element_flux_defect_scaled'):
        assert np.max(checks[key]) <= 1e-6
    return result['surface_flux'], u, v


def test_zero_drive_slab_and_rates(phase):
    case = film_case(phase)
    b = case['bulk']
    assert abs(solve(phase, case, 0.0)[0]) <= 1e-12
    drive = b.fugacity_pa * 1e-4
    x = b.concentrations / b.concentrations.sum()
    gamma = float(phase.thermodynamic_factors(np.r_[case['tp'], x])[0])
    slope = b.fugacity_pa / b.concentrations[phase.co2] * gamma
    expected = drive / (1 / 2e-6 + slope / 1e-4)
    flux = solve(phase, case, drive, 0.0)[0]
    assert abs(flux - expected) / abs(expected) < 1e-6
    flux, u, v = solve(phase, case, 1500.0)
    # Independent concentration law on the first film cell.
    n = len(phase.solutes)
    log_ratios = b.log_ratios + u[n : 2 * n]
    xc = np.insert(np.exp(log_ratios), phase.water, 1.0)
    xc /= xc.sum()
    c = xc * phase.actions(np.r_[case['tp'], xc], ())[-1]
    t = case['tp'][0]
    expected = (
        -c[phase.co2]
        * np.array(
            [
                1.19e5 * np.exp(-5103 / t) * c[phase.amine],
                2.327e8 * np.exp(-5090.9 / t) * c[phase.forward_partners[1]],
            ]
        )
        * np.expm1(np.asarray(v[8])[:, 0])
    )
    np.testing.assert_allclose(np.asarray(v[9])[:, 0], expected, rtol=1e-7)
    assert np.all(expected > 0)
    assert flux > 0


def test_surface_flux_under_both_neutral_permutations():
    fluxes = []
    for permuted in (False, True):
        p = make_phase(permuted)
        flux, _, values = solve(p, film_case(p), 1500.0)
        fluxes.append(dict(zip([p.feed_ids[i] for i in p.solutes], np.asarray(values[1])[:, 0], strict=True)))
    np.testing.assert_allclose(
        [fluxes[0][s] for s in fluxes[0]],
        [fluxes[1][s] for s in fluxes[0]],
        rtol=1e-6,
        atol=abs(fluxes[0]['carbon-dioxide']) * 1e-6,
    )


def test_four_reaction_limit(phase):
    case = film_case(phase)
    eq = solve(phase, case, 200.0, equilibrium=True)[0]
    fluxes = [solve(phase, case, 200.0, factor, finite_rate_sources=True)[0] for factor in (1e2, 1e5)]
    assert abs(fluxes[-1] - eq) < 0.002 * abs(eq) < abs(fluxes[0] - eq)


def test_common_shahid_hydraulics_and_gas_transfer(monkeypatch):
    import casadi as ca

    monkeypatch.syspath_prepend(str(ROOT / 'analyses/mdea_shahid_r2/scripts/issue102_exploratory_r2'))
    import run_r2 as ref

    seed = json.loads(
        (R2.parent / 'issue102_part_a_thermal_pinch/attempts/wall_15_amb_298.15.json').read_text()
    )
    col = ref.Column(ref.DEFAULTS)
    from mea_absorption_column.BVP.Coupled_Column import build_coupled_column_functions

    with pytest.raises(ValueError, match="explicit column and film transport"):
        build_coupled_column_functions(
            col.liquid, col.vapor, species_diffusivities=None, co2_model="species_film"
        )
    tr = ShahidTransport()
    for idx in (0, len(seed['nodes']) // 2, -1):
        raw = seed['nodes'][idx]
        u = ca.DM([*seed['states'][idx], raw['liquid_holdup']])
        l = ca.vertcat(u[0], u[1], col.fl[2])
        v = ca.vertcat(u[2], u[3], col.fv[2])
        y = np.asarray(v).ravel() / float(ca.sum1(v))
        _, _, _, _, vap, h = col.balance(u, [0.0, 0.0, 0.0])
        _, cp, _ = col.caloric(ca.vertcat(u[5], u[6], v))
        pack = ref.PACKING
        h_l, ae, dp = tr.hydraulics(u, l, v, *[h[i] for i in range(4)], ref.AREA, pack)
        dl, kl, kg, heat = tr.transfer(u, l, v, h, ref.AREA, pack, cp, vap[2])
        mu, _, _ = tr.liquid(u[4], l)
        muv, dv = ref.vapor_transport(float(u[5]), float(u[6]), y)
        ul, uv = np.array(h[:2]).ravel() / ref.AREA
        ref_kl = ref.liquid_mass_transfer_expression(
            raw['co2_diffusivity_m2_s'], raw['liquid_viscosity_pa_s'], float(h[2]), ul, pack
        )
        ref_kg = [
            ref.gas_mass_transfer_expression(
                d, muv, float(h[3]), uv, pack[1] - raw['liquid_holdup'], float(u[5]), pack
            )
            for d in dv
        ]
        ref_heat = ref.heat_transfer_expression(
            float(u[6]), ref_kg[0], muv * float(cp) / (y @ ref.MW_V) / 0.75, float(cp), float(vap[2]), dv[0]
        )
        ref_dp = ref.pressure_drop_expression(
            raw['liquid_holdup'],
            float(h[2]),
            float(h[3]),
            raw['liquid_viscosity_pa_s'],
            muv,
            ref.AREA,
            ul,
            uv,
            pack,
        )
        np.testing.assert_allclose(
            [float(x) for x in (mu, h_l, ae, dp, dl, kl, kg[0], kg[1], heat)],
            [
                raw['liquid_viscosity_pa_s'],
                raw['liquid_holdup'],
                raw['area_m2_m3'] * ref.AREA,
                ref_dp,
                raw['co2_diffusivity_m2_s'],
                ref_kl,
                *ref_kg,
                ref_heat,
            ],
            rtol=1e-10,
            atol=1e-15,
        )


def test_bx_area_only_isolates_wetted_area_and_campaign_rejects_failed_replay(monkeypatch, tmp_path):
    import json
    from mea_absorption_column.Transport.shahid_transport import ShahidTransport

    packing = np.array([500.0, 0.97, 0.203, 0.35, 0.017, 0.292, 0.119])
    bx_packing = packing.copy()
    bx_packing[:2] = 492.0, 0.90
    area = np.pi * (0.046**2) / 4.0
    state = np.array([0.002, 0.05, 0.01, 1e-6, 320.0, 320.0, 40e5, 0.08, 0.0, 0.0, 0.0, 0.0])
    lf = np.array([0.002, 0.05, 0.005])
    vf = np.array([0.01, 1e-6, 0.02])
    tsai = ShahidTransport("weiland", "tsai", 1.0)
    bx_only = ShahidTransport("weiland", "bx_area_only", 1.0)
    bx = ShahidTransport("weiland", "bx", 1.0)
    h_tsai = [float(v) for v in tsai.hydraulics(state, lf, vf, 1.6e-6, 5e-4, 1020.0, 28.0, area, packing)]
    h_only = [float(v) for v in bx_only.hydraulics(state, lf, vf, 1.6e-6, 5e-4, 1020.0, 28.0, area, packing)]
    h_bx = [float(v) for v in bx.hydraulics(state, lf, vf, 1.6e-6, 5e-4, 1020.0, 28.0, area, bx_packing)]
    assert h_only[0] == pytest.approx(h_tsai[0], rel=1e-13)
    assert h_only[2] == pytest.approx(h_tsai[2], rel=1e-13)
    assert h_only[1] == pytest.approx(h_bx[1], rel=1e-13)

    monkeypatch.syspath_prepend(str(Path("analyses/mdea_shahid_r2/scripts/issue102_part_b_species_film").resolve()))
    import campaign

    stale = tmp_path / "pinto.json"
    stale.write_text(json.dumps({"dry_removal": 54.39, "status": "Solve_Succeeded", "physical_checks_pass": True}))
    out = campaign.run(tmp_path, "pinto", ["--viscosity", "pinto"], tmp_path / "missing_seed.npz", 30)
    assert out is None
    assert json.loads(stale.read_text())["dry_removal"] == 54.39
    logs = list((tmp_path / "_attempts").glob("pinto_*/pinto.log"))
    assert len(logs) == 1 and "FileNotFoundError" in logs[0].read_text()
