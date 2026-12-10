"""Independent state, slab and differential-enthalpy checks for issue 115."""
import io
from pathlib import Path

import numpy as np
import pytest

from mea_absorption_column.config.column import ENRTL_PRESETS
from mea_absorption_column.Properties.Thermophysical_Properties import density, enthalpy
from mea_absorption_column.Thermodynamics.enrtl import CHARGES, REACTIONS, EnrtlColumnPhase, SPECIES
from mea_absorption_column.Thermodynamics.film_phase import FilmBulk
from mea_absorption_column.Transport.Species_Film import ELEMENTS
from mea_absorption_column.Thermodynamics.reactive_bundle import FIT_A, ReactiveLiquid, bulk_vapor_phase
from mea_absorption_column.Thermodynamics.solvent_inputs import SolventInputs, copy_declarations_for_pinned_engine
from mea_absorption_column.Thermodynamics.vle_calorics import differential_heat

DECLARATIONS = Path('analyses/solver_cost/results/runs/issue21_38fba6d4_7case/candidate/inputs')


@pytest.fixture
def fit_a_inputs(tmp_path):
    return copy_declarations_for_pinned_engine(
        DECLARATIONS / "thermodynamics.json", DECLARATIONS / "3C.transport.json", tmp_path / "fit_a",
    )


@pytest.fixture(params=ENRTL_PRESETS.values())
def liquid(request, fit_a_inputs):
    s = SolventInputs(fit_a_inputs["thermodynamics_input"], fit_a_inputs["transport_input"])
    return EnrtlColumnPhase(request.param, s, s.paths['calorics'])


def test_bulk_film_density_activity_fugacity_and_dilute_ad(liquid):
    t, p, feed = 333.15, 109500., (.25,1.,7.91)
    state = liquid.evaluator.solve(t,feed)
    rho_app = density(t,np.array(feed)/sum(feed),p)[0]
    x, c = liquid.evaluator.species_properties(state,rho_app)
    film = liquid.film_phase
    u = np.r_[t,p,x]
    props = film.point(u).full().ravel()
    np.testing.assert_allclose(x*props[-1], c, rtol=5e-15)
    np.testing.assert_allclose(props[:-1]-np.log(x), [state.ln_gamma[s] for s in SPECIES],atol=5e-14)
    assert float(film.surface_fugacity(u)) == pytest.approx(state.fugacity_CO2_Pa,rel=1e-13)
    u[2] = 1e-8
    jac = film.surface_fugacity.jacobian()(u,0).full().ravel()
    assert np.isfinite(jac).all() and jac[2] > 0
    h = 2e-11
    up, down = u.copy(),u.copy()
    up[2] += h
    down[2] -= h
    assert jac[2] == pytest.approx(float(film.surface_fugacity(up)-film.surface_fugacity(down))/(2*h),rel=2e-8)


def test_six_species_slab(liquid, monkeypatch):
    monkeypatch.syspath_prepend(str(Path('analyses/species_film/scripts').resolve()))
    from film_cases import FilmCases, FilmSolve, conservation
    t, p, molal = 313.15, 109500., 7.
    feed = np.array([.252, 1., 1/(molal * liquid.molar_masses[2])])
    state = liquid.evaluator.solve(t,tuple(feed))
    film = liquid.film_phase
    x,c = liquid.evaluator.species_properties(state,density(t,feed/sum(feed),p)[0])
    kl,kg = 1e-4,1e-6
    cases = FilmCases(phase=film)
    case = cases.case(t, p, feed[0], molal, kl)
    bulk = case["bulk"]
    assert isinstance(bulk, FilmBulk)
    np.testing.assert_allclose(bulk.concentrations, c, rtol=1e-13)
    np.testing.assert_allclose(bulk.log_ratios, np.log(x[film.solutes]/x[2]), atol=1e-13)
    np.testing.assert_allclose(bulk.log_activities, np.log(x) + [state.ln_gamma[s] for s in SPECIES], atol=1e-13)
    rho_app = density(t, feed/sum(feed), p)[0]
    np.testing.assert_allclose(ELEMENTS[:, :6] @ bulk.concentrations / rho_app,
                               ELEMENTS[:, :3] @ (feed / sum(feed)), atol=1e-12)
    assert abs(CHARGES @ bulk.concentrations) / rho_app < 1e-12
    np.testing.assert_allclose(REACTIONS @ bulk.log_activities, bulk.log_constants, atol=1e-11, rtol=0)
    np.testing.assert_array_equal(bulk.native_affinities, np.zeros(2))
    assert bulk.fugacity_pa == pytest.approx(state.fugacity_CO2_Pa, rel=1e-13)
    off = cases.case(t, p, feed[0], molal, kl, gondal_enabled=False)
    assert case["forward"][-1] > 0
    assert off["forward"][-1] == 0
    np.testing.assert_array_equal(off["forward"][:-1], case["forward"][:-1])
    solve = FilmSolve(film,24,case)
    _, values, result = solve.solve(bulk.fugacity_pa,kg,io.StringIO(),20)
    assert abs(result['surface_flux']) < 1e-11
    assert np.max(np.abs(values[9])) < 1e-11
    # Fixed-background slope from two independent calls to the fixed-composition wheel.
    ends = []
    for sign in (-1,1):
        n = x.copy()
        n[0] *= 1 + sign*1e-3
        z = n/sum(n)
        u = np.r_[t,p,z]
        ends.append((z[0]*float(film.point(u)[-1]),float(film.surface_fugacity(u))))
    dc,df = np.subtract(ends[1],ends[0])
    drive = state.fugacity_CO2_Pa*1e-4
    _, values, result = solve.solve(bulk.fugacity_pa+drive,kg,io.StringIO(),20,multiplier=0.)
    expected = drive/(1/kg+(df/dc)/kl)
    assert result['surface_flux'] == pytest.approx(expected,rel=1e-6,abs=0)
    for active, multiplier in ((case, 0.), (case, 1.), (off, 1.)):
        solve = FilmSolve(film, 24, active)
        _, values, result = solve.solve(1.2*bulk.fugacity_pa,kg,io.StringIO(),20,multiplier=multiplier)
        assert result['residual_inf'] <= 1e-6
        cert = conservation(solve,values)
        assert max(cert['omitted_balance_scaled'],cert['charge_scaled'],cert['current_scaled'],
                   max(cert['element_flux_defect_scaled'])) <= 1e-6


def test_fit_a_heat_identity():
    phase = ReactiveLiquid(FIT_A,reuse_states=True)
    vapor = bulk_vapor_phase(str(FIT_A))
    for t in (318.15,338.15):
        ideal = vapor.model.state(t,P=1.,x=[1.,0.,0.,0.],phase='vapor').ideal_enthalpy
        for loading in (.15,.30,.48):
            feed = (loading,1.,7.91)
            p = 109500.
            exact = phase.solve(t,p,feed,caloric=True)['enthalpy_partials'][1] - ideal
            vh = differential_heat(lambda t,f,p:phase.solve(t,p,f)['fugacities_pa'][0],t,feed,p)
            assert abs(exact-vh) <= 50.


def test_liquid_energy_chain_rule(liquid):
    t, f = 333.15, (.35,1.,7.91)
    h,cp,hc,hw = liquid.calorics.properties(t,f,0.)
    vh = differential_heat(lambda t,f,p:liquid.evaluator.solve(t,f).fugacity_CO2_Pa,t,f,0.)
    assert hc - enthalpy(t,[1.,0.,0.,0.],phase='vapor')[0][0] == pytest.approx(vh,abs=.05)
    step=.015
    plus=liquid.calorics.enthalpy(t+step,f,0.)
    minus=liquid.calorics.enthalpy(t-step,f,0.)
    assert cp == pytest.approx((plus-minus)/(2*step),rel=2e-6)


def test_enrtl_reordered_feed_and_reversed_reactions(tmp_path, fit_a_inputs):
    import copy, json, hashlib
    from mea_absorption_column.column import _prepare_conserved_column_in_process
    from mea_absorption_column.config.column import resolve_column_config

    base_solvent = SolventInputs(fit_a_inputs["thermodynamics_input"], fit_a_inputs["transport_input"])
    reordered = copy.deepcopy(base_solvent)
    reordered.feeds = ('carbon-dioxide', 'water', 'monoethanolamine')
    reordered.reactions = {'reactions': list(reversed(base_solvent.reactions['reactions']))}

    p_ref = EnrtlColumnPhase('zhang_que_chen_2011', base_solvent, base_solvent.paths['calorics'])
    p_alt = EnrtlColumnPhase('zhang_que_chen_2011', reordered, reordered.paths['calorics'])

    t, p = 333.15, 109500.
    u_ref = np.array([t, p, 0.25, 1.0, 7.91])
    u_alt = np.array([t, p, 0.25, 7.91, 1.0])
    np.testing.assert_allclose(p_ref(u_ref).full().ravel(), p_alt(u_alt).full().ravel(), rtol=1e-13, atol=1e-12)
    j_ref = p_ref.first_actions(u_ref, tuple(range(6)), (0, 2, 3, 4))
    j_alt = p_alt.first_actions(u_alt, tuple(range(6)), (0, 2, 4, 3))
    np.testing.assert_allclose(j_ref, j_alt, rtol=1e-13, atol=1e-12)
    jh_ref = p_ref.first_actions(u_ref, (6,), (0, 2, 3, 4))
    jh_alt = p_alt.first_actions(u_alt, (6,), (0, 2, 4, 3))
    np.testing.assert_allclose(jh_ref, jh_alt, rtol=1e-13, atol=1e-12)

    state = p_ref.evaluator.solve(t, (0.25, 1.0, 7.91))
    _, c = p_ref.evaluator.species_properties(state, density(t, np.array([0.25, 1.0, 7.91])/9.16, p)[0])
    assert p_alt.trace_hydroxide(t, c) == pytest.approx(p_ref.trace_hydroxide(t, c), rel=1e-13)

    # Full column preparation with explicit feed IDs in the case and reordered declaration (CO2, water, MEA).
    thermo = copy.deepcopy(base_solvent.thermo)
    thermo['liquid_feed_order'] = ['carbon-dioxide', 'water', 'monoethanolamine']
    tfile = tmp_path / 'thermodynamics.json'
    tfile.write_text(json.dumps(thermo, indent=2))
    case_payload = json.loads(base_solvent.case_path.read_text())
    case_payload['physical_inputs']['liquid_feed_ids'] = ['carbon-dioxide', 'monoethanolamine', 'water']
    cfile = tmp_path / 'case_3c_explicit.json'
    cfile.write_text(json.dumps(case_payload, indent=2))
    transport = json.loads((DECLARATIONS/'3C.transport.json').read_text())
    transport['thermodynamic_input'] = str(tfile)
    transport['thermodynamic_input_sha256'] = hashlib.sha256(tfile.read_bytes()).hexdigest()
    transport['hydraulic_density'] = 'correlation'
    transport['case'] = {'repository_path': str(cfile), 'sha256': hashlib.sha256(cfile.read_bytes()).hexdigest()}
    trfile = tmp_path / '3C.transport.json'
    trfile.write_text(json.dumps(transport, indent=2))

    ref_req = json.loads(Path('analyses/solver_cost/results/runs/issue21_38fba6d4_7case/candidate/3C/3C-33-1-seed-1.json').read_text())['request']
    ref_req['model'] = {'thermo_model': 'enrtl_zhang2011', 'film_model': 'enhancement_reference'}
    ref_req['initialization'] = {'values': {}}
    ref_req['numerics']['solver_settings'].update(nodes=9, liquid_density_source='correlation')
    ref_req['dependencies'] = copy_declarations_for_pinned_engine(
        DECLARATIONS / "thermodynamics.json",
        Path("analyses/enrtl_comparison/results/runs/issue115_species_film/inputs/3C.transport.json"),
        tmp_path / "reference",
    )
    alt_req = copy.deepcopy(ref_req)
    alt_req['case']['physical_input_file'] = str(cfile)
    alt_req['dependencies']['thermodynamics_input'] = str(tfile)
    alt_req['dependencies']['transport_input'] = str(trfile)
    prep_ref = _prepare_conserved_column_in_process(resolve_column_config(ref_req))
    prep_alt = _prepare_conserved_column_in_process(resolve_column_config(alt_req))
    y_test = np.ones((12, 9))
    y_test[0], y_test[1], y_test[2], y_test[3] = 2.43, 76.98, 1.65, 1.56
    y_test[4], y_test[5], y_test[6] = 318.15, 316.75, 110900.0
    y_test[7:11] = 0.01
    y_test[11] = 0.1
    b_ref = np.asarray(prep_ref['assembly']['boundary'](y_test[:, 0], y_test[:, -1])).ravel()
    b_alt = np.asarray(prep_alt['assembly']['boundary'](y_test[:, 0], y_test[:, -1])).ravel()
    np.testing.assert_allclose(b_alt, b_ref, rtol=1e-13, atol=1e-12)
    n_ref = [np.asarray(v).ravel() for v in prep_ref['assembly']['node'](0.0, y_test[:, 0])]
    n_alt = [np.asarray(v).ravel() for v in prep_alt['assembly']['node'](0.0, y_test[:, 0])]
    for a, b in zip(n_alt, n_ref, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)


def test_recover_certify_enforces_enrtl_wheel_identity(monkeypatch, tmp_path):
    import copy, json
    from mea_absorption_column.config.column import resolve_column_config
    monkeypatch.syspath_prepend(str(Path('analyses/enrtl_comparison/scripts/issue115_species_film').resolve()))
    from recover import certify

    source = Path('analyses/enrtl_comparison/results/runs/issue115_species_film/previous_attempts/2C_zhang_33_seed_1796259919890485340/attempt.json')
    assert source.exists()
    record = json.loads(source.read_text())
    root = str(Path.cwd().resolve())
    old_root = str(Path(record['config']['dependencies']['dataset']).parents[4])
    record = json.loads(json.dumps(record).replace(old_root, root))
    request = copy.deepcopy(record['config'])
    request.pop('resolved_config_sha256', None)
    request.pop('engine', None)
    dependencies = request['dependencies']
    request['dependencies'] = copy_declarations_for_pinned_engine(
        dependencies['thermodynamics_input'], dependencies['transport_input'], tmp_path / 'declarations',
    )
    config = resolve_column_config(request)
    # Use the saved profile as state data for a synthetic record on the current Engine.
    record['config'] = config.as_dict()
    record['failure']['last_checkpoint']['engine']['actual_sha256'] = config.engine.sha256
    source = tmp_path / 'endpoint.json'
    source.write_text(json.dumps(record))
    bad = copy.deepcopy(record)
    bad['enrtl_wheel_sha256'] = '0' * 64
    with pytest.raises(ValueError, match='eNRTL wheel identity differs'):
        certify(source, bad, request)
    with pytest.raises(ValueError, match='lacks enrtl_wheel_sha256'):
        certify(source, record, request)
    cert = certify(source, record, request, allow_unlabelled_recertification=True)
    assert cert['physical_certification']['accepted'] is True
    assert cert['enrtl_wheel_recertified_from_unlabelled'] is True
