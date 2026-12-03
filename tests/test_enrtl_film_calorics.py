"""Independent state, slab and differential-enthalpy checks for issue 115."""
import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mea_absorption_column.config.column import ENRTL_PRESETS
from mea_absorption_column.Properties.Thermophysical_Properties import density, enthalpy
from mea_absorption_column.Thermodynamics.enrtl import EnrtlColumnPhase, SPECIES
from mea_absorption_column.Thermodynamics.reactive_bundle import FIT_A, ReactiveLiquid, bulk_vapor_phase
from mea_absorption_column.Thermodynamics.solvent_inputs import SolventInputs
from mea_absorption_column.Thermodynamics.vle_calorics import differential_heat

DECLARATIONS = Path('analyses/solver_cost/results/runs/issue21_38fba6d4_7case/candidate/inputs')


@pytest.fixture(params=ENRTL_PRESETS.values())
def liquid(request):
    s = SolventInputs(DECLARATIONS/'thermodynamics.json', DECLARATIONS/'3C.transport.json')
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
    from film_cases import FilmSolve, conservation
    from mea_absorption_column.Transport.Species_Film import FilmTransport
    t, p, feed = 313.15,109500.,np.array([.252,1.,7.91])
    state = liquid.evaluator.solve(t,tuple(feed))
    film = liquid.film_phase
    x,c = liquid.evaluator.species_properties(state,density(t,feed/sum(feed),p)[0])
    kl,kg = 1e-4,1e-6
    bulk = SimpleNamespace(concentrations=c,log_ratios=np.log(x[film.solutes]/x[2]),
                           native_affinities=np.zeros(2))
    d, thickness, rates, ha = FilmTransport(Path('analyses/rigorous_film_inputs'), film).coefficients(
        t,feed,c,kl)
    case = dict(bulk=bulk,tp=[t,p],diffusion=d,thickness=thickness,forward=rates,hatta=ha)
    solve = FilmSolve(film,24,case)
    _, values, result = solve.solve(state.fugacity_CO2_Pa,kg,io.StringIO(),30)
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
    _, values, result = solve.solve(state.fugacity_CO2_Pa+drive,kg,io.StringIO(),30,multiplier=0.)
    expected = drive/(1/kg+(df/dc)/kl)
    assert result['surface_flux'] == pytest.approx(expected,rel=1e-6,abs=0)
    for multiplier in (0.,1.):
        _, values, result = solve.solve(1.2*state.fugacity_CO2_Pa,kg,io.StringIO(),30,multiplier=multiplier)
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
