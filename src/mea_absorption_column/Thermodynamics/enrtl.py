"""Standalone six-species liquid equilibrium, in the absorber's species order."""
from functools import cached_property, lru_cache

import mea_enrtl
import numpy as np

SPECIES = ("CO2", "MEA", "H2O", "MEAH+", "MEACOO-", "HCO3-")


class EnrtlLiquid:
    def __init__(self, preset):
        self.model = mea_enrtl.load(preset)
        if set(self.model.species) != set(SPECIES):
            raise ValueError("Unexpected eNRTL species set")
        self.stats = {"solves": 0, "outside_validated_domain": 0, "max_residual": 0.0}
        self.solve = lru_cache(maxsize=2048)(self._solve)

    def _solve(self, temperature, feed):
        state = self.model.solve(temperature, dict(zip(SPECIES[:3], feed, strict=True)))
        self.stats["solves"] += 1
        self.stats["max_residual"] = max(self.stats["max_residual"], state.residual)
        self.stats["outside_validated_domain"] += int(not state.in_validated_domain)
        return state

    @cached_property
    def fixed_composition(self):
        """Pinned compiled mixture fugacity and aqueous-reference ln gamma in absorber order."""
        import casadi as ca
        wheel_identity()
        t, x = ca.MX.sym("t"), ca.MX.sym("x", len(SPECIES))
        to_wheel = [SPECIES.index(name) for name in self.model.species]
        from_wheel = [self.model.species.index(name) for name in SPECIES]
        fugacity, gamma = self.model._fugacity(t, x[to_wheel])
        return ca.Function("enrtl_fixed", [t, x], [fugacity, gamma[from_wheel]])

    @cached_property
    def equilibrium_actions(self):
        """Implicit derivatives of ln(f) along the public wheel equilibrium."""
        import casadi as ca
        from ..config.Constants import R
        t, q = ca.MX.sym("t"), ca.MX.sym("log_amounts", 6)
        kp, kpp = ca.MX.sym("dlnK_dT", 2), ca.MX.sym("d2lnK_dT2", 2)
        n = ca.exp(q)
        x = n / ca.sum1(n)
        f, gamma = self.fixed_composition(t, x)
        ln_f = ca.log(f)
        eq = ca.vertcat(ca.DM(REACTIONS) @ (ca.log(x) + gamma),
                        ca.DM(COMPONENTS) @ n, ca.dot(CHARGES,n))
        jac = ca.jacobian(eq,q)
        qt = ca.solve(jac, ca.vertcat(kp, ca.DM.zeros(4)) - ca.jacobian(eq,t))
        qw = ca.solve(jac, ca.DM([0,0,0,0,1,0]))
        heat = -R*t**2 * (ca.jacobian(ln_f,t) + ca.jtimes(ln_f,q,qt))
        heat_t = ca.jacobian(heat,t) + ca.jtimes(heat,q,qt) + ca.jtimes(heat,kp,kpp)
        heat_function = ca.Function("enrtl_heat_actions", [t,q,kp,kpp],
                                    [ca.vertcat(heat,heat_t,ca.jtimes(heat,q,qw))])
        feed_rhs = ca.vertcat(ca.DM.zeros(2,3), ca.DM.eye(3), ca.DM.zeros(1,3))
        dn = ca.diag(n) @ ca.horzcat(qt, ca.DM.zeros(6), ca.solve(jac,feed_rhs))
        amount_function = ca.Function("enrtl_equilibrium_amount_actions", [t,q,kp], [dn])
        return heat_function, amount_function

    def equilibrium_constants(self, t):
        state = self.solve(t,(.3,1.,7.9))
        return REACTIONS @ np.array([np.log(state.true_mole_fractions[s])+state.ln_gamma[s] for s in SPECIES])

    @lru_cache(maxsize=4096)
    def constant_slopes(self, temperature):
        # Equilibrium constants are independent of feed. Recover them using
        # the public equilibrated activities and differentiate only in T.
        dt = .05
        k0 = self.equilibrium_constants(temperature)
        km = self.equilibrium_constants(temperature - dt)
        kp = self.equilibrium_constants(temperature + dt)
        return (kp-km)/(2*dt), (kp+km-2*k0)/dt**2

    def heat_actions(self, temperature, feeds):
        kp, kpp = self.constant_slopes(temperature)
        amounts = []
        for feed in feeds:
            state = self.solve(temperature, tuple(feed))
            amounts.append([state.true_amounts[s]*sum(feed) for s in SPECIES])
        return np.asarray(self.equilibrium_actions[0](temperature, np.log(np.asarray(amounts).T), kp, kpp))

    @staticmethod
    def species_properties(state, apparent_density):
        fractions = np.array([state.true_mole_fractions[name] for name in SPECIES])
        # Upstream amounts are mol true species per mol of total apparent feed.
        concentrations = apparent_density * np.array([state.true_amounts[name] for name in SPECIES])
        return fractions, concentrations


# Columns follow SPECIES. Rows conserve apparent CO2, MEA and H2O.
COMPONENTS = np.array([[1, 0, 0, 0, 1, 1], [0, 1, 0, 1, 1, 0], [0, 0, 1, 0, 0, 1]])
REACTIONS = np.array([[-1, -2, 0, 1, 1, 0], [-1, -1, -1, 1, 0, 1]])
CHARGES = np.array([0, 0, 0, 1, -1, -1])


@lru_cache(maxsize=1)
def wheel_identity():
    import hashlib
    import json
    from importlib.metadata import distribution
    from pathlib import Path
    from urllib.parse import unquote, urlparse

    pin = json.loads((Path(__file__).resolve().parents[3] / 'integration/mea_enrtl.json').read_text())
    package = distribution('mea-enrtl')
    origin = json.loads(package.read_text('direct_url.json'))
    wheel = Path(unquote(urlparse(origin['url']).path))
    if wheel.name != pin['wheel'] or hashlib.sha256(wheel.read_bytes()).hexdigest() != pin['sha256']:
        raise ValueError('Fixed-composition eNRTL requires the pinned 0.1.0 wheel')
    return pin['sha256']


class EnrtlFilmPhase:
    """Fixed-composition activities and interfacial fugacity with exact CasADi actions."""

    water, meah = 2, 3
    solutes = [0, 1, 3, 4, 5]
    charge = CHARGES
    stoichiometry = REACTIONS
    instantaneous = []
    finite_projection = [[1, 0], [1, 0], [0, 1]]
    # F1, F2 and OH forward powers after eliminating instantaneous proton exchange.
    reactants = [[1, 2, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0], [1, 1, 1, -1, 0, 0]]

    def __init__(self, liquid):
        import casadi as ca
        from ..Properties.Thermophysical_Properties import density_expression
        wheel_identity()
        self.liquid, self.feed_ids = liquid, liquid.component_ids
        u = ca.MX.sym('film_inputs', 8)
        amounts = u[2:]
        x = amounts / ca.sum1(amounts)
        # Sole access to the compiled fixed-composition function in wheel 0.1.0.
        # Its first result includes the mixed-solvent Henry reference.
        fugacity, gamma = liquid.evaluator.fixed_composition(u[0], x)
        log_a = ca.log(x) + gamma
        app = ca.DM(COMPONENTS) @ x
        s = ca.sum1(app)
        rho = density_expression(u[0], ca.vertsplit(app / s), u[1])[0] / s
        self.point = ca.Function('enrtl_film_properties', [u], [ca.vertcat(log_a, rho)])
        self.surface_fugacity = ca.Function('enrtl_surface_fugacity', [u], [fugacity])
        # Fick diffusivities are converted to mobilities for aqueous-reference
        # activities. Differentiate along addition of one neutral solute only.
        log_c = ca.log(x * rho)
        da, dc = ca.jacobian(log_a, u), ca.jacobian(log_c, u)
        self.thermodynamic_factors = ca.Function('enrtl_neutral_factors', [u], [
            ca.vertcat(*[da[j, 2+j] / dc[j, 2+j] for j in (0,1)])])

    def property_callback(self, points):
        return self.point.map(points)

    def bulk(self, temperature, pressure, feed):
        """Equilibrated six-species film bulk on the aqueous activity reference."""
        from .film_phase import FilmBulk

        evaluator = self.liquid.evaluator
        state = evaluator.solve(temperature, self.liquid._wheel_feed(feed))
        amounts = np.array([state.true_amounts[name] for name in SPECIES])
        x = amounts / amounts.sum()
        point = [temperature, pressure, *x]
        *log_a, rho = self.point(point).full().ravel()
        return FilmBulk(np.log(x[self.solutes] / x[self.water]), x * rho,
                        np.array(log_a), evaluator.equilibrium_constants(temperature),
                        np.zeros(len(self.stoichiometry)), float(self.surface_fugacity(point)))


class EnrtlColumnPhase:
    """Six true species with apparent feed, VLE loading calorics and correlation volume."""

    kind = 'liquid'
    name = 'enrtl_column_liquid'
    charges = CHARGES
    canonical_feeds = ('carbon-dioxide', 'monoethanolamine', 'water')
    component_ids = ('carbon-dioxide', 'monoethanolamine', 'water', 'protonated-monoethanolamine',
                     'carbamate-anion', 'bicarbonate-anion')
    components = dict(zip(('co2', 'amine:monoethanolamine', 'water'), COMPONENTS, strict=True))

    def __init__(self, preset, solvent, thermal_reference):
        import casadi as ca
        import json
        from .casadi_reactive import ActionCallback
        from .solvent_inputs import formula_masses
        from .vle_calorics import VleCalorics
        from ..Properties.Thermophysical_Properties import vapor_pressure

        self.evaluator = EnrtlLiquid(preset)
        self.roles = solvent.roles
        self.feed_ids = tuple(solvent.feeds)
        if len(self.feed_ids) != 3 or set(self.feed_ids) != set(self.canonical_feeds):
            raise ValueError(f"Six-species eNRTL requires apparent feeds {self.canonical_feeds}, got {self.feed_ids}")
        self.feed_index = {name: i for i, name in enumerate(self.feed_ids)}
        self.co2_input = 2 + self.feed_index['carbon-dioxide']
        self._to_wheel = tuple(self.feed_index[name] for name in self.canonical_feeds)
        self._from_wheel_cols = [0, 1] + [2 + self.canonical_feeds.index(name) for name in self.feed_ids]
        self.molar_masses = formula_masses(solvent.thermo, self.component_ids, solvent.mapping)
        self.output_ids = tuple('amount:'+name for name in self.component_ids) + (
            'fugacity:carbon-dioxide', 'fugacity:water', 'molar-density', 'total-enthalpy')
        self.output_index = {name:i for i, name in enumerate(self.output_ids)}
        self.film_phase = EnrtlFilmPhase(self)
        self.solve = lru_cache(maxsize=4096)(self._amounts)
        self.calorics = VleCalorics(self.evaluator)
        refs = json.loads(thermal_reference.read_text())['components']
        self.formation = np.array([
            refs[name]['formation_enthalpy_j_per_mol'] if name in ('carbon-dioxide', 'water') else 0.
            for name in self.feed_ids
        ])
        reactions_by_name = {row['name']: row['correlation'] for row in solvent.reactions['reactions']}
        if 'R1' not in reactions_by_name or 'R5' not in reactions_by_name:
            raise KeyError("Six-species eNRTL hydroxide closure requires named reactions R1 and R5")
        self.r1, self.r5 = reactions_by_name['R1'], reactions_by_name['R5']
        self._amount_callback = ActionCallback('enrtl_amounts', self, tuple(range(6)))
        self._enthalpy_callback = ActionCallback('enrtl_enthalpy', self, (6,))
        u = ca.MX.sym('bulk_inputs', 5)
        n = self._amount_callback(u)
        x = n / ca.sum1(n)
        point = ca.vertcat(u[:2], x)
        props = self.film_phase.point(point)
        self._properties = ca.Function('enrtl_bulk', [u], [ca.vertcat(
            n, self.film_phase.surface_fugacity(point), ca.exp(props[2])*vapor_pressure(u[0]),
            props[-1], self._enthalpy_callback(u) + ca.dot(self.formation, u[2:]))])

    def __call__(self, inputs):
        return self._properties.call([inputs], True, False)[0]

    def _wheel_feed(self, feed):
        return tuple(feed[i] for i in self._to_wheel)

    def flow(self, co2, water, fixed):
        import casadi as ca
        by_name = {
            'carbon-dioxide': co2,
            'water': water,
            'monoethanolamine': fixed[self.feed_index['monoethanolamine']],
        }
        return ca.vertcat(*[by_name[name] for name in self.feed_ids])

    def _amounts(self, inputs):
        t, _, *feed = inputs
        wheel_feed = self._wheel_feed(feed)
        state = self.evaluator.solve(t, wheel_feed)
        return np.array([state.true_amounts[name] * sum(wheel_feed) for name in SPECIES])

    def actions(self, inputs, observables, directions=()):
        u = tuple(np.asarray(inputs).ravel())
        if directions:
            return self.first_actions(u, observables, directions).ravel()
        if observables == (6,):
            return [self.calorics.enthalpy(u[0], self._wheel_feed(u[2:]), 0.)]
        return self.solve(u)

    def first_actions(self, inputs, observables, indices):
        u = np.asarray(inputs).ravel()
        if observables == (6,):
            wf = self._wheel_feed(u[2:])
            h, cp, carbon, water = self.calorics.properties(u[0], wf, 0.)
            mea = (h - carbon*wf[0] - water*wf[2])/wf[1]
            partials = {'carbon-dioxide': carbon, 'monoethanolamine': mea, 'water': water}
            row = [cp, 0., *[partials[name] for name in self.feed_ids]]
            return np.array([row])[:, list(indices)]
        kp, _ = self.evaluator.constant_slopes(u[0])
        derivative = np.asarray(self.evaluator.equilibrium_actions[1](u[0], np.log(self.solve(tuple(u))), kp))
        return derivative[:, self._from_wheel_cols][:, list(indices)]

    def enthalpy_temperature_derivative(self, inputs):
        return self.calorics.properties(inputs[0], self._wheel_feed(inputs[2:]), 0.)[1]

    def trace_hydroxide(self, t, c):
        """Ideal-molality trace kinetic prefactor; OH is absent from the six-species balances."""
        import casadi as ca
        def log_k(row):
            return row['a'] + row['b']/t + row['c']*ca.log(t/row['reference_temperature']) + row['d']*t
        mw = self.molar_masses[2]
        # Convert R1's two aqueous ions from mole fraction to mol/kg H2O.
        # R5 already uses molality. Use ideal molal MEA/MEAH+ and wheel water activity.
        kb = ca.exp(log_k(self.r1) - log_k(self.r5)) / mw**2
        log_aw = self.film_phase.point(ca.vertcat(t, 0., c/ca.sum1(c)))[2]
        concentration = kb * c[1]/c[3] * ca.exp(log_aw) * c[2]*mw
        return concentration if isinstance(t, ca.MX) else float(concentration)
