"""Conservative reactive liquid film in the stationary interface frame."""
import csv
import json

import casadi as ca
import numpy as np
from scipy.optimize import brentq

from ..Properties.Transport_Properties import viscosity

# Rows project native R1–R5 affinities to F1, F2 and CO₂ + OH⁻.
FINITE = np.array([[0, 1, 0, -1, -1], [0, 1, 0, -1, 0], [-1, 1, 0, 0, 0]])
INSTANTANEOUS = [0, 2, 4]


# Element inventories in the fit-A species order (C, H, N, O).
ELEMENTS = np.array([
    [1, 2, 0, 2, 3, 1, 1, 0, 0],
    [0, 7, 2, 8, 6, 1, 0, 3, 1],
    [0, 1, 0, 1, 1, 0, 0, 0, 0],
    [2, 1, 1, 1, 3, 3, 3, 1, 1],
])

ION_ORDER = ("MEAH+", "MEACOO-", "HCO3-", "CO3-2", "H3O+", "OH-")
TRANSPORT_INPUTS = ("diffusivity_correlations.json", "transport/ionic_diffusivities.json", "rate_coefficients.csv")


class FilmTransport:
    def __init__(self, directory, phase):
        self.phase = phase
        self.luo = json.loads((directory / TRANSPORT_INPUTS[0]).read_text())["correlations"]
        ions = json.loads((directory / TRANSPORT_INPUTS[1]).read_text())["ions"]
        self.ions = {row["ion"]: row for row in ions}
        with (directory / TRANSPORT_INPUTS[2]).open() as csv_file:
            self.rates = [row for row in csv.DictReader(csv_file)
                          if (row["citekey"] == "Putta2016" and row["basis"] == "true concentration")
                          or (row["reaction"] == "OH" and row["E_over_R_K"] == "5090.9")]

    def coefficients(self, temperature, feed, concentrations, kl, ionic_factor=1., *,
                     ionic_variant="md", sensitivity_power=0, gondal_enabled=True):
        symbolic = isinstance(temperature, ca.MX)
        exp, sqrt = (ca.exp, ca.sqrt) if symbolic else (np.exp, np.sqrt)
        stack = ca.vertcat if symbolic else lambda *v: np.array(v)
        mass = [feed[j] * self.phase.liquid.molar_masses[j] for j in (1, 2)]
        eta, eta_water = viscosity(temperature, feed, *mass)
        loading = feed[0] / feed[1]
        analytical_mea = feed[1] / feed[2] * (ca.DM(self.phase.liquid.components["water"]).T @ concentrations
                        if symbolic else np.array(self.phase.liquid.components["water"]) @ concentrations) / 1000
        co2_water, co2_mea, mea_mea, mea_water = self.luo
        co2 = co2_water["A_m2_per_s"] * exp(-co2_water["B_K"] / temperature)
        co2 *= (eta_water / eta)**co2_mea["n"]
        mea = exp(mea_water["A"] - mea_water["B_K"] / temperature
                  - mea_water["C_m3_per_kmol"] * analytical_mea)
        mea *= (eta_water / eta)**mea_mea["n"]
        mobilities = []
        for ion in ION_ORDER[:len(self.phase.solutes) - 2]:
            row = self.ions[ion]
            reference_t = row["reference_T_K"]
            if ionic_variant == "corrected_dilute" and "corrected_dilute_fit" in row:
                source = row["corrected_dilute_fit"]
                reference_t, ref_d = source["assumed_T_K"], source["D_m2_s"]
                _, eta_ref = viscosity(reference_t, [loading, 1.], .30, .70)
            elif "MD_anchors" in row:
                anchors = row["MD_anchors"]
                grid, values = ([a[key] for a in anchors] for key in ("loading", "D_m2_s"))
                if symbolic:
                    interpolant = ca.interpolant("md_diffusivity", "linear", [grid], values)
                    ref_d = interpolant(ca.fmin(grid[-1], ca.fmax(grid[0], loading)))
                else:
                    ref_d = np.interp(loading, grid, values)
                eta_ref, _ = viscosity(reference_t, [loading, 1.], .30, .70)
            else:
                ref_d = row["reference_D_m2_s"]
                _, eta_ref = viscosity(reference_t, [loading, 1.], .30, .70)
            factor = ionic_factor * row["sensitivity_factor"]**sensitivity_power
            mobilities.append(factor * ref_d * (temperature / reference_t) * eta_ref / eta)
        diffusion = stack(co2, mea, *mobilities)
        c_co2, c_mea, c_water = (concentrations[i] for i in (0, 1, 2))
        c_oh = (self.phase.liquid.trace_hydroxide(temperature, concentrations)
                if hasattr(self.phase.liquid, "trace_hydroxide") else concentrations[8])
        if not gondal_enabled:
            c_oh = 0.
        kinetic = [float(row["A"]) * exp(-float(row["E_over_R_K"]) / temperature) for row in self.rates]
        forward = c_co2 * stack(kinetic[0] * c_mea**2 * 1e-6,
                                kinetic[1] * c_mea * c_water * 1e-6,
                                kinetic[2] * c_oh * 1e-3)
        thickness = co2 / kl
        hatta = thickness * sqrt(sum(forward[i] for i in range(3)) / (c_co2 * co2))
        return diffusion, thickness, forward, hatta


def film_faces(cells, hatta):
    """Normalized faces with four of 24 cells in the forward reaction layer."""
    if hatta <= 6:
        return np.linspace(0., 1., cells + 1)
    log_q = brentq(lambda s: np.expm1(4 * s) / np.expm1(24 * s) - 1. / hatta, 1e-10, 1.)
    return np.expm1(np.linspace(0., 24 * log_q, cells + 1)) / np.expm1(24 * log_q)


def log_mean(left, right):
    """Positive logarithmic mean, with its differentiable equal-state limit."""
    midpoint = (left + right) / 2
    difference = (right - left) / (right + left)
    near = ca.fabs(difference) < 1e-4
    # The next term is O(difference**6), below roundoff at the switch.
    return midpoint * ca.if_else(
        near, 1 - difference**2 / 3 - 4 * difference**4 / 45,
        difference / ca.atanh(ca.if_else(near, 0.5, difference)),
    )


def face_flux(concentrations, log_activities, diffusivities, charge, distances):
    """Diagonal electrochemical diffusion with zero current at each face."""
    mobility = ca.repmat(diffusivities, 1, distances.numel()) * log_mean(
        concentrations[:, :-1], concentrations[:, 1:],
    )
    chemical_gradient = (log_activities[:, 1:] - log_activities[:, :-1]) / ca.repmat(
        ca.reshape(distances, 1, -1), mobility.size1(), 1,
    )
    if charge.is_zero():
        return -mobility * chemical_gradient
    charged_mobility = ca.repmat(charge, 1, distances.numel()) * mobility
    field = -ca.sum1(charged_mobility * chemical_gradient) / (charge.T @ charged_mobility)
    return -mobility * chemical_gradient - charged_mobility * ca.repmat(field, mobility.size1(), 1)


def species_film(phase, faces, *, equilibrium=False, finite_rate_sources=False, separate_surface_temperature=False):
    """Map film equations without a CO₂ surface boundary condition.

    The gas boundary equation is supplied by the caller. Bulk affinities are
    Engine source-standard defects, invariant under the conversion to common
    molality. Forward rates are volumetric rates evaluated at the bulk,
    with their activity coefficients frozen there for the basis mapping.
    """
    inputs, input_names = [], []
    if isinstance(faces, int):
        cells = faces
        faces = ca.MX.sym("faces", 1, cells + 1)
        inputs.append(faces)
        input_names.append("faces")
        positions = ca.horzcat(0., (faces[:-1] + faces[1:]) / 2, 1.)
    else:
        cells = len(faces) - 1
        faces = ca.DM(faces).T
        positions = ca.horzcat(0., (faces[:-1] + faces[1:]) / 2, 1.)
    widths = faces[1:] - faces[:-1]
    solutes, water, meah = phase.solutes, phase.water, phase.meah
    charge = ca.DM(phase.charge[solutes])
    balanced = [j for j, species in enumerate(solutes) if species != meah]
    nu = ca.DM(phase.stoichiometry)
    instantaneous = getattr(phase, "instantaneous", INSTANTANEOUS)
    projection = ca.DM(getattr(phase, "finite_projection", FINITE))
    nu_finite = projection @ nu
    reactants = ca.fmax(-nu_finite, 0)

    if hasattr(phase, "reactants"):
        reactants = ca.DM(phase.reactants)

    y = ca.MX.sym("log_ratios", len(solutes), cells + 1)
    mdea = hasattr(phase, "forward_partners")
    independent = 1 if mdea else 2
    source_count = len(instantaneous) + (independent if equilibrium or finite_rate_sources else 0)
    sources = ca.MX.sym("instantaneous_sources", source_count, cells)
    bulk = ca.MX.sym("bulk_log_ratios", len(solutes))
    tp = ca.MX.sym("temperature_pressure", 2)
    diffusivities = ca.MX.sym("diffusivities", len(solutes))
    thickness = ca.MX.sym("thickness")
    surface_water_flux = ca.MX.sym("surface_water_flux")
    reference_c = ca.MX.sym("bulk_concentrations", len(solutes))
    bulk_affinity = ca.MX.sym("bulk_affinities", nu.size1())
    forward = ca.MX.sym("forward_bulk_rate", projection.size1())
    v = ca.MX.sym("point_log_ratios", len(solutes))
    ratios = ca.exp(v)
    positive = ca.DM(np.maximum(phase.charge[solutes], 0))
    negative = ca.DM(np.minimum(phase.charge[solutes], 0))
    net_charge = (charge.T @ ratios) / ca.sum1(ratios)
    # The Engine pressure chart requires neutrality even at trial iterates.
    # Rescale the cations together, retaining their ratio and all positivity.
    cation_scale = -(negative.T @ ratios) / (positive.T @ ratios)
    neutral = ratios * (ca.if_else(positive, cation_scale, 1.) if mdea else
                        (1 + positive * (cation_scale - 1)))
    x = ca.vertcat(neutral[:water], 1., neutral[water:])
    x /= ca.sum1(x)
    point = ca.Function("film_point_composition", [v], [x, net_charge])
    compositions, charges = point.map(cells + 2)(ca.horzcat(y, bulk))
    callback = phase.property_callback(cells + 2)
    properties = callback(ca.vertcat(ca.repmat(tp, 1, cells + 2), compositions))
    log_a = properties[:-1, :]
    concentrations = compositions * ca.repmat(properties[-1, :], nu.size2(), 1)
    offsets = log_a - ca.repmat(log_a[:, -1], 1, cells + 2)
    cell_offsets = offsets[:, 1:-1]
    affinity = nu @ cell_offsets + ca.repmat(bulk_affinity, 1, cells)
    finite_affinity = projection @ affinity
    if mdea:
        # Pacheco & Rochelle Eqs. 7 and 10: true concentrations in each
        # cell. Reaction stoichiometry enters the reversible affinity only.
        relative_c = concentrations[:, 1:-1] / ca.repmat(concentrations[:, -1], 1, cells)
        mass_action = ca.repmat(relative_c[phase.co2, :], 2, 1) * relative_c[phase.forward_partners, :]
    else:
        mass_action = ca.exp(reactants @ cell_offsets)
    forward_rate = ca.repmat(forward, 1, cells) * mass_action
    finite_sources = -forward_rate * ca.expm1(finite_affinity)
    flux_scale = diffusivities * reference_c / thickness
    rate_scale = ca.mmax(flux_scale) / thickness
    additional_affinities = []
    if mdea:
        if equilibrium or finite_rate_sources:
            # On the instantaneous manifold both channels have one affinity.
            # Their stoichiometric difference is in the proton-transfer span.
            net_source = sources[len(instantaneous), :] * rate_scale
            affinity_row = finite_affinity[0, :]
            if finite_rate_sources and not equilibrium:
                total_forward = ca.sum1(forward_rate)
                affinity_row += ca.log1p(forward_rate[1, :] / total_forward *
                                          ca.expm1(finite_affinity[1, :] - affinity_row))
                affinity_row -= ca.log1p(-net_source / total_forward)
            additional_affinities = [affinity_row]
            production = nu_finite[0, :].T @ net_source
        else:
            production = nu_finite.T @ finite_sources
        production += nu[instantaneous, :].T @ (sources[:len(instantaneous), :] * rate_scale)
    else:
        carbamate_source = finite_sources[0, :] + finite_sources[1, :]
        hydroxide_source = finite_sources[2, :]
        if equilibrium or finite_rate_sources:
            carbamate_source = sources[len(instantaneous), :] * rate_scale
            hydroxide_source = sources[len(instantaneous) + 1, :] * rate_scale
            if equilibrium:
                # Two independent directions complete the instantaneous basis.
                additional_affinities = [finite_affinity[[0, 2], :]]
            else:
                # Invert the same two net rate laws near the fast-reaction limit.
                # This avoids multiplying cancellation in ln(Q/K) by the rate
                # factor inside the species balances.
                total_forward = forward_rate[0, :] + forward_rate[1, :]
                carbamate_affinity = finite_affinity[0, :] + ca.log1p(
                    forward_rate[1, :] / total_forward
                    * ca.expm1(finite_affinity[1, :] - finite_affinity[0, :]),
                )
                additional_affinities = [ca.vertcat(
                    carbamate_affinity - ca.log1p(-carbamate_source / total_forward),
                    finite_affinity[2, :] - ca.log1p(-hydroxide_source / forward_rate[2, :]),
                )]
        # Use net instantaneous source coordinates to avoid subtracting the
        # large F2 and R5 terms in the dilute hydronium balance. The physical
        # R5 rate is sources[2] * rate_scale - finite_sources[1].
        production = (nu_finite[0, :].T @ carbamate_source
                      + nu_finite[2, :].T @ hydroxide_source
                      + nu[instantaneous, :].T @ (sources[:len(instantaneous), :] * rate_scale))
    neutral_factors = phase.thermodynamic_factors(ca.vertcat(tp, compositions[:, -1]))
    co2 = getattr(phase, "co2", 0)
    neutrals = getattr(phase, "neutrals", [0, 1])
    factors = dict(zip(neutrals, ca.vertsplit(neutral_factors), strict=True))
    mobility_diffusivities = ca.vertcat(*(diffusivities[j] / factors.get(s, 1.)
                                         for j, s in enumerate(solutes)))
    flux = face_flux(concentrations[solutes, :], offsets[solutes, :], mobility_diffusivities,
                     charge, thickness * (positions[1:] - positions[:-1]))
    integrated_water_source = ca.horzcat(0, ca.cumsum(production[water, :] * thickness * widths, 1))
    # All solutes carrying H are blocked at the surface. Eliminate water flux
    # using constant total H flux and check against the integrated water source.
    face_c = ca.horzcat(concentrations[:, 0], (concentrations[:, 1:-1] + concentrations[:, 2:]) / 2)
    ratio = face_c[solutes, :] / ca.repmat(face_c[water, :], len(solutes), 1)
    elements = getattr(phase, "elements", ELEMENTS)
    hydrogen = ca.DM(elements[1, solutes]).T
    interior_water = (2 * surface_water_flux - hydrogen @ flux[:, 1:]) / (2 + hydrogen @ ratio[:, 1:])
    water_at_faces = ca.horzcat(surface_water_flux, interior_water)
    flux += ratio * ca.repmat(water_at_faces, len(solutes), 1)
    defects = flux[:, 1:] - flux[:, :-1] - production[solutes, :] * ca.repmat(
        thickness * widths, len(solutes), 1,
    )
    scaled_defects = defects / ca.repmat(flux_scale, 1, cells)
    # Charge replaces the MEAH⁺ balance and surface blocking equation.
    scaled_charge = charges[:-1] * ca.sum1(reference_c) / (ca.fabs(charge).T @ reference_c)
    blocked = [j for j in balanced if solutes[j] != co2]
    residual = ca.vertcat(
        flux[blocked, 0] / flux_scale[blocked], scaled_charge[0],
        ca.vec(ca.vertcat(scaled_defects[balanced, :], scaled_charge[1:cells + 1], affinity[instantaneous, :],
                           *additional_affinities)),
    )
    surface_t, surface_activity = tp[0], log_a[co2, 0]
    surface_owners = ()
    if separate_surface_temperature:
        surface_t = ca.MX.sym("surface_temperature")
        inputs.append(surface_t)
        input_names.append("surface_temperature")
        if not hasattr(phase, "surface_fugacity"):
            surface = phase.property_callback(1)
            surface_activity = surface(ca.vertcat(surface_t, tp[1], compositions[:, 0]))[co2]
            surface_owners = (surface,)
    if hasattr(phase, "surface_fugacity"):
        surface_fugacity_pa = phase.surface_fugacity(ca.vertcat(surface_t, tp[1], compositions[:, 0]))
    else:
        surface_fugacity_pa = ca.exp(surface_activity) * phase.liquid._gas_constant * surface_t
    film = ca.Function(
        "species_film",
        [y, sources, bulk, tp, diffusivities, thickness, reference_c, bulk_affinity, forward, surface_water_flux, *inputs],
        [residual, flux, surface_fugacity_pa, defects, scaled_defects, scaled_charge,
         (charge.T @ flux), integrated_water_source, finite_affinity, finite_sources, water_at_faces, neutral_factors],
        ["log_ratios", "instantaneous_sources", "bulk_log_ratios", "temperature_pressure",
         "diffusivities", "thickness", "bulk_concentrations", "bulk_affinities", "forward_bulk_rate",
         "surface_water_flux", *input_names],
        ["residual", "solute_flux", "surface_co2_fugacity", "balance_defects", "scaled_balance_defects",
         "scaled_charge", "current_over_faraday", "integrated_water_source", "finite_affinity", "finite_rates",
         "water_flux", "neutral_thermodynamic_factors"],
    )
    film._thermodynamic_callbacks = (phase, callback) + surface_owners
    return film


def film_conservation(phase, values, flux_scale, surface_water_flux=0.):
    """Check omitted balance, charge, current and water-inclusive elemental flux."""
    flux_scale = np.asarray(flux_scale).ravel()
    flux = np.array(values[1])
    elements = getattr(phase, "elements", ELEMENTS[:, :len(phase.feed_ids)])
    co2 = getattr(phase, "co2", 0)
    elemental = elements @ np.insert(flux, phase.water, surface_water_flux + np.asarray(values[7]).ravel(), axis=0)
    element_defect = elemental - elemental[:, :1]
    element_scale = elements[:, phase.solutes] @ flux_scale
    gas_transfer_scale = abs(flux[phase.solutes.index(co2), 0]) * np.maximum(1, elements[:, co2])
    omitted = phase.solutes.index(phase.meah)
    scaled_transfer = (np.max(np.abs(element_defect), axis=1) / gas_transfer_scale
                       if np.all(gas_transfer_scale > 0) else None)
    return {
        "omitted_balance_scaled": float(np.max(np.abs(np.asarray(values[4])[omitted]))),
        "omitted_balance_mol_m2_s": float(np.max(np.abs(np.asarray(values[3])[omitted]))),
        "charge_scaled": float(np.max(np.abs(np.asarray(values[5])))),
        "current_scaled": float(np.max(np.abs(np.asarray(values[6]))) /
                                (np.abs(phase.charge[phase.solutes]) @ flux_scale)),
        "current_over_faraday_mol_m2_s": float(np.max(np.abs(np.asarray(values[6])))),
        "element_flux_defect_mol_m2_s": np.max(np.abs(element_defect), axis=1).tolist(),
        "element_flux_defect_scaled": (np.max(np.abs(element_defect), axis=1) / element_scale).tolist(),
        "element_flux_defect_over_surface_transfer": None if scaled_transfer is None else scaled_transfer.tolist(),
    }
