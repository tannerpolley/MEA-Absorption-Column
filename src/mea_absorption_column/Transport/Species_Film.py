"""Conservative water-fixed reactive liquid film in the #113 formulation."""
import casadi as ca
import numpy as np
from scipy.optimize import brentq

# Rows project native R1–R5 affinities to F1, F2 and CO₂ + OH⁻.
FINITE = np.array([[0, 1, 0, -1, -1], [0, 1, 0, -1, 0], [-1, 1, 0, 0, 0]])
INSTANTANEOUS = [0, 2, 4]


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


def species_film(phase, faces, *, equilibrium=False, finite_rate_sources=False):
    """Map film equations without a CO₂ surface boundary condition.

    The gas boundary equation is supplied by the caller. Bulk affinities are
    Engine source-standard defects, invariant under the conversion to common
    molality. Forward rates are volumetric rates evaluated at the bulk,
    with their activity coefficients frozen there for the basis mapping.
    """
    cells = len(faces) - 1
    widths = np.diff(faces)
    positions = np.r_[0., (faces[:-1] + faces[1:]) / 2, 1.]
    solutes, water, meah = phase.solutes, phase.water, phase.meah
    charge = ca.DM(phase.charge[solutes])
    balanced = [j for j, species in enumerate(solutes) if species != meah]
    nu = ca.DM(phase.stoichiometry)
    nu_finite = ca.DM(FINITE) @ nu
    reactants = ca.fmax(-nu_finite, 0)

    y = ca.MX.sym("log_ratios", len(solutes), cells + 1)
    source_count = 5 if equilibrium or finite_rate_sources else len(INSTANTANEOUS)
    sources = ca.MX.sym("instantaneous_sources", source_count, cells)
    bulk = ca.MX.sym("bulk_log_ratios", len(solutes))
    tp = ca.MX.sym("temperature_pressure", 2)
    diffusivities = ca.MX.sym("diffusivities", len(solutes))
    thickness = ca.MX.sym("thickness")
    reference_c = ca.MX.sym("bulk_concentrations", len(solutes))
    bulk_affinity = ca.MX.sym("bulk_affinities", nu.size1())
    forward = ca.MX.sym("forward_bulk_rate", len(FINITE))
    v = ca.MX.sym("point_log_ratios", len(solutes))
    ratios = ca.exp(v)
    positive = ca.DM(np.maximum(phase.charge[solutes], 0))
    negative = ca.DM(np.minimum(phase.charge[solutes], 0))
    net_charge = (charge.T @ ratios) / ca.sum1(ratios)
    # The Engine pressure chart requires neutrality even at trial iterates.
    # Rescale the cations together, retaining their ratio and all positivity.
    cation_scale = -(negative.T @ ratios) / (positive.T @ ratios)
    neutral = ratios * (1 + positive * (cation_scale - 1))
    x = ca.vertcat(neutral[:water], 1., neutral[water:])
    x /= ca.sum1(x)
    point = ca.Function("film_point", [v, tp], [phase.properties(ca.vertcat(tp, x)), x, net_charge])
    properties, compositions, charges = point.map(cells + 2)(
        ca.horzcat(y, bulk), ca.repmat(tp, 1, cells + 2),
    )
    log_a = properties[:-1, :]
    concentrations = compositions * ca.repmat(properties[-1, :], nu.size2(), 1)
    offsets = log_a - ca.repmat(log_a[:, -1], 1, cells + 2)
    cell_offsets = offsets[:, 1:-1]
    affinity = nu @ cell_offsets + ca.repmat(bulk_affinity, 1, cells)
    finite_affinity = ca.DM(FINITE) @ affinity
    forward_rate = ca.repmat(forward, 1, cells) * ca.exp(reactants @ cell_offsets)
    finite_sources = -forward_rate * ca.expm1(finite_affinity)
    flux_scale = diffusivities * reference_c / thickness
    rate_scale = ca.mmax(flux_scale) / thickness
    carbamate_source = finite_sources[0, :] + finite_sources[1, :]
    hydroxide_source = finite_sources[2, :]
    additional_affinities = []
    if equilibrium or finite_rate_sources:
        carbamate_source = sources[3, :] * rate_scale
        hydroxide_source = sources[4, :] * rate_scale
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
                  + nu[INSTANTANEOUS, :].T @ (sources[:3, :] * rate_scale))
    flux = face_flux(concentrations[solutes, :], offsets[solutes, :], diffusivities,
                     charge, thickness * np.diff(positions))
    defects = flux[:, 1:] - flux[:, :-1] - production[solutes, :] * ca.repmat(
        thickness * ca.DM(widths).T, len(solutes), 1,
    )
    scaled_defects = defects / ca.repmat(flux_scale, 1, cells)
    # Charge replaces the MEAH⁺ balance and surface blocking equation.
    scaled_charge = charges[:-1] * ca.sum1(reference_c) / (ca.fabs(charge).T @ reference_c)
    residual = ca.vertcat(
        flux[balanced[1:], 0] / flux_scale[balanced[1:]], scaled_charge[0],
        ca.vec(ca.vertcat(scaled_defects[balanced, :], scaled_charge[1:cells + 1], affinity[INSTANTANEOUS, :],
                           *additional_affinities)),
    )
    surface_fugacity_pa = ca.exp(log_a[0, 0]) * phase.liquid._gas_constant * tp[0]
    water_flux = ca.horzcat(0, ca.cumsum(production[water, :] * (thickness * ca.DM(widths).T), 1))
    return ca.Function(
        "species_film",
        [y, sources, bulk, tp, diffusivities, thickness, reference_c, bulk_affinity, forward],
        [residual, flux, surface_fugacity_pa, defects, scaled_defects, scaled_charge,
         (charge.T @ flux), water_flux, finite_affinity, finite_sources],
        ["log_ratios", "instantaneous_sources", "bulk_log_ratios", "temperature_pressure",
         "diffusivities", "thickness", "bulk_concentrations", "bulk_affinities", "forward_bulk_rate"],
        ["residual", "solute_flux", "surface_co2_fugacity", "balance_defects", "scaled_balance_defects",
         "scaled_charge", "current_over_faraday", "water_flux", "finite_affinity", "finite_rates"],
    )
