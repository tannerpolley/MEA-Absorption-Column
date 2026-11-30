"""Evaluate true species and fugacity at retained Case 3C absorber states."""

import csv

import numpy as np

from mea_absorption_column.Properties.Thermophysical_Properties import surface_tension
from mea_absorption_column.Properties.Transport_Properties import diffusivity, viscosity
from mea_absorption_column.Thermodynamics.reactive_bundle import engine_liquid, engine_vapor
from mea_absorption_column.Thermodynamics.solvent_inputs import SolventInputs
from mea_absorption_column.Transport.Transfer_Coefficients import liquid_mass_transfer_expression
from run_studies import RUN, STUDIES, baseline_request, read
from summarize_studies import LEAD, NODES, baseline_path


def profile_rows():
    request = baseline_request("epcsaft_henry", "3C")
    inputs = read(request["case"]["physical_input_file"])["physical_inputs"]
    deps = read(STUDIES["transport"] / "transport/unity_1.0/request.json")["dependencies"]
    solvent = SolventInputs(deps["thermodynamics_input"], deps["transport_input"])
    liquid = engine_liquid(
        solvent.paths["parameters"].parent, solvent.paths["calorics"],
        loading_policy=inputs["liquid_branch_policy"], declarations=solvent.thermo,
        reaction_path=solvent.paths["reactions"], domain=solvent.transport["domain"],
    )
    vapor = engine_vapor(
        solvent.paths["gas_parameters"], solvent.paths["calorics"],
        declarations=solvent.thermo, domain=solvent.transport["domain"],
    )
    co2, water = (solvent.roles[name] for name in ("co2", "water"))
    masses = [liquid.molar_masses[liquid.component_ids.index(species)] for species in liquid.feed_ids]

    for nodes in NODES:
        path = baseline_path(LEAD, "3C", nodes)
        attempt = read(path)
        result = attempt["result"]
        liquid_feed, vapor_feed = attempt["resolved_inputs"]["parameters"][:2]
        assert inputs["liquid_feed_mol_s"] == liquid_feed and inputs["vapor_feed_mol_s"] == vapor_feed
        height = result["grid"][-1]
        for z, state, film in zip(
            result["grid"], np.array(result["profile"]).T,
            attempt["diagnostics"]["finite_rate_film"], strict=True,
        ):
            fl_co2, fl_water, fv_co2, fv_water, tl, tv, pressure, holdup, j_co2, j_water, heat, _ = state
            l_flow = np.asarray(liquid.flow(fl_co2, fl_water, liquid_feed)).ravel()
            v_flow = np.asarray(vapor.flow(fv_co2, fv_water, vapor_feed)).ravel()
            l = np.asarray(liquid(np.r_[tl, pressure, l_flow])).ravel()
            v = np.asarray(vapor(np.r_[tv, pressure, v_flow])).ravel()
            amounts = l[:len(liquid.component_ids)]
            volume = amounts.sum() / l[liquid.output_index["molar-density"]]
            x = l_flow / l_flow.sum()
            mass = l_flow * masses
            w = mass / mass.sum()
            mu, _ = viscosity(tl, x, w[1], w[2])
            d_co2, d_mea, d_ion = diffusivity(tl, x, pressure, mu, l_flow.sum() / volume)
            superficial_velocity = volume / inputs["area_m2"]
            kl = liquid_mass_transfer_expression(d_co2, mu, mass.sum() / volume, superficial_velocity, inputs["packing"])
            row = dict(
                axial_nodes=nodes, source=str(path), z_m=z, z_over_H=z / height,
                liquid_K=tl, vapor_K=tv, pressure_Pa=pressure, holdup=holdup,
                co2_flux_mol_m2_s=j_co2, water_flux_mol_m2_s=j_water, energy_flux_W_m2=heat,
                apparent_liquid_loading=fl_co2 / l_flow[1],
                unloaded_mea_mass_fraction=w[1] / (w[1] + w[2]),
                apparent_mea_mol_m3=l_flow[1] / volume, liquid_viscosity_Pa_s=mu,
                liquid_surface_tension_N_m=float(surface_tension(tl, x, w[1], w[2])),
                superficial_liquid_velocity_m_s=superficial_velocity,
                liquid_co2_diffusivity_m2_s=d_co2, liquid_mea_diffusivity_m2_s=d_mea,
                liquid_ion_diffusivity_m2_s=d_ion, liquid_co2_transfer_m_s=float(kl),
                **film,
            )
            for species, amount in zip(liquid.component_ids, amounts, strict=True):
                row[f"liquid_true_{species}_mol_s"] = amount
                row[f"liquid_x_{species}"] = amount / np.sum(amounts)
            for phase, eos, values, flow in (
                ("liquid", liquid, l, l_flow), ("vapor", vapor, v, v_flow),
            ):
                for species, amount in zip(eos.feed_ids, flow, strict=True):
                    row[f"{phase}_apparent_{species}_mol_s"] = amount
                for species in (co2, water):
                    row[f"{phase}_fugacity_{species}_Pa"] = values[eos.output_index[f"fugacity:{species}"]]
            yield row


def main():
    rows = list(profile_rows())
    with (RUN / "case_3c_profiles.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
