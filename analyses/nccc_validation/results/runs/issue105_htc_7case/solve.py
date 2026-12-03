"""Bounded, one-factor continuations on matched twelve-state or species-film graphs."""
import argparse
import csv
import gzip
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import casadi as ca
import numpy as np

from inputs import HERE, ROOT, THREADS, archive, request_for, seed_path, wall_limit, write
from mea_absorption_column.BVP.Methods.Casadi_Collocation import solve_conservative_collocation
from mea_absorption_column.Transport.Liquid_Heat import filippov
from mea_absorption_column.column import (
    _build_conserved_assembly, _case_frame, _conserved_state_bounds, _resolved_inputs,
    _species_film_certificate, resolve_column_config,
)

TAPS = ROOT / "analyses/nccc_validation/figures/reactive_parallel/inputs/morgan2020_table_c2.csv"
CAPTURES = ROOT / "analyses/species_film/results/runs/seven_case/capture.csv"
AREA_FRACTION = {"area_half": .5, "area_0625": .625, "area_075": .75, "area_0875": .875}
SCALES = ("state_scale", "algebraic_scale", "balance_scale", "boundary_scale")


def observations(case):
    with TAPS.open() as stream:
        row = next(r for r in csv.DictReader(stream) if r["case_id"] == case)
    taps = sorted((6 * (1 - float(k.split("_")[1])), float(v)) for k, v in row.items() if k != "case_id")
    with CAPTURES.open() as stream:
        obs_capture = float(next(r for r in csv.DictReader(stream) if r["case"] == case)["measured_pct"])
    return *np.asarray(taps).T, obs_capture


def label(case, nodes, film, arm):
    return f"{case}_n{nodes}_{film}_{arm}"


def previous(case, nodes, film, arm):
    folder = HERE / "attempts" / label(case, nodes, film, arm)
    if not json.loads((folder / "result.json").read_text())["accepted"]:
        raise ValueError(f"Required endpoint {folder.name} failed its checks")
    return np.load(folder / "profile.npz")["state"]


def wrap_probe(assembly, arm, inputs):
    """Case 7C sensitivity probes. Preserve matching calorics and stream sources."""
    z = ca.MX.sym("z")
    u = ca.MX.sym("u", assembly["state_count"])
    original = assembly["node"]
    b, s, a = original(z, u)
    if arm == "absorption":
        # Change liquid enthalpy AND its CO2 partial by +10 kJ/mol. Q' gives the
        # new T_i at the native reference; both stream balances still exchange Q.
        delta = 10000.
        shifted = ca.vertcat(u[:10], u[10]-delta*u[8], u[11:])
        b, _, a = original(z, shifted)
        b[4] += delta * (u[0]-inputs["parameters"][0][assembly["liquid"].co2_input-2])
        a[4] += delta * u[8]
        diagnostics = assembly["diagnostics"]
        fields = diagnostics.liquid_heat(state=shifted)
        fields["co2_latent_w_m2"] -= delta*u[8]
        fields["partial_liquid_enthalpies"][0] += delta
        diagnostics.liquid_heat = ca.Function("shifted_heat_fields", [u], list(fields.values()), ["state"], list(fields))
    if arm == "wall":
        perimeter = np.pi * 0.641
        s[4] += 20 * perimeter * (u[4] - 298.15)
    elif arm in AREA_FRACTION:
        s[:6] *= AREA_FRACTION[arm]
    elif arm == "hg_half":
        fields = assembly["diagnostics"].liquid_heat(state=u)
        a[4] += .5 * fields["gas_sensible_w_m2"]
    assembly["node"] = ca.Function("sensitivity_node", [z,u], [b,s,a])
    assembly["node"]._owners = (original,)


def solve(case, nodes, film, arm, folder):
    stage = "species" if film == "species" else "seed"
    r = {"baseline": 0., "hl_half": 2., "hl_double": .5}.get(arm, 1.)
    request = request_for(case, nodes, stage, folder)
    settings = request["numerics"]["solver_settings"]
    settings.update(liquid_heat_resistance=r)
    if arm == "film_ti":
        settings["liquid_heat_film_temperature"] = "interface"
    config = resolve_column_config(request)
    inputs = _resolved_inputs(config, _case_frame(config)[0])
    reduced = json.loads(seed_path(case,nodes).read_text())
    assert reduced["physical_acceptance"] == reduced["numerical_acceptance"] == "accepted"
    assert config.engine.commit == reduced["engine"]["expected_commit"] == "38fba6d496b64f932c3235359f86fc4ffa7393cf"
    assert inputs["parameters"][6] > 0 and config.case.gas_flow_basis == "reported_total_wet"
    write(folder / "input.json", dict(case=case, film=film, arm=arm, request=request,
          reduced_attempt_id=reduced["attempt_id"], engine_commit=config.engine.commit,
          wheel_sha256=config.engine.sha256, resolved_input_hashes=dict(config.dependencies.input_hashes)))
    tic = monotonic()
    assembly = _build_conserved_assembly(config, inputs, conductivity_law=(
        (lambda t, w, a: filippov(w)) if arm.startswith("ambient") else None))
    if arm in AREA_FRACTION or arm in ("wall", "hg_half", "absorption"):
        wrap_probe(assembly, arm, inputs)
    grid = assembly["coordinate"]
    scale = {k: np.asarray(reduced["scaling"][k]) for k in SCALES}
    lower, upper = _conserved_state_bounds(reduced["scaling"]["policy"])
    if film == "species":
        extra = assembly["state_count"] - 11
        scale["state_scale"] = np.r_[scale["state_scale"][:11], np.ones(extra)]
        scale["algebraic_scale"] = np.r_[scale["algebraic_scale"][0], 1., scale["algebraic_scale"][2:], np.ones(extra-1)]
        lower, upper = np.r_[lower[:11], np.full(extra, -np.inf)], np.r_[upper[:11], np.full(extra, np.inf)]
        if case == "7C" and nodes == 33:
            legacy = ROOT/"analyses/species_film/results/runs/seven_case/7C/species_n33_m96/attempt.json.gz"
            with gzip.open(legacy, "rt") as stream:
                saved = json.load(stream)
            np.testing.assert_array_equal(saved["native_profile"]["grid"],grid)
            seed = np.asarray(saved["native_profile"]["state_matrix"])
            del saved
        else:
            receipt, data = archive(case, "species")
            assert receipt["measurement"]["engine"]["expected_commit"] == config.engine.commit
            np.testing.assert_array_equal(data["native_profile"]["grid"], grid)
            seed = np.asarray(data["native_profile"]["state_matrix"])
            del data
    else:
        seed = np.asarray(reduced["native_profile"]["state_matrix"])
    if arm.startswith("ambient") and film == "reduced":
        archived = HERE.parent/"issue105_continuation_htc/attempts/htc_restart/result.json"
        result = json.loads(archived.read_text())["result"]
        seed = np.array([np.interp(grid,result["grid"],row) for row in result["profile"]])
    if arm in ("film_ti", "cool", "hl_half", "hl_double", "wall", "area_half", "hg_half", "absorption"):
        seed = previous(case, nodes, film, "finite")
    if arm == "finite" and case == "7C":
        seed = previous(case, nodes, film, "ambient")
    if (case, nodes, film, arm) == ("7C", 65, "species", "ambient"):
        coarse = previous(case, 33, film, arm)
        coarse_grid = np.load(HERE/"attempts"/label(case,33,film,arm)/"profile.npz")["grid"]
        seed = np.stack([np.interp(grid, coarse_grid, row) for row in coarse])
    elif film == "species" and (arm == "ambient" or (arm == "finite" and case != "7C")):
        # Transfer the finite-resistance bulk solution into the original species coordinates.
        # The reduced endpoint changes the initial guess only. Film faces stay fixed.
        reduced_finite = previous(case, nodes, "reduced", arm)
        seed[:11] += reduced_finite[:11] - np.asarray(reduced["native_profile"]["state_matrix"])[:11]
    if arm == "area_0625":
        seed = previous(case, nodes, film, "area_half")
    elif arm in ("area_075", "area_0875", "cool_continued"):
        # Secant prediction along the area continuation from the cool endpoint.
        path = ("area_half", "area_0625", "area_075", "area_0875", "cool_continued")
        idx = path.index(arm)
        older, recent = (previous(case, nodes, film, a) for a in path[idx-2:idx])
        seed = 2 * recent - older
    if arm == "cool" and film == "species":
        # This cold solution has mutually consistent flows, temperatures and 96-cell
        # film states. Restoring the full area changes only column balance sources.
        seed = previous(case, nodes, film, "area_half")
    elif arm == "cool":
        # Bring the two phase profiles close to Morgan's tap envelope. Preserve both inlet temperatures.
        pos, obs, _ = observations(case)
        target = np.interp(grid, np.r_[pos, grid[-1]], np.r_[obs+273.15, seed[4,-1]])
        seed[4] = target
        seed[5,1:] = target[1:] + (seed[5,1:] - previous(case, nodes, film, "finite")[4,1:])
    print(f"{folder.name}: graph and seed ready after {monotonic()-tic:.1f} s", flush=True)
    np.savez_compressed(folder / "initial.npz", grid=grid, state=seed)
    # Bound each process and preserve its last exact state if the callback requests a stop.
    sys.path.insert(0, str(HERE.parent / "issue105_energy"))
    from probe import Iteration
    observer = Iteration(folder / "iterate.json", scale["state_scale"], nodes, tic, wall_limit(nodes)-75)
    result = solve_conservative_collocation(assembly["node"], assembly["boundary"], grid,
              seed, lower, upper, **scale, tolerance=settings["tolerance"],
              max_iterations=settings["max_iterations"], iteration_callback=observer)
    profile = result.get("profile")
    info = {k: result.get(k) for k in ("status", "iterations", "failure", "accepted",
                                "scaled_residual_inf", "scaled_bound_violation_inf")}
    info.update(case=case, nodes=nodes, film=film, arm=arm, wall_s=monotonic()-tic)
    info["solver_accepted"] = info.pop("accepted")
    info["accepted"] = False
    write(folder / "result.json", info)
    if profile is None:
        return
    state = np.asarray(profile)
    np.savez_compressed(folder / "profile.npz", grid=grid, state=state, defects=result["defects"],
                        algebraic=result["algebraic_residual"], boundary=result["boundary_residual"])
    samples = [assembly["node"](z,s) for z,s in zip(grid,state.T,strict=True)]
    conserved, sources, alg = [np.column_stack([np.asarray(row[i]).ravel() for row in samples]) for i in range(3)]
    diff = conserved[:,-1] - conserved[:,0]
    heat_loss = np.trapezoid(sources[4]-sources[5], grid)
    zobs, obs, capture = observations(case)
    liquid, gas = (np.interp(zobs, grid, t)-273.15 for t in state[4:6])
    idx = np.flatnonzero((state[9,:-1] < 0) & (state[9,1:] >= 0))
    crossings = [grid[i] - state[9,i]*(grid[i+1]-grid[i])/(state[9,i+1]-state[9,i]) for i in idx]
    info.update(observed_capture_pct=capture, capture_pct=100*(1-state[2,-1]/state[2,0]),
                peak_liquid_c=state[4].max()-273.15, peak_liquid_m=grid[state[4].argmax()],
                peak_gas_c=state[5].max()-273.15, peak_gas_m=grid[state[5].argmax()],
                water_zero_m=crossings, tap_positions_m=zobs, liquid_tap_c=liquid, gas_tap_c=gas,
                observed_tap_c=obs, liquid_rmse_k=np.sqrt(np.mean((liquid-obs)**2)),
                gas_rmse_k=np.sqrt(np.mean((gas-obs)**2)), capture_error_pp=100*(1-state[2,-1]/state[2,0])-capture,
                co2_gap_mol_s=diff[2]-diff[0], water_gap_mol_s=diff[3]-diff[1],
                wall_heat_kw=heat_loss/1000, energy_gap_w=diff[5]-diff[4]+heat_loss,
                interface_defect_w_m2=np.max(abs(alg[4])), ti_minus_tl_min_k=0., ti_minus_tl_max_k=0.)
    if r:
        field = assembly["diagnostics"].liquid_heat
        values = [field(state=u) for u in state.T]
        terms = {k:np.array([np.asarray(v[k]).ravel() for v in values]).squeeze() for k in values[0]}
        jump = terms["interface_temperature_k"]-state[4]
        hg_factor = .5 if arm == "hg_half" else 1.
        gas_sensible = hg_factor * terms["gas_sensible_w_m2"]
        closure = terms["liquid_h_w_m2_k"] * jump / r - gas_sensible - terms["co2_latent_w_m2"] - terms["water_latent_w_m2"]
        area = terms["area_per_length_m"]*AREA_FRACTION.get(arm,1.)
        info.update(ti_minus_tl_min_k=jump.min(), ti_minus_tl_max_k=jump.max(),
                    k_min=terms["conductivity_w_m_k"].min(), k_max=terms["conductivity_w_m_k"].max(),
                    hl_min=terms["liquid_h_w_m2_k"].min()/r, hl_max=terms["liquid_h_w_m2_k"].max()/r,
                    interface_defect_w_m2=np.max(abs(closure)),
                    co2_heat_kw=np.trapezoid(area*terms["co2_latent_w_m2"],grid)/1000,
                    condensation_kw=np.trapezoid(area*np.maximum(0,terms["water_latent_w_m2"]),grid)/1000,
                    evaporation_kw=np.trapezoid(area*np.minimum(0,terms["water_latent_w_m2"]),grid)/1000)
        np.savez_compressed(folder/"heat.npz", grid=grid,
                            effective_gas_sensible_w_m2=gas_sensible,
                            effective_area_per_length_m=area, **terms)
    if film == "species":
        cert = _species_film_certificate(assembly["diagnostics"], grid, state)
        info.update(film_element_scaled=max(cert["scaled_element_flux_defect_inf"]),
                    film_elements_mol_m2_s=np.max([n["element_flux_defects_mol_m2_s"] for n in cert["nodes"]],axis=0),
                    film_charge_scaled=max(cert["scaled_charge"]), film_accepted=cert["accepted"])
    # Check the nodewise column invariants at the case-owned residual scale.
    cumulative_wall = np.r_[0., np.cumsum(np.diff(grid) * ((sources[4]-sources[5])[1:]
                                                            +(sources[4]-sources[5])[:-1])/2)]
    drift = conserved[[2,3,5]] - conserved[[0,1,4]]
    drift -= drift[:,[0]]
    drift[2] += cumulative_wall
    scaled_drift = np.max(np.abs(drift) / np.r_[scale["boundary_scale"][:2],
                                                scale["balance_scale"][4]*grid[-1]][:,None])
    info["max_scaled_column_drift"] = scaled_drift
    info["accepted"] = bool(info["solver_accepted"] and info.get("film_accepted",True)
                            and info["interface_defect_w_m2"] <= 1e-5
                            and scaled_drift <= settings["tolerance"])
    write(folder / "result.json", info)
    print(f"{info['status']} capture {info['capture_pct']:.3f}%, residual {info['scaled_residual_inf']:.3g}, "
          f"interface defect {info['interface_defect_w_m2']:.3g} W/m2",flush=True)


def run(job):
    case, nodes, film, arm = job
    folder = HERE / "attempts" / label(*job)
    if (folder/"result.json").exists() and json.loads((folder/"result.json").read_text())["accepted"]:
        print(f"{folder.name} accepted endpoint reused", flush=True)
        return True
    folder.mkdir(parents=True, exist_ok=False)
    cmd = [sys.executable, __file__, "--child", case, str(nodes), film, arm]
    with (folder / "solver.log").open("w") as stream:
        try:
            status = subprocess.run(cmd, env={**os.environ, **THREADS}, stdout=stream,
                                    stderr=subprocess.STDOUT, timeout=wall_limit(nodes), check=False).returncode
        except subprocess.TimeoutExpired:
            status = 124
        stream.write(f"exit_code={status}\n")
    # The final callback record is also retained on timeout or pre-certification failure.
    last = folder / "iterate.json"
    if last.exists():
        values = json.loads(last.read_text())
        np.savez_compressed(folder/"last_iterate.npz", **values)
        last.unlink()
    passed = status == 0 and (folder/"result.json").exists() and json.loads((folder/"result.json").read_text())["accepted"]
    print(folder.name, status, "passed" if passed else "incomplete", flush=True)
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", nargs=4)
    parser.add_argument("jobs", nargs="*", help="case,nodes,film,arm")
    parser.add_argument("--workers", type=int, choices=(1,2), default=2)
    args = parser.parse_args()
    if args.child:
        case, nodes, film, arm = args.child
        solve(case, int(nodes), film, arm, HERE/"attempts"/label(case,nodes,film,arm))
    else:
        jobs = [(case, int(n), film, arm) for case,n,film,arm in (j.split(",") for j in args.jobs)]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            sys.exit(0 if all(list(pool.map(run, jobs))) else 1)
