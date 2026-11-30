"""Fit-A twelve-state capture by film and mesh against Morgan et al. (2020) and the article's earlier-set summary. Run from the repository root.
Capture = 1 - outlet/inlet vapor CO2 of the profile endpoints, as in finite_rate_film_cp7_2026-11-24/summary.json."""
import json, math
from pathlib import Path
import numpy as np
T = Path("analyses/nccc_validation/results/runs/issue94_twelve_state")
RETAINED = Path("analyses/nccc_validation/results/runs/chapter3_mea_20261128/twelve_state")
ARTICLE = json.loads(Path("analyses/reactive_film_evidence/results/runs/finite_rate_film_cp7_2026-11-24/summary.json").read_text())
FILMS = {"finite_rate": "finite_rate_n2o", "finite_rate_epcsaft_henry": "finite_rate_n2o", "manifold": "manifold", "enhancement": "enhancement"}
NODES = (17, 33, 65, 129)
def attempt(film, case, nodes):
    if (film, case, nodes) == ("enhancement", "1C", 17):
        # The feed-seeded run missed the stopping test. The same equations and
        # mesh converged from the previous 17-node solution, see solve_case_1c.py.
        names = ["enhancement_1C_n17_previous_solution"]
    elif film == "finite_rate_epcsaft_henry":  # henry_basis epcsaft_free_co2; ladder_epcsaft_henry*.py chose the 17-node bracket per case
        names = [f"epcsaft_henry/{case}_n{nodes}" + s for s in ("", "_fresh", "_fresh_b0.5", "_fresh_b0.9")]
    elif film == "finite_rate" and case in ("6C", "7C"):  # fresh [0, 1] bracket start failed; see bracket_probe/probe.py
        names = [f"bracket_probe/finite_rate_{case}_n{nodes}_b0.5"]
    else:
        names = [f"{film}_{case}_n{nodes}", f"{film}_{case}_n{nodes}_fresh"]
    for name in names:
        path = (T if film == "enhancement" else RETAINED) / name / "attempt.json"
        if path.exists():
            record = summarize_attempt(path, film, nodes)
            if record is not None:
                return record
    return None


def summarize_attempt(path, film, nodes, *, require_physical=False):
    a = json.loads(path.read_text())
    if a.get("numerical_acceptance") != "accepted":
        return None
    if film == "enhancement":
        r = a["result"]
        tolerance = a["config"]["numerics"]["solver_settings"]["tolerance"]
        assert r["scaled_residual_inf"] <= tolerance, path
        assert r["scaled_bound_violation_inf"] <= tolerance, path
        certificate = a["physical_certification"]
        for key, error in certificate["scaled_residual_inf"].items():
            assert error <= certificate["criteria"][key], (path, key, error)
    elif require_physical and a.get("physical_acceptance") != "accepted":
        return None
    if (a.get("result") or {}).get("status") == "Solve_Succeeded":
        p = np.asarray(a["result"]["profile"])
        if film == "enhancement":
            assert p.shape == (12, nodes) and np.isfinite(p).all(), path
            assert 0 < p[2, -1] < p[2, 0], path
        return dict(path=str(path), nodes=nodes, iterations=a["result"]["iterations"], seconds=a["execution"]["runtime_s"],
                    scaled_residual_inf=a["result"]["scaled_residual_inf"], inlet_vapor_co2_mol_s=p[2, 0], outlet_vapor_co2_mol_s=p[2, -1],
                    capture_pct=100 * (1 - p[2, -1] / p[2, 0]))
    return None


def summarize(nodes, select_attempt, *, require_enhancement=True):
    out = {"axial_nodes": nodes, "measurement_source": ARTICLE["measurement_source"], "earlier_set_summary": "analyses/reactive_film_evidence/results/runs/finite_rate_film_cp7_2026-11-24/summary.json", "films": {}}
    for film, key in FILMS.items():
        rows = []
        for ref in ARTICLE["films"][key]:
            runs = [select_attempt(film, ref["case"], n) for n in nodes]
            if require_enhancement and film == "enhancement":
                assert all(runs), (film, ref["case"])
            cap = [r and r["capture_pct"] for r in runs]
            row = dict(case=ref["case"], measured_capture_pct=ref["measured_capture_pct"], capture_pct=cap,
                       signed_error_pp=[c and c - ref["measured_capture_pct"] for c in cap], earlier_set_capture_pct=None if film == "finite_rate_epcsaft_henry" else ref["capture_pct"], runs=runs)
            if all(value is not None for value in cap):
                d = np.diff(cap)
                row["signed_mesh_changes_pp"] = d.tolist()
                if len(d) >= 2 and d[-1] * d[-2] > 0 and abs(d[-1]) < abs(d[-2]):
                    order = math.log2(d[-2] / d[-1])
                    row.update(observed_order=order, conditional_richardson_capture_pct=cap[-1] + d[-1] / (2**order - 1))
            rows.append(row)
        out["films"][film] = rows
        for label, cases in (("2C_to_7C", rows[1:]), ("1C_to_7C", rows)):
            out.setdefault(f"mean_absolute_error_{label}_pp", {})[film] = [
                float(np.mean([abs(r["signed_error_pp"][i]) for r in cases])) if all(r["capture_pct"][i] is not None for r in cases) else None for i in range(len(nodes))]
    return out


if __name__ == "__main__":
    out = summarize(NODES, attempt)
    (T / "summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    for film, rows in out["films"].items():
        print(film, "MAE 2C-7C", out["mean_absolute_error_2C_to_7C_pp"][film], "1C-7C", out["mean_absolute_error_1C_to_7C_pp"][film])
        for r in rows:
            print("  ", r["case"], r["measured_capture_pct"], ["%.2f" % c if c else "-" for c in r["capture_pct"]], "earlier", ["%.2f" % c if c else "-" for c in r["earlier_set_capture_pct"] or []], "order", r.get("observed_order"))
