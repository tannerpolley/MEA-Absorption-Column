"""Group-weighted calibration and held-out testing on Dugas's 7 m MEA."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator, PPoly
from scipy.optimize import brentq
from scipy.stats import f

from film_cases import FilmCases
from wetted_wall import dugas_group, settings

TRAIN = [0, 1, 2, 4, 5, 6]
HOLDOUT = [3, 7]
BOUNDS = (1 / 3, 3.)
PROFILE = (.001, .01, .05, .15, 1 / 3, .6, 1., 1.6, 3., 10., 30., 100.)


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def rms(values, axis=None):
    return np.sqrt(np.mean(np.asarray(values)**2, axis=axis))


def statistics(group):
    rows = group["rows"]
    data = np.array([row["flux_mol_m2_s"] for row in rows])
    prediction = np.array([row["predicted_flux_mol_m2_s"] for row in rows])
    err = prediction - data
    pressure = np.array([row["inlet_wet_Pa"] for row in rows])
    data_slope, data_intercept = np.polyfit(pressure, data, 1)
    pred_slope, pred_intercept = np.polyfit(pressure, prediction, 1)
    return {"temperature_K": group["temperature_K"], "loading": group["loading"],
            "bias_mol_m2_s": float(np.mean(err)), "rmse_mol_m2_s": float(rms(err)),
            "measured_rms_mol_m2_s": float(rms(data)), "normalized_rmse": float(rms(err) / rms(data)),
            "measured_slope_mol_m2_s_pa": float(data_slope),
            "predicted_slope_mol_m2_s_pa": float(pred_slope),
            "measured_zero_pa": float(-data_intercept / data_slope),
            "predicted_zero_pa": float(-pred_intercept / pred_slope),
            "measured_equilibrium_pa": rows[0]["equilibrium_Pa"],
            "fit_a_equilibrium_fugacity_pa": group["fit_a_equilibrium_fugacity_pa"],
            "all_solves_accepted": group["all_solves_accepted"]}


def stationary_minimum(curve, lower, upper):
    candidates = [lower, upper] + [float(x) for x in curve.derivative().roots(extrapolate=False)
                                   if lower < x < upper]
    return min(candidates, key=curve)


def profile_summary(output):
    records = {i: read_lines(output / f"profile_{i}.jsonl") for i in TRAIN}
    samples = defaultdict(dict)
    for i, group in records.items():
        for row in group:
            if max(solve["residual_inf"] for solve in row["solves"]) <= 1e-6:
                samples[row["multiplier"]][i] = statistics(row)["normalized_rmse"]**2
    retained = [(np.log(value), list(errors[i] for i in TRAIN)) for value, errors in sorted(samples.items())
                if set(errors) == set(TRAIN)]
    log_rates = np.array([item[0] for item in retained])
    sq_error = np.array([item[1] for item in retained])
    if len(log_rates) < 3 or log_rates[0] > np.log(BOUNDS[0]) or log_rates[-1] < np.log(BOUNDS[1]):
        raise ValueError("Insufficient accepted profile samples to fit both multiplier bounds")
    group_curves = PchipInterpolator(log_rates, sq_error, axis=0, extrapolate=False)
    curve = PPoly(np.mean(group_curves.c, axis=-1), log_rates, extrapolate=False)
    lower, upper = np.log(BOUNDS)
    bounded = stationary_minimum(curve, lower, upper)
    free = stationary_minimum(curve, log_rates[0], log_rates[-1])
    # Conditional profile interval under independent RMS-standardized errors.
    # Within-group error correlation is also assessed by leaving each group out.
    threshold = float(curve(free) * (1 + f.ppf(.95, 1, 35) / 35))
    crossings = curve.solve(threshold, extrapolate=False)
    left, right = crossings[crossings < free], crossings[crossings > free]
    interval = [float(np.exp(left[-1])) if left.size else None,
                float(np.exp(right[0])) if right.size else None]
    training_jackknife = [float(np.exp(stationary_minimum(
        PPoly(np.mean(np.delete(group_curves.c, j, axis=-1), axis=-1), log_rates, extrapolate=False),
        log_rates[0], log_rates[-1],
    ))) for j in range(len(TRAIN))]
    summary = {
        "train_groups": TRAIN, "holdout_groups": HOLDOUT,
        "bounded_multiplier": float(np.exp(bounded)), "unrestricted_multiplier": float(np.exp(free)),
        "bounded_train_normalized_rmse_interpolated": float(np.sqrt(curve(bounded))),
        "unrestricted_train_normalized_rmse_interpolated": float(np.sqrt(curve(free))),
        "bounded_estimate_on_boundary": bool(bounded in (lower, upper)),
        "unrestricted_estimate_at_profile_endpoint": bool(free in (log_rates[0], log_rates[-1])),
        "conditional_profile_95_percent_interval": interval,
        "bounded_profile_interval_intersected_with_allowed_range": [
            max(BOUNDS[0], interval[0]) if interval[0] is not None else BOUNDS[0],
            min(BOUNDS[1], interval[1]) if interval[1] is not None else BOUNDS[1]],
        "leave_one_training_group_out_multipliers": training_jackknife,
        "conditional_profile_loss_threshold": threshold,
        "profile": [{"multiplier": float(np.exp(x)), "normalized_rmse": float(np.sqrt(np.mean(y))),
                     "normalized_group_rmse": np.sqrt(y).tolist()} for x, y in retained],
    }
    (output / "profile.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: val for key, val in summary.items() if key != "profile"}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("mode", choices=("profile", "summarize", "predict", "evaluate"))
    parser.add_argument("--group", type=int)
    parser.add_argument("--multipliers", type=float, nargs="+")
    parser.add_argument("--cells", type=int, default=24)
    parser.add_argument("--ions", type=float, default=1.)
    parser.add_argument("--ionic-variant", choices=("md", "corrected_dilute"), default="md")
    parser.add_argument("--refine-pressure", action="store_true")
    parser.add_argument("--label", default="fit")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode == "summarize":
        profile_summary(args.output)
        return
    cases = FilmCases()
    rows = settings()[6 * args.group:6 * (args.group + 1)]
    if args.mode == "evaluate":
        fitted = json.loads((args.output / "profile.json").read_text())
        bounded = fitted["bounded_multiplier"]
        experiments = [("bounded", bounded, 1., "md"),
                       ("unrestricted", fitted["unrestricted_multiplier"], 1., "md"),
                       ("ions_half", bounded, .5, "md"), ("ions_double", bounded, 2., "md"),
                       ("ions_dilute", bounded, 1., "corrected_dilute")]
    else:
        multipliers = args.multipliers or PROFILE
        label = "profile" if args.mode == "profile" else args.label
        experiments = [(label, multiplier, args.ions, args.ionic_variant) for multiplier in multipliers]
    for label, multiplier, ionic_factor, variant in experiments:
        tag = f"{label}_{args.group}"
        with (args.output / f"{tag}_solves.jsonl").open("a") as log, (
                args.output / f"{tag}.jsonl").open("a") as out:
            result = dugas_group(cases, rows, args.cells, log, multiplier, ionic_factor,
                                 include_outlets=args.mode == "predict", ionic_variant=variant,
                                 refine_pressure=args.refine_pressure)
            out.write(json.dumps(result, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
