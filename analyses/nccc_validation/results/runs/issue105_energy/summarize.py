"""Compare returned probe profiles with their same-grid reference."""
import csv
from pathlib import Path

import numpy as np

from probe import OUTPUT, read


def diagnostics(record, path):
    result = record["result"]
    info = dict(status=result["status"], accepted=result["accepted"],
                scaled_residual_inf=result["scaled_residual_inf"], iterations=result["iterations"])
    if result["profile_finite"]:
        fields = (("defects", "balance_scale"), ("algebraic_residual", "algebraic_scale"),
                  ("boundary_residual", "boundary_scale"))
        for field, scale in fields:
            raw = np.asarray(result[field])
            scaled = (raw.T / np.asarray(record["scaling"][scale])).T
            row, *node = np.unravel_index(abs(scaled).argmax(), scaled.shape)
            info.update({f"{field}_row": int(row), f"{field}_node_or_cell": int(node[0]) if node else None,
                         f"{field}_raw": raw[(row, *node)]})
    return {"attempt": str(path.relative_to(Path.cwd())), **info}


def metrics(record, taps):
    result = record["result"]
    profile = np.asarray(result["profile"])
    z = np.asarray(result["grid"])
    d = np.asarray(record["conserved"])
    g = d[[0, 1, 4], 0] + d[[2, 3, 5], -1] - d[[0, 1, 4], -1] - d[[2, 3, 5], 0]
    return dict(capture_pct=100 * (1-profile[2, -1]/profile[2, 0]),
                liquid_tap_k=np.interp(taps, z, profile[4]),
                vapor_tap_k=np.interp(taps, z, profile[5]),
                peak_liquid_k=profile[4].max(),
                water_peak_z_m=z[np.argmax(profile[3])],
                outlet_gas_k=profile[5, -1],
                vapor_water_evaporated_mol_s=profile[3].max()-profile[3, 0],
                vapor_water_condensed_mol_s=profile[3].max()-profile[3, -1],
                vapor_water_out_mol_s=profile[3, -1],
                enthalpy_out_minus_in_kw=g[2]/1000,
                model_co2_gap_mol_s=g[0], model_water_gap_mol_s=g[1])


def main():
    archived = read(OUTPUT / "budgets.json")
    records = []
    for folder in sorted((OUTPUT / "probes").glob("*/*/")):
        case = folder.parent.name
        path = folder / "result.json"
        inputs = read(folder / "inputs.json")
        nodes = inputs["request"]["numerics"]["solver_settings"]["nodes"]
        info = dict(case=case, probe=folder.name, nodes=nodes)
        if not path.is_file():
            log = folder.parent / (folder.name + ".log")
            info.update(accepted=False, status=log.read_text().splitlines()[-1])
        else:
            record = read(path)
            info.update(diagnostics(record, path))
            if record["result"]["profile_finite"]:
                taps = archived[case]["species"]["tap_m"]
                reference = read(folder.parent / f"baseline_n{nodes}/result.json")
                value = metrics(record, taps)
                base = metrics(reference, taps)
                info.update(value, capture_response_pp=value["capture_pct"]-base["capture_pct"])
                for i, z in enumerate(taps):
                    for name in ("liquid", "vapor"):
                        k = f"{name}_tap_k"
                        info[f"{name}_{z:.1f}m_response_k"] = value[k][i]-base[k][i]
                        info[f"{name}_{z:.1f}m_error_k"] = value[k][i]-archived[case]["reported_taps_k"][i]
                for name in ("liquid_tap_k", "vapor_tap_k"):
                    del info[name]
        records.append(info)

    columns = list(dict.fromkeys(key for item in records for key in item))
    with (OUTPUT / "probe_responses.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
