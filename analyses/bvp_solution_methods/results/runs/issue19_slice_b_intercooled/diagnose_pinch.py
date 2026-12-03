"""Evaluate gas and bulk liquid CO2 fugacities on the saved K6 bed profiles."""
import csv
import sys

import numpy as np
from mea_absorption_column.column import _prepare_conserved_column_in_process
from mea_absorption_column.config.column import resolve_column_config
from run_study import INPUT, STUDY, read


def probe(label):
    attempt = read(STUDY / "attempts" / label / "attempt.json")
    config = resolve_column_config(read(INPUT / f"{label}.request.json"))
    assembly = _prepare_conserved_column_in_process(config)["assembly"]
    native = attempt["native_profile"]
    indices = [assembly[p].output_index["fugacity:carbon-dioxide"] for p in ("liquid", "vapor")]
    rows = []
    for i, (z, u) in enumerate(zip(native["grid"], np.array(native["state_matrix"]).T, strict=True)):
        liquid, vapor = assembly["balance"](u[:8], u[8:11])[3:5]
        fl, fv = float(liquid[indices[0]]), float(vapor[indices[1]])
        rows.append(dict(node=i, bed_from_bottom=1+i//config.numerics.as_dict()["solver_settings"]["nodes"],
                         z_m=z, gas_CO2_fugacity_Pa=fv, bulk_liquid_CO2_fugacity_Pa=fl,
                         gas_minus_bulk_Pa=fv-fl, CO2_flux_mol_m2_s=u[8]))
    with (STUDY / f"{label}-driving-force.csv").open("w") as handle:
        writer = csv.DictWriter(handle, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(label, rows[0], min(rows, key=lambda x: abs(x["gas_minus_bulk_Pa"])))


if __name__ == "__main__":
    probe(sys.argv[1])
