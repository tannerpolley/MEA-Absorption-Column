from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
ANALYSIS = ROOT / "analyses/reactive_film_evidence"
AARD_SOURCE = ROOT / "analyses/nccc_validation/results/final/tables/issue34_rate_observation_comparisons.csv"
ANCHORS = ANALYSIS / "inputs/diffusion_anchor_assumptions.csv"
DUGAS = ANALYSIS / "inputs/dugas2011_table1_mea.csv"
RAMEZANI = ANALYSIS / "inputs/ramezani2021_si_rows.csv"
TABLES = ANALYSIS / "results/final/tables"


def _write(rows: list[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _build_aard() -> None:
    with AARD_SOURCE.open(newline="") as stream:
        source_rows = [row for row in csv.DictReader(stream) if row["metric"] == "AARD_percent"]
    if len(source_rows) != 20:
        raise AssertionError("expected 20 Putta2016 Table 4 aggregate AARD cells")
    rows = []
    for row in source_rows:
        rows.append(
            {
                "model": row["model"],
                "apparatus_or_dataset": row["apparatus_or_dataset"],
                "AARD_percent": f"{float(row['value']):.1f}",
                "source_locator": "Putta2016 printed p.349 Table 4",
                "evidence_scope": "aggregate_model_comparison_not_row_level_validation",
            }
        )
    _write(rows, TABLES / "putta2016_table4_aard_plot.csv")


def _copy_input(name: str, target: str) -> None:
    with (ANALYSIS / "inputs" / name).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise AssertionError(f"empty retained input: {name}")
    _write(rows, TABLES / target)


def _build_viscosity_sensitivity() -> None:
    with RAMEZANI.open(newline="") as stream:
        rows = [
            row
            for row in csv.DictReader(stream)
            if row["table_id"] == "S4"
            and row["property_or_metric"] == "viscosity"
            and row["T_K"] == "313.15"
        ]
    if len(rows) != 25:
        raise AssertionError("expected 25 exact Ramezani S4 rows at 313.15 K")
    reference = {
        row["co2_loading_mol_per_mol_mea"]: float(row["value"])
        for row in rows
        if row["sugar_wt_pct"] == "0"
    }
    output = []
    for row in rows:
        value = float(row["value"])
        output.append(
            {
                "T_K": row["T_K"],
                "co2_loading_mol_per_mol_mea": row["co2_loading_mol_per_mol_mea"],
                "sugar_wt_pct": row["sugar_wt_pct"],
                "viscosity_mPa_s": row["value"],
                "normalized_inverse_viscosity": f"{reference[row['co2_loading_mol_per_mol_mea']] / value:.8f}",
                "normalization": "no-sugar viscosity at same T and CO2 loading",
                "source_locator": row["source_locator"],
                "evidence_label": "verified",
                "claim_scope": "fixed_chemistry_viscosity_proxy_non_predictive",
            }
        )
    _write(output, TABLES / "ramezani_viscosity_sensitivity_plot.csv")


def main() -> None:
    _build_aard()
    # The chemical-potential tables are retained from the retired Engine study.
    _copy_input("diffusion_anchor_assumptions.csv", "diffusion_anchor_plot.csv")
    _copy_input("dugas2011_table1_mea.csv", "dugas2011_table1_mea_plot.csv")
    _build_viscosity_sensitivity()
    _copy_input("ganesan2026_si_rows.csv", "ganesan2026_si_rows_plot.csv")
    _copy_input("ganesan2026_si_model_choices.csv", "ganesan2026_si_model_choices_plot.csv")
    print("retained reactive-film plot data generated")


if __name__ == "__main__":
    main()
