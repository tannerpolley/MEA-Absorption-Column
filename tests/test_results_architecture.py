import csv
import json
import subprocess
import sys
from pathlib import Path

from mea_absorption_column.benchmark import BenchmarkSettings


ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "analyses" / "nccc_validation"


def test_nccc_validation_uses_active_authority_layout():
    authority = json.loads((ROOT / "analyses/authority.json").read_text())
    nccc = authority["studies"]["nccc_validation"]
    root = nccc["root"]
    assert {f"{root}/results/{name}" for name in ("final", "runs")}.isdisjoint(
        authority["legacy_output_roots"]
    )
    assert not (ANALYSIS / "results/final").exists()
    for artifact in (*nccc["current"]["artifacts"].values(), *nccc["supporting"].values()):
        assert (ROOT / (artifact if isinstance(artifact, str) else artifact["path"])).is_file()


def test_benchmark_default_output_is_study_scratch():
    assert BenchmarkSettings().output_dir.as_posix() == ".pse-runs/nccc_validation/benchmark"


def test_nccc_bundle3_checks_from_retained_receipts():
    subprocess.run(
        [sys.executable, str(ANALYSIS / "scripts/check_issue78_bundle3.py"), "--check-retained"],
        cwd=ROOT,
        check=True,
    )


def test_historical_seven_state_comparison_still_has_the_3c_reference():
    with (ANALYSIS / "results/reference/raw_c_case_thermo_benchmark.csv").open(newline="") as stream:
        row = next(row for row in csv.DictReader(stream)
                   if row["case_id"] == "3C" and row["thermo_model"] == "epcsaft_ionic")
    assert row["success"] == "True"
    assert 0.0 < float(row["capture_pct"]) < 100.0


def test_old_docs_benchmark_gallery_is_removed():
    assert not (ROOT / "docs" / "benchmark_figures").exists()

    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "docs/benchmark_figures" not in text
    assert "benchmark_figures/" not in text


def test_manuscript_sources_live_outside_analysis_checkout():
    scientific = ROOT / "docs" / "scientific"
    assert not (scientific / "latex").exists()
    assert not (scientific / "writing").exists()
