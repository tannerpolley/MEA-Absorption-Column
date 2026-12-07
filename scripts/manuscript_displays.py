"""Export the three MEA article displays from retained analysis results."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
PROJECT = Path("papers", "mea-absorption")
ANALYSES = ROOT / "analyses"
DISPLAYS = {
    "capture_temperature.pdf": "figures/species-film-capture-temperature.pdf",
    "twelve-state-capture-temperatures.pdf": "figures/twelve-state-capture-temperatures.pdf",
    "twelve_state_capture.tex": "tables/twelve_state_capture.tex",
}


def resolve_latex_root(override: Path | None) -> Path:
    if override is not None:
        return override
    if project_root := os.environ.get("MEA_PUBLICATIONS_ROOT"):
        return Path(project_root)
    return Path(os.environ.get("PUBLICATIONS_ROOT") or ROOT.parent / "Publications") / PROJECT


def render_displays(output: Path) -> None:
    species = ANALYSES / "species_film/scripts/plot_nccc.py"
    twelve_state = ANALYSES / "nccc_validation/figures/twelve_state/scripts/render.py"
    subprocess.run([sys.executable, species, "--output", output], cwd=ROOT, check=True)
    subprocess.run(
        [sys.executable, twelve_state, "--output", output, "--table", output / "twelve_state_capture.tex"],
        cwd=ROOT,
        check=True,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latex-root", type=Path, help="Publications project directory")
    parser.add_argument("--check", action="store_true", help="Check display bytes without exporting")
    args = parser.parse_args(argv)
    latex_root = resolve_latex_root(args.latex_root)
    if not (latex_root / "main.tex").is_file():
        parser.error(
            f"main.tex is missing in {latex_root}. Set --latex-root PATH or "
            "MEA_PUBLICATIONS_ROOT to the project directory, or PUBLICATIONS_ROOT "
            "to the Publications checkout."
        )

    different = False
    with TemporaryDirectory(prefix="mea-manuscript-displays-") as scratch:
        output = Path(scratch)
        render_displays(output)
        for name, relative in DISPLAYS.items():
            source = output / name
            target = latex_root / relative
            if args.check:
                if not target.is_file() or source.read_bytes() != target.read_bytes():
                    print(f"Different or missing: {relative}", file=sys.stderr)
                    different = True
                else:
                    print(f"Matches: {relative}")
            else:
                target.parent.mkdir(exist_ok=True)
                shutil.copyfile(source, target)
                print(f"Exported: {target}")
    return int(different)


if __name__ == "__main__":
    raise SystemExit(main())
