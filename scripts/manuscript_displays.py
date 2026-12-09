"""Export the three MEA article displays from retained analysis results."""

import argparse
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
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
EXPORT_MANIFEST = Path("displays/export/manifest.json")
EXPORT_REPO = "MEA-Absorption-Column"
SEVEN_CASE = Path("analyses/species_film/results/runs/seven_case")
ISSUE117 = Path("analyses/nccc_validation/results/runs/issue117_wider_nccc")
EXPORT_ARTIFACTS = {
    "seven_case_capture": SEVEN_CASE / "capture.csv",
    "seven_case_axial_profiles": SEVEN_CASE / "axial_profiles.csv",
    "seven_case_temperature_taps": SEVEN_CASE / "temperature_taps.csv",
    "issue117_axial_profiles": ISSUE117 / "axial_profiles.csv",
    "issue117_temperature_taps": ISSUE117 / "temperature_taps.csv",
}


def git_environment() -> dict[str, str]:
    # Git hooks can export repository settings that override cwd in child Git commands.
    local_vars = subprocess.run(
        ["git", "rev-parse", "--local-env-vars"], check=True, capture_output=True, text=True
    ).stdout.splitlines()
    return {name: value for name, value in os.environ.items() if name not in local_vars}


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=ROOT, env=git_environment(), capture_output=True)


def artifact_digest(commit: str, path: Path) -> str:
    blob = git("cat-file", "blob", f"{commit}:{path.as_posix()}")
    if blob.returncode:
        raise ValueError(f"{path} is missing from {commit}")
    digest = sha256(blob.stdout).hexdigest()
    if sha256((ROOT / path).read_bytes()).hexdigest() != digest:
        raise ValueError(f"{path} SHA-256 mismatch against {commit}")
    return digest


def resolve_export_artifacts() -> dict[str, Path]:
    from check_analysis_authority import AuthorityError, resolve_artifact

    paths = {}
    for name, contracted_path in EXPORT_ARTIFACTS.items():
        study = "species_film" if name.startswith("seven_case_") else "nccc_validation"
        try:
            path = Path(resolve_artifact(ROOT, study, name, tier="current")["path"])
        except AuthorityError as exc:
            raise ValueError(str(exc)) from exc
        if path != contracted_path:
            raise ValueError(f"{name} requires the Publications locator {contracted_path}, got {path}")
        paths[name] = path
    return paths


def export_manifest() -> None:
    paths = resolve_export_artifacts()
    head = git("rev-parse", "HEAD")
    if head.returncode:
        raise ValueError("cannot resolve the research revision at HEAD")
    commit = head.stdout.decode().strip()
    manifest = {
        "schema_version": 1,
        "repo": EXPORT_REPO,
        "commit": commit,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "artifacts": {
            name: {"path": path.as_posix(), "sha256": artifact_digest(commit, path)}
            for name, path in paths.items()
        },
    }
    target = ROOT / EXPORT_MANIFEST
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def check_manifest() -> None:
    manifest = json.loads((ROOT / EXPORT_MANIFEST).read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 1:
        raise ValueError("expected schema_version 1")
    if manifest.get("repo") != EXPORT_REPO:
        raise ValueError(f"repo must be {EXPORT_REPO}")

    commit = manifest.get("commit")
    if (not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit)
            or git("cat-file", "-t", commit).stdout != b"commit\n"
            or git("merge-base", "--is-ancestor", commit, "HEAD").returncode):
        raise ValueError("commit must be a full lowercase Git SHA at or before HEAD")

    timestamp = manifest.get("generated_at")
    try:
        utc = (isinstance(timestamp, str) and "T" in timestamp
               and datetime.fromisoformat(timestamp).utcoffset() == timedelta(0))
    except ValueError:
        utc = False
    if not utc:
        raise ValueError("generated_at must be an ISO 8601 UTC timestamp")

    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict) or artifacts.keys() != EXPORT_ARTIFACTS.keys():
        raise ValueError("artifacts must contain the five contracted names")
    for name, path in EXPORT_ARTIFACTS.items():
        artifact = artifacts[name]
        digest = artifact.get("sha256") if isinstance(artifact, dict) else None
        if (not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
                or artifact.get("path") != path.as_posix()):
            raise ValueError(f"{name} requires path {path} and a lowercase SHA-256")
        for revision in ("HEAD", commit):
            if artifact_digest(revision, path) != digest:
                raise ValueError(f"{name} SHA-256 mismatch: {path}")


def resolve_latex_root(override: Path | None) -> Path:
    if override is not None:
        return override
    if project_root := os.environ.get("MEA_PUBLICATIONS_ROOT"):
        return Path(project_root)
    return Path(os.environ.get("PUBLICATIONS_ROOT") or ROOT.parent / "Publications") / PROJECT


def render_displays(output: Path) -> None:
    species = ANALYSES / "species_film/scripts/plot_nccc.py"
    twelve_state = ANALYSES / "nccc_validation/scripts/twelve_state/render.py"
    env = git_environment()
    subprocess.run([sys.executable, species, "--output", output], cwd=ROOT, env=env, check=True)
    subprocess.run(
        [sys.executable, twelve_state, "--output", output, "--table", output / "twelve_state_capture.tex"],
        cwd=ROOT,
        env=env,
        check=True,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latex-root", type=Path, help="Publications project directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Check display bytes without exporting")
    mode.add_argument("--export-manifest", action="store_true", help="Write the research display manifest at HEAD")
    mode.add_argument("--check-manifest", action="store_true", help="Validate the research display manifest")
    args = parser.parse_args(argv)
    if args.export_manifest or args.check_manifest:
        try:
            if args.export_manifest:
                export_manifest()
                print(f"Exported: {EXPORT_MANIFEST}")
            else:
                check_manifest()
                print(f"Validated: {EXPORT_MANIFEST}")
        except (OSError, ValueError) as exc:
            print(f"{EXPORT_MANIFEST}: {exc}", file=sys.stderr)
            return 1
        return 0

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
