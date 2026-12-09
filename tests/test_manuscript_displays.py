import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "manuscript_displays.py"
SPEC = importlib.util.spec_from_file_location("manuscript_displays", SCRIPT)
displays = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(displays)


def test_publications_root_precedence(tmp_path, monkeypatch):
    monkeypatch.setattr(displays, "ROOT", tmp_path / "analysis")
    project = tmp_path / "project-override"
    publications = tmp_path / "repo-override"
    monkeypatch.setenv("MEA_PUBLICATIONS_ROOT", str(project))
    monkeypatch.setenv("PUBLICATIONS_ROOT", str(publications))

    flag = tmp_path / "flag-override"
    assert displays.resolve_latex_root(flag) == flag
    assert displays.resolve_latex_root(None) == project
    monkeypatch.delenv("MEA_PUBLICATIONS_ROOT")
    assert displays.resolve_latex_root(None) == publications / "papers" / "mea-absorption"
    monkeypatch.delenv("PUBLICATIONS_ROOT")
    assert displays.resolve_latex_root(None) == tmp_path / "Publications" / "papers" / "mea-absorption"


def test_missing_manuscript_root_exits_two(tmp_path, capsys):
    missing = tmp_path / "missing"
    with pytest.raises(SystemExit) as error:
        displays.main(["--latex-root", str(missing)])

    assert error.value.code == 2
    message = capsys.readouterr().err
    for hint in ("main.tex", str(missing), "--latex-root", "MEA_PUBLICATIONS_ROOT", "PUBLICATIONS_ROOT"):
        assert hint in message
    assert not missing.exists()


def test_check_reports_one_changed_byte_without_writing(tmp_path, monkeypatch, capsys):
    manuscript = tmp_path / "manuscript"
    manuscript.mkdir()
    (manuscript / "main.tex").touch()
    assets = {
        "capture_temperature.pdf": "figures/species-film-capture-temperature.pdf",
        "twelve-state-capture-temperatures.pdf": "figures/twelve-state-capture-temperatures.pdf",
        "twelve_state_capture.tex": "tables/twelve_state_capture.tex",
    }

    def render_fixture(output):
        for name in assets:
            (output / name).write_bytes(b"retained")

    monkeypatch.setattr(displays, "render_displays", render_fixture)
    args = ["--latex-root", str(manuscript)]
    assert displays.main(args) == 0
    for relative in assets.values():
        assert (manuscript / relative).read_bytes() == b"retained"
    assert displays.main([*args, "--check"]) == 0

    relative = assets["capture_temperature.pdf"]
    changed = manuscript / relative
    changed.write_bytes(b"retaineD")
    assert displays.main([*args, "--check"]) == 1
    assert relative in capsys.readouterr().err
    assert changed.read_bytes() == b"retaineD"


def test_tracked_manifest_passes_without_publications(tmp_path):
    missing = str(tmp_path / "missing")
    result = subprocess.run(
        [sys.executable, SCRIPT, "--check-manifest"],
        cwd=tmp_path,
        env={**os.environ, "MEA_PUBLICATIONS_ROOT": missing, "PUBLICATIONS_ROOT": missing},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_publications_export_inputs_resolve_from_checked_authority(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))

    manifest = json.loads((displays.ROOT / displays.EXPORT_MANIFEST).read_text(encoding="utf-8"))
    assert displays.resolve_export_artifacts() == {
        key: Path(entry["path"]) for key, entry in manifest["artifacts"].items()
    }


def test_check_manifest_rejects_tampered_digest(tmp_path, monkeypatch, capsys):
    manifest = json.loads((displays.ROOT / "displays/export/manifest.json").read_text(encoding="utf-8"))
    capture = manifest["artifacts"]["seven_case_capture"]
    digest = capture["sha256"]
    capture["sha256"] = ("1" if digest[0] == "0" else "0") + digest[1:]
    tampered = tmp_path / "manifest.json"
    tampered.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(displays, "EXPORT_MANIFEST", tampered)

    assert displays.main(["--check-manifest"]) == 1
    assert "seven_case_capture SHA-256 mismatch" in capsys.readouterr().err


def test_check_manifest_rejects_ancestor_with_different_artifact(tmp_path, monkeypatch, capsys):
    outer = tmp_path / "outer"
    research = tmp_path / "research"
    outer.mkdir()
    research.mkdir()
    monkeypatch.setattr(displays, "ROOT", research)
    monkeypatch.setattr(displays, "resolve_export_artifacts", lambda: displays.EXPORT_ARTIFACTS)
    env = displays.git_environment()

    def git(repo, *args):
        return subprocess.run(
            ["git", *args], cwd=repo, env=env, check=True, capture_output=True, text=True
        ).stdout.strip()

    for repo in (outer, research):
        git(repo, "init")
        git(repo, "config", "user.name", "Manifest Test")
        git(repo, "config", "user.email", "manifest@example.invalid")
    (outer / "README").write_text("Outer repository\n", encoding="utf-8")
    git(outer, "add", "README")
    git(outer, "commit", "-m", "Track outer README")
    outer_head = git(outer, "rev-parse", "HEAD")
    outer_status = git(outer, "status", "--porcelain")

    git_dir = outer / ".git"
    alternates = tmp_path / "alternate-objects"
    alternates.mkdir()
    for name, value in {
        "GIT_DIR": git_dir,
        "GIT_WORK_TREE": outer,
        "GIT_INDEX_FILE": git_dir / "index",
        "GIT_COMMON_DIR": git_dir,
        "GIT_OBJECT_DIRECTORY": git_dir / "objects",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES": alternates,
    }.items():
        monkeypatch.setenv(name, str(value))

    for path in displays.EXPORT_ARTIFACTS.values():
        artifact = research / path
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_bytes(b"older result\n")
    git(research, "add", "analyses")
    git(research, "commit", "-m", "Retain initial results")
    ancestor = git(research, "rev-parse", "HEAD")

    path = displays.EXPORT_ARTIFACTS["seven_case_capture"]
    (research / path).write_bytes(b"updated result\n")
    git(research, "add", str(path))
    git(research, "commit", "-m", "Update capture result")
    assert displays.main(["--export-manifest"]) == 0
    assert displays.main(["--check-manifest"]) == 0

    manifest_path = research / displays.EXPORT_MANIFEST
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["commit"] == git(research, "rev-parse", "HEAD")
    manifest["commit"] = ancestor
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    assert displays.main(["--check-manifest"]) == 1
    assert f"{path} SHA-256 mismatch against {ancestor}" in capsys.readouterr().err
    assert git(outer, "rev-parse", "HEAD") == outer_head
    assert git(outer, "status", "--porcelain") == outer_status
