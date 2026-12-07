import importlib.util
from pathlib import Path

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
