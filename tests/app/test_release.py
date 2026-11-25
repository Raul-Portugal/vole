"""Milestone 7 pieces: the example video, help and the guide, the setup program and the uninstaller."""

from __future__ import annotations

import importlib.util
import json
import zipfile
from pathlib import Path

import av
import pytest

from vole import example
from vole.app import help_text
from vole.app.session import STEPS

ROOT = Path(__file__).resolve().parents[2]


def _setup_module():  # noqa: ANN202 - packaging/setup_vole.py is a script, not part of the package
    spec = importlib.util.spec_from_file_location("setup_vole", ROOT / "packaging" / "setup_vole.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------- words
def test_every_step_has_help_and_a_guide():
    keys = [k for k, _, _ in help_text.TOPICS]
    assert len(keys) == len(set(keys))
    assert len(help_text.STEP_KEYS) == len(STEPS)
    for step in range(len(STEPS)):
        assert help_text.STEP_TOPIC[step] in keys
        for ex in (False, True):
            words = help_text.guide_words(step, example=ex)
            assert words and "{" not in words
    for _, title, body in help_text.TOPICS:
        assert title and ("<p>" in body or "<ul>" in body)
        assert "{" not in body and "TODO" not in body


def test_example_credit_names_the_source_and_licence():
    assert "CC BY 4.0" in example.CREDIT and "3608658" in example.CREDIT and "Sturman" in example.CREDIT


# ---------------------------------------------------------------------------- the example video
def test_make_copies_packets_and_copy_keeps_an_existing_copy(numbered_video, tmp_path, monkeypatch):
    path, times = numbered_video
    out = example.make(path, tmp_path / "bundled", seconds=float(times[len(times) // 2]))
    with av.open(str(out)) as c:
        got = [float(f.time) for f in c.decode(video=0)]
    assert got and abs(got[0] - float(times[0])) < 1e-6
    assert len(got) >= len(times) // 2  # at least the frames before the end, never re-timed
    assert (tmp_path / "bundled" / example.CREDITS_NAME).is_file()
    monkeypatch.setattr(example, "bundled_dir", lambda: tmp_path / "bundled")
    copied = example.copy_example(tmp_path / "docs")
    assert copied.read_bytes() == out.read_bytes()
    stamp = copied.stat().st_mtime_ns
    assert example.copy_example(tmp_path / "docs").stat().st_mtime_ns == stamp  # not copied again


def test_no_example_is_said_plainly(tmp_path, monkeypatch):
    monkeypatch.setattr(example, "bundled_dir", lambda: tmp_path / "none")
    assert example.example_path() is None
    with pytest.raises(FileNotFoundError):
        example.copy_example(tmp_path / "docs")


# ---------------------------------------------------------------------------- the window
def test_guide_on_at_first_start_and_remembered(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("VOLE_CONFIG_DIR", str(tmp_path / "cfg"))
    from vole.app.window import MainWindow

    w = MainWindow()
    w.show()
    assert w.first_run and w.guide_check.isChecked() and w.guide.isVisible()
    assert w.guide_text.text() == help_text.guide_words(0)
    w.guide_check.setChecked(False)
    assert not w.guide.isVisible()
    w.show_help()
    assert w._help.current_key() == "videos"
    w._help.close()
    w.close()
    w2 = MainWindow()
    assert not w2.first_run and not w2.guide_check.isChecked()
    w2.close()


def test_try_the_example_adds_it_and_the_guide_follows(qapp, tmp_path, monkeypatch, numbered_video):
    monkeypatch.setenv("VOLE_CONFIG_DIR", str(tmp_path / "cfg"))
    path, _ = numbered_video
    bundled = tmp_path / "bundled"
    bundled.mkdir()
    (bundled / example.NAME).write_bytes(path.read_bytes())
    monkeypatch.setattr(example, "bundled_dir", lambda: bundled)
    from tests.app.conftest import process_until
    from vole.app.window import MainWindow

    w = MainWindow()
    w.show()
    videos = w.pages[0]
    assert videos.example_card.isVisible()
    assert videos.add_example(tmp_path / "docs")
    process_until(lambda: w.session.is_complete(0))
    v = w.session.good_videos[0]
    assert v.path == tmp_path / "docs" / example.NAME and v.animal == example.ANIMAL
    assert w.is_example() and w.guide_text.text() == help_text.EXAMPLE_GUIDE["videos"]
    assert not videos.example_card.isVisible()
    w.close()


# ---------------------------------------------------------------------------- setup and uninstall
def _fake_payload(tmp_path: Path) -> Path:
    z = tmp_path / "Vole.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("Vole/Vole.exe", b"MZ fake")
        f.writestr("Vole/_internal/data.bin", b"x" * 5000)
        f.writestr("Vole/vole_version.json", json.dumps({"version": "9.9"}))
    return z


def test_setup_installs_replaces_and_uninstall_removes(tmp_path):
    setup = _setup_module()
    z = _fake_payload(tmp_path)
    target = tmp_path / "Programs" / "Vole"
    seen: list[float] = []
    rec = setup.install(z, target, shortcuts=False, registered=False, progress=seen.append)
    assert rec["version"] == "9.9" and (target / "Vole.exe").is_file()
    assert (target / "_internal" / "data.bin").stat().st_size == 5000 and seen[-1] == pytest.approx(1.0)
    (target / "stale.txt").write_text("from an earlier version")
    setup.install(z, target, shortcuts=False, registered=False)  # over an earlier copy
    assert not (target / "stale.txt").exists() and not target.with_name("Vole.new").exists()
    from vole.app.uninstall import uninstall

    assert uninstall(tmp_path / "Programs", quiet=True, remove_folder_later=False) == 2  # not an installed copy
    link = tmp_path / "Vole.lnk"
    link.write_text("shortcut")
    record = json.loads((target / setup.INSTALL_FILE).read_text())
    record["shortcuts"] = [str(link)]
    (target / setup.INSTALL_FILE).write_text(json.dumps(record))
    assert uninstall(target, quiet=True, remove_folder_later=False) == 0
    assert not link.exists()
