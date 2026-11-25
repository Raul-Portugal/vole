"""The Windows setup program and the uninstaller (milestone 7)."""

from __future__ import annotations

import importlib.util
import json
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _setup_module():  # noqa: ANN202 - packaging/setup_vole.py is a script, not part of the package
    spec = importlib.util.spec_from_file_location("setup_vole", ROOT / "packaging" / "setup_vole.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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
