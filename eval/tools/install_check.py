"""Install the built setup program for this user, use the installed copy, and remove it again.

    uv run python eval/tools/install_check.py [--setup dist/Vole-<version>-setup.exe] [--dir PATH] [--social VIDEO]

What it checks (each printed, and written to eval/out/install_check.json):
1. the setup program installs quietly into a fresh folder, with a Start-menu shortcut and an entry in
   Windows' list of apps (HKCU only; no administrator rights);
2. the installed Vole.exe runs its self-check on Sturman et al.'s plus-maze video EPM_6, from a different working
   folder and with Python and uv removed from PATH (so nothing of the development set-up can help it), and says where
   the general pose model runs (``pose_device``: "directml" when the graphics card is used through DirectML);
2b. with ``--social``, the installed copy also analyses one of the owner's social-interaction videos (two black mice in
   an open field, ``SI_Test_393x394_*.mp4``, never in git; floor corners as in eval/tools/si_owner.py) as the social
   test with two animals, the pose model and learned identity included;
3. ``Vole.exe --uninstall --quiet`` removes the shortcut, the entry and the folder, and keeps the user's
   settings folder.
Not a clean machine: the same Windows user, with the same fonts and system libraries.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "packaging"))
import setup_vole  # noqa: E402


def registry_entry() -> dict | None:
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, setup_vole.UNINSTALL_KEY) as k:
            return {name: winreg.QueryValueEx(k, name)[0] for name in ("DisplayName", "DisplayVersion",
                                                                        "UninstallString", "InstallLocation")}
    except OSError:
        return None


def clean_env() -> dict:
    env = dict(os.environ)
    keep = [p for p in env.get("PATH", "").split(os.pathsep)
            if p and not any(s in p.lower() for s in ("python", "uv", ".venv", "fable_behavior"))]
    env["PATH"] = os.pathsep.join(keep)
    for name in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT"):
        env.pop(name, None)
    return env


def main() -> int:
    from vole import __version__

    ap = argparse.ArgumentParser()
    ap.add_argument("--setup", default=str(ROOT / "dist" / f"Vole-{__version__}-setup.exe"))
    ap.add_argument("--dir", default=None)
    ap.add_argument("--social", default=None, help="the owner's SI_Test_393x394 video: also run the social test")
    args = ap.parse_args()
    work = Path(tempfile.mkdtemp(prefix="vole_install_check_"))
    target = Path(args.dir) if args.dir else work / "Programs" / "Vole"
    report: dict = {"setup": args.setup, "setup_mb": round(Path(args.setup).stat().st_size / 2**20, 1)}
    if registry_entry() is not None:
        print("Vole is already installed for this user: uninstall it first, or this check would replace it.")
        return 2
    env = clean_env()

    t = time.monotonic()
    r = subprocess.run([args.setup, "--quiet", "--dir", str(target)], env=env, capture_output=True, text=True,
                       timeout=900)
    report["install_s"] = round(time.monotonic() - t, 1)
    report["install_exit"] = r.returncode
    record = json.loads((target / setup_vole.INSTALL_FILE).read_text()) if r.returncode == 0 else {}
    report["install_record"] = record
    report["shortcut_made"] = all(Path(p).is_file() for p in record.get("shortcuts", [])) and bool(record.get("shortcuts"))
    report["registered"] = registry_entry()
    report["installed_mb"] = round(sum(f.stat().st_size for f in target.rglob("*") if f.is_file()) / 2**20, 1)
    print(json.dumps(report, indent=1), flush=True)

    # the installed copy, on a real plus-maze video, from elsewhere and without Python on PATH
    video = ROOT / "eval" / "data" / "sturman" / "EPM_6.mp4"
    fit = ROOT / "eval" / "out" / "install_check_fit.json"
    sys.path.insert(0, str(ROOT / "eval" / "tools"))
    import sturman_dlc

    sturman_dlc.plus_fit(sturman_dlc.read_dlc(ROOT / "eval/data/sturman_dlc/EPM/EPM_6.csv")).save(fit)
    out = work / "self_check"
    cfg = work / "settings"
    t = time.monotonic()
    r = subprocess.run([str(target / "Vole.exe"), "--self-check", str(video), str(fit), str(out)],
                       env={**env, "VOLE_CONFIG_DIR": str(cfg)}, cwd=str(work), capture_output=True, text=True,
                       timeout=1800)
    report["self_check_s"] = round(time.monotonic() - t, 1)
    report["self_check_exit"] = r.returncode
    sc = out / "self_check.json"
    report["self_check"] = json.loads(sc.read_text()) if sc.is_file() else None
    print(json.dumps({k: (report["self_check"] or {}).get(k) for k in ("outcome", "seconds", "pose_device")},
                     indent=1), flush=True)

    if args.social:  # two mice sharing an open field: the social test, pose model and learned identity
        from si_owner import CORNERS, SIDE_CM

        from vole.app.arena_fit import OpenFieldFit

        sfit = ROOT / "eval" / "out" / "install_check_social_fit.json"
        OpenFieldFit(corners=CORNERS, centre_share=0.25, side_cm=SIDE_CM).save(sfit)
        sout = work / "self_check_social"
        t = time.monotonic()
        r = subprocess.run([str(target / "Vole.exe"), "--self-check", str(args.social), str(sfit), str(sout), "2"],
                           env={**env, "VOLE_CONFIG_DIR": str(cfg)}, cwd=str(work), capture_output=True, text=True,
                           timeout=3600)
        report["social_s"] = round(time.monotonic() - t, 1)
        report["social_exit"] = r.returncode
        sc = sout / "self_check.json"
        report["social"] = json.loads(sc.read_text()) if sc.is_file() else None
        if report["social"]:
            rec = next(sout.rglob("*_run.json"), None)
            report["social_run_record"] = json.loads(rec.read_text()) if rec else None
        print(json.dumps({k: (report["social"] or {}).get(k) for k in ("outcome", "seconds", "test", "animals")},
                         indent=1), flush=True)

    # remove it again
    cfg.mkdir(exist_ok=True)
    (cfg / "keep.txt").write_text("the user's settings")
    r = subprocess.run([str(target / "Vole.exe"), "--uninstall", "--quiet"], env=env, capture_output=True,
                       text=True, timeout=120)
    report["uninstall_exit"] = r.returncode
    end = time.monotonic() + 30
    while target.exists() and time.monotonic() < end:
        time.sleep(0.5)
    report["after_uninstall"] = {"folder_gone": not target.exists(), "registry_gone": registry_entry() is None,
                                 "shortcuts_gone": not any(Path(p).exists() for p in record.get("shortcuts", [])),
                                 "settings_kept": (cfg / "keep.txt").is_file()}
    print(json.dumps({k: report[k] for k in ("self_check_exit", "self_check_s", "uninstall_exit", "after_uninstall")},
                     indent=1))
    sc = report.get("self_check") or {}
    finder = sc.get("finder") or {}
    report["finder_ok"] = (finder.get("body_at_blob") or 0) > 0.5  # the installed copy must carry a working finder
    dest = ROOT / "eval" / "out" / "install_check.json"
    text = json.dumps(report, indent=1, default=str)
    home = json.dumps(str(Path.home()))[1:-1]  # as escaped inside JSON strings
    dest.write_text(text.replace(home, "~"), encoding="utf-8")  # no user name in a shared record
    ok = (report["install_exit"] == 0 and report["shortcut_made"] and report["registered"]
          and report["self_check_exit"] == 0 and report["finder_ok"] and all(report["after_uninstall"].values())
          and (not args.social or report.get("social_exit") == 0))
    print("PASSED" if ok else "FAILED", dest)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
