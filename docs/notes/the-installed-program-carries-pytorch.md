The installed program now carries PyTorch's processor-only build (+150 MB to download, +365 MB installed), so learned identity, pose training and adapting work without the developer set-up; build it from a separate environment, because the CUDA build in the main one is about 4 GB.

Session 27 (2026-12-01), `docs/TOUCHING.md` step 1. Why: without PyTorch the installed program had no learned
identity, so on UDMT's three look-alike mice 51 of 117 contacts (44%, about 400 an hour) were left to the user; on the
processor with the look and pooling, 6 of 117.

**How to build.** The main `.venv` has PyTorch for CUDA 12.6 (4.0 GB of `torch`), too big to ship. A second environment
`build/pkgenv` (not in git) holds the same packages (`uv pip freeze` of the main one without torch, nvidia and vole,
in `build/pkg_requirements.txt`), PyTorch of the same version from `https://download.pytorch.org/whl/cpu` (481 MB
installed) and Vole itself editable. Then `build/pkgenv/Scripts/python.exe packaging/build_windows.py --with-torch`;
it refuses a CUDA PyTorch. Plain `uv run python packaging/build_windows.py` still makes the build without PyTorch.

**Sizes (measured):** setup program 360 MB (was 212), zip 352 MB (was 202), installed 901 MB (torch 365 MB, cv2 111,
PySide6 74, av 64, scipy 51, onnxruntime 44, models 42: general pose model with its `.pt` for adapting, and the
splitter of touching mice).

**Check:** `eval/tools/install_check.py` passed: quiet install for this user, self-check on Sturman's EPM_6 from
another folder with Python and uv off the PATH (analysis done; PyTorch 2.14.1+cpu ran a training step of the identity
network; the splitter split a drawn pair), uninstall removed folder, entry and shortcut and kept the settings. Not
checked inside the installed copy: a whole several-animal analysis with learned identity (no way to drive it without
the window); the same code runs from source.

**Not in it:** the graphics card. Training and identity in the installed program use the processor (identity on UDMT:
about 15 minutes of learning per 7-minute video, stopped at its limit). A GPU build would be about 4 GB more.
