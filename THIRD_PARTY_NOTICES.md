# Third-party notices

Vole's own source code is licensed under the BSD 3-Clause License (see [LICENSE](LICENSE)). This file lists what
is **not** Vole's own: the components bundled in the Windows installer, and the data the model weights were
trained on. The source repository itself contains no third-party code, no videos and no model weights.

## Model weights (not in the repository; shipped in the installer and as release downloads)

| File | What it does | Trained on | Licence of the weights |
|---|---|---|---|
| `mouse_finder.onnx` | Finds a mouse's body where brightness fails (white mouse on white bedding) | DAMM detection sets: Kaul G, McDevitt J, Johnson J, Eban-Rothschild A (2024) *Sci Rep* 14:21366, Hugging Face `gauravkaul/DAMM_mouse_detection`, CC BY 4.0 | BSD-3-Clause, with attribution of the training data (CC BY 4.0) |
| `mouse_splitter.onnx` | Separates touching mice for positions, outlines and pose crops | DAMM detection sets (as above) | BSD-3-Clause, with attribution of the training data (CC BY 4.0) |
| `general_mouse_topview.onnx` | General 11-point top-view mouse pose model | See its card, `src/vole/pose/models/general_mouse_topview.json`: SuperAnimal TopViewMouse-5K (Ye et al. 2024, Zenodo 10618947; academic, non-commercial), MARS pose annotations (Segalin et al. 2021, CC BY-NC 4.0) and CC BY 4.0 label sets (Mathis et al. 2018; Labouesse et al. 2022; the Chan lab, Northwestern University; Lauer et al. 2022; the Bohacek lab's published DeepLabCut outputs) | **Academic, non-commercial use only; not to be used to harm any animal deliberately**, because of its training sources. Full terms, with TopViewMouse-5K's licence notice: [`packaging/licenses/general_mouse_topview-MODEL-LICENSE.txt`](packaging/licenses/general_mouse_topview-MODEL-LICENSE.txt), also in the installer's `licenses` folder and the models download |

Each model's card (the `.json` beside it, in the repository) records exactly what it was trained on, how, and its
measured error.

## Components bundled in the Windows installer

The installer is built with PyInstaller from the packages below (versions as built for 0.1.0). Each keeps its own
licence. The installed program carries the licence files of every bundled package, the LGPL-3.0 and GPL-3.0
texts, and this file, in its `licenses` folder (`packaging/build_windows.py` copies them).

| Component | Version | Licence | Source |
|---|---|---|---|
| Python | 3.12 | PSF License | https://www.python.org |
| PySide6 Essentials / Shiboken6 (Qt for Python) | 6.12.0 | LGPL-3.0 (used under LGPL; dynamically linked, the Qt libraries in `_internal/PySide6` can be replaced) | https://code.qt.io/cgit/pyside/pyside-setup.git |
| PyAV, with its bundled FFmpeg libraries | 19.0.2 (FFmpeg 9.0.2) | PyAV: BSD-3-Clause; the bundled FFmpeg build: **GPL** (see below) | https://github.com/PyAV-Org/PyAV, https://ffmpeg.org |
| OpenCV (opencv-python-headless) | 5.0.0.93 | Apache-2.0 | https://github.com/opencv/opencv-python |
| NumPy | 2.5.4 | BSD-3-Clause and others (see package) | https://numpy.org |
| SciPy | 1.18.1 | BSD-3-Clause | https://scipy.org |
| scikit-learn | 1.9.1 | BSD-3-Clause | https://scikit-learn.org |
| h5py / h5netcdf | 3.16.0 / 1.8.3 | BSD-3-Clause | https://www.h5py.org |
| ONNX Runtime (DirectML build in the Windows installer: `onnxruntime-directml` 1.24.4; Microsoft's `DirectML.dll` is not shipped, Windows' own copy is used) | 1.32.0 | MIT | https://onnxruntime.ai |
| ONNX | 1.23.2 | Apache-2.0 | https://onnx.ai |
| PyTorch (processor build) | 2.14.1 | BSD-3-Clause and others (see package) | https://pytorch.org |
| PyInstaller bootloader | 6.22.3 | GPL-2.0-or-later with the bootloader exception (allows bundling programs under any licence) | https://pyinstaller.org |
| OpenSSL, libffi, SQLite (from Python) | as shipped with Python 3.12 | Apache-2.0 / MIT / public domain | https://www.python.org |

### FFmpeg and the GPL

The PyAV wheel bundles an FFmpeg build that includes the GPL-licensed encoders libx264 and libx265. Vole never
calls those encoders (it reads video, and writes review videos with the operating system's own encoder), but the
libraries are present in the installed program. The **installer as a whole is therefore distributed on terms
compatible with the GNU General Public License**; Vole's own source code remains BSD-3-Clause.

The FFmpeg libraries are unmodified binaries as distributed in the PyAV 19.0.2 wheels on PyPI. Their corresponding
source is FFmpeg 9.0.2 (https://ffmpeg.org/download.html) with the build scripts of the PyAV project
(https://github.com/PyAV-Org/PyAV, tag `v19.0.2`, and the FFmpeg builds it references). If you need the exact
source of any GPL component shipped in a Vole installer and cannot find it there, open an issue in this
repository and it will be provided.

## Data used to evaluate Vole

Vole was measured against openly published recordings and annotations. None of them are redistributed here.
The full list, with authors, licences and links, is in [docs/VALIDATION.md](docs/VALIDATION.md#data-credits).
