The installed program runs pose models on the graphics card through ONNX Runtime's DirectML build (any DirectX 12 card on Windows, NVIDIA, AMD or Intel), using Windows' own DirectML.dll; learning (identity, training, adapting) stays on the processor there.

Session 30 (2026-12-03). The owner installed Vole on another computer with a graphics card: pose ran on the
processor only. Why: the installed program carries PyTorch's processor build (the CUDA build is about 4 GB, see
[[the-installed-program-carries-pytorch]]), and `vole.pose.gpu` used the card only through PyTorch.

**What was done.** `vole.pose.gpu.from_directml` opens the same `.onnx` file with ONNX Runtime's
`DmlExecutionProvider` and uses it only when its heatmaps match the processor's on test crops (the same rule and
tolerance, 1e-4 of the range, as the PyTorch route, `_agrees`); otherwise the processor, as before. Order: PyTorch on
a GPU first (the developer set-up, unchanged), then DirectML, then the processor. `VOLE_DEVICE=cpu` turns both off.
The run record says `device: "directml"`.

**Measured** (RTX 4060 laptop GPU, general 11-point model, 256 px crops): heatmaps within 1.2e-6 of the processor's
range; points within 0.004 px; 833 crops a second against 14 on the processor while another analysis was running
(not an idle-machine timing).

**Building.** `build/pkgenv` (not in git) has `onnxruntime-directml` 1.24.4 in place of `onnxruntime` 1.32 (the
DirectML build lags; the finder, splitter and pose models all load in 1.24). `build_windows.py --with-torch` refuses an
environment without DirectML. The wheel's `DirectML.dll` is Microsoft's redistributable under Microsoft's own
(proprietary) terms; the build deletes it from the program folder, and Windows' own copy in System32 is used
(Windows 10 1903 and later; 1.15.6 on this Windows 11, newer than the wheel's 1.15.4). Checked: with the wheel's DLL
renamed, DirectML still ran from System32. This keeps a proprietary file out of an installer whose FFmpeg part is
GPL, and nothing new to credit beyond ONNX Runtime (MIT). On a Windows without DirectML the model stays on the
processor.

**Not on the card in the installed program:** learned identity, training a pose model and adapting one (PyTorch,
processor build). The Run step and the identity line now say so in words, instead of "no GPU found" on a computer
that has one.
