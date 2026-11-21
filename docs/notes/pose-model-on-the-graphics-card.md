The pose model runs 6.4x faster on the graphics card with identical points, once TF32 is off and the network is checked against ONNX Runtime.

- The model files are ONNX exported from PyTorch with batch norms folded into the convolutions, so the
  names of the weights are lost. `vole.pose.gpu` rebuilds `PoseNet` without its batch norms and gives each
  convolution the folded weights of the ONNX convolution at the same place in the order of computation (54
  of each in the general model). It is used only after it reproduces ONNX Runtime's heatmaps on test crops
  (to 1e-4 of their range); otherwise the model stays on the processor. `VOLE_DEVICE=cpu` forces the
  processor. Needs PyTorch (the `train` extra); the packaged build has none, so it stays on the processor.
- **TF32 moved the heatmaps by 2.6e-4 (2e-3 of their range)** on an RTX 4060: PyTorch allows TF32 in cuDNN
  convolutions by default. With it off the difference is 1.5e-7.
- Measured 2026-11-21, owner's first plus-maze video (9,943 frames, 5.5 min), general model, stored tracks:
  processor (ONNX Runtime, 4 threads) 88.9 s, graphics card 14.0 s; all 46,667 points present in both,
  largest difference 0.0001 px. Raw throughput: 1,439 crops/s on the card in 32-bit floats (2,390 in 16-bit,
  not used: answers would differ) against about 109 on the processor with other work running.
- Batches of 64 crops on the card, 16 on the processor (`run_pose`, `batch=None`). Each worker process
  loads PyTorch (memory: `vole.machine.WORKER_GB_POSE`).
