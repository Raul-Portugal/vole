# Pose mode feasibility test (2026-11-13)

> **Note from the milestone 0 review (2026-11-13).** The raw outputs behind this report (benchmark and training logs) were written to a scratch folder and are not in the repository, so its numbers cannot be rechecked without rerunning `eval/spikes/pose_feasibility/`. The summary below gives 3.2–3.7 px and section 7 gives 3.0–3.7 px (0.96–1.18× the published 3.09 px); which runs each range covers was not recorded. Treat the figures as measured once, not independently confirmed. The next pose work should store its results under `eval/results/`.

Summary: a 4.5 M-parameter keypoint network on a 256×256 crop meets all three pose targets on the DeepLabCut open-field data, and training a usable model on a laptop CPU takes minutes, not half an hour.

**Answer to the three targets** (all measured on this laptop unless marked published):
1. **Speed ≥ 30 frames/s without a GPU: met.** ONNX Runtime on the CPU runs the model at 194 frames/s with default threads and 52 frames/s with one thread.
2. **Usable model from ~100 labelled frames in under 30 min without a GPU: met.** CPU-only: within 10% of final accuracy after 2.7 min (pretrained start) and 5.7 min (from scratch); a full short run takes 6–9 min.
3. **Within 1.5× of DeepLabCut's published error: met.** Mean error 3.2–3.7 px on two held-out mice, against DeepLabCut's published 3.09 px (ResNet-50) on random held-out frames; the 1.5× bar is 4.6 px.

Measured means: run on this laptop (Intel i5-13450HX, 16 GB RAM, NVIDIA RTX 4060 Laptop 8 GB, Windows 11; PyTorch 2.11.0+cu128, ONNX Runtime 1.31.1). Published means: taken from the cited source; I did not rerun them.

## 1. The data and the split

DeepLabCut open-field set (`eval/data/dlc-openfield/openfield-Pranav-2018-08-20/`, CC-BY 4.0, Zenodo 4008504). Read from the label CSV files and PNG frames only. All frames are greyscale. 1,066 labelled frames from 13 videos of 8 mouse folders (m1–m8), 4 points each (snout, left ear, right ear, tail base); 2 points missing in total (measured).

| Camera | Videos (frames) | Image size | Snout–tail base, median | Ear–ear, median |
|---|---|---|---|---|
| 1: whole arena | m1s1 (116), m1s2 (116), m2s1 (116), m3s1 (60), m3s2 (47), **m4s1 (116)** | 640×480 | 113–118 px | 20–22 px |
| 2: close-up | m5s1 (66), m6s1 (72), m6s2 (73), m7s1 (66), m7s2 (73), m7s3 (73), **m8s1 (72)** | about 800×560 to 800×800 (cropped per video) | 261–293 px | 37–63 px |

**Split by animal:** test = all frames of mouse m4 (m4s1, camera 1, 116 frames) and mouse m8 (m8s1, camera 2, 72 frames), 188 frames; training = the other 11 videos, 878 frames. No test mouse appears in training. The smaller label counts (50, 100, 200) are nested random draws from the 878 training frames (fixed seed), so they mix both cameras.

Note: the project's conventions (written after this split was chosen) reserve m3s1, m3s2 and m4s1 as an untouched check for the classical tracker. Here m4s1 was a test video and m3s1/m3s2 were training videos for a different model. I did no tuning on test errors: the settings were fixed before the first full run and every result below is from the last training step. A rerun with a different hold-out is cheap if the owner wants these videos kept completely clean.

**Crop.** The crop stands in for a cheap tracker. It is centred on the labelled animal centre (mean of the 4 points) plus a random offset of up to ±25 crop pixels in x and y, in training **and** in testing (fixed seed for the test set). Its side is 2× that video's median snout–tail length, resampled to 256×256. So the animal is always about 128 px long in the crop: about 1.1 original px per crop px on camera 1 and about 2.1 on camera 2. In the product the size would come from the tracker's blob size or the arena calibration. All errors below are converted back to **original image pixels**, and are also given as **% of that frame's snout–tail base distance**.

## 2. Published reference numbers

| Source | Setting | Error |
|---|---|---|
| Mathis et al. 2018, *Nature Neuroscience* 21:1281 (preprint arXiv 1804.03142, Methods and section II.1) | "1 080 random, distinct frames" of 7 mice, the same 4 points; ResNet-50, **50% of frames for training, random split by frame**, 3 splits | test 3.09 ± 0.04 px (ResNet-101: 2.90 ± 0.09) (**published**) |
| same | human labeller re-labelling the same frames a month later | 2.69 ± 0.1 px (**published**) |
| same | 10% of frames for training (~100 frames) | "less than 5 pixels" average (**published**, figure only) |
| same | 80% training split | snout and tail base at human level; no number in the text (**published**) |
| DeepLabCut Colab open-field demo (deeplabcut.github.io, `COLAB_DEMO_mouse_openfield`) | demo subset of this dataset, 95% training split (`trainset95` in its paths) | "~3 pixels" after about 100 epochs (**published**, informal) |

How DeepLabCut computes it: the paper calls the measure "RMSE", but it is the Euclidean distance between predicted and human label, averaged over body parts and test images. That is my **mean Euclidean error** below, not my RMSE column. The paper does not say whether a likelihood cutoff was applied to this dataset. I compare against **3.09 px** (ResNet-50, 50% split), so the 1.5× bar is **4.6 px**.

**Our test is harder.** DeepLabCut split by random frames: neighbouring frames of the same mouse and session fall in both training and test. Ours holds out whole mice, and includes an always-offset crop. The published 1,080 frames versus our 1,066 suggests the public copy dropped 14 frames; I did not check this further.

## 3. The model

Top-down heatmap network, written from scratch in plain PyTorch (`eval/spikes/pose_feasibility/common.py`). Backbone: **CSPNeXt-s**, the backbone of RTMPose-s (architecture from the RTMDet and RTMPose papers; layer layout matched to the Apache-2.0 MMDetection/MMPose design so that published weights load). Decoder: a light feature pyramid (64 channels, depthwise-separable convolutions) from strides 32→4. Output: 4 heatmaps of 64×64. Greyscale input. 4.46 M parameters, 17.9 MB ONNX file.

**Why heatmaps and not SimCC.** A heatmap is translation-equivariant, and the crop is deliberately off-centre by up to ±25 px. SimCC's fully connected layers have to learn every position separately, which needs more labels; heatmaps are also what DeepLabCut and SLEAP use with ~100 labels. Sub-pixel decoding: take the peak, then make a second-order Taylor step on the log-heatmap per axis (the DARK idea, Zhang et al. CVPR 2020). It recovers a perfect Gaussian label to 0.003 px on average (measured round trip).

**Training.** Gaussian targets (σ = 2 heatmap cells = 8 crop px), mean-squared error, AdamW, cosine learning rate (2×10⁻³ from scratch, 1×10⁻³ pretrained), batch 16. Augmentation: rotation ±180° (top view), scale 0.8–1.25, brightness ±30, contrast 0.7–1.3, mirror flip with the ears swapped, plus the ±25 px crop offset. Standard runs: 2,000 steps. Comparison:
- **A, from scratch:** random initial weights.
- **B, pretrained:** the same network, with backbone weights `cspnext_s.pt` from Hugging Face `DeepLabCut/DeepLabCut-Backbones`. The RGB first layer is summed to one grey channel. All backbone weights loaded, none missing.

No code was copied from DeepLabCut, DeepLabCut-live or sleap-nn.

## 4. Results (all measured)

### 4.1 Test error on the two held-out mice, all 878 training frames, GPU-trained, 2,000 steps

Mean Euclidean error / RMSE in original pixels; mean as % of snout–tail base distance.

| Point | A from scratch | B pretrained | A from scratch, 6,000 steps |
|---|---|---|---|
| snout | 3.78 / 6.32 px (2.06%) | 3.92 / 6.12 px (2.17%) | 3.31 / 4.80 px (1.84%) |
| left ear | 3.23 / 4.48 (1.69%) | 2.70 / 3.73 (1.53%) | 2.60 / 3.68 (1.40%) |
| right ear | 3.41 / 4.61 (1.86%) | 2.86 / 4.01 (1.60%) | 3.32 / 4.72 (1.76%) |
| tail base | 2.85 / 3.60 (1.57%) | 3.26 / 4.32 (1.72%) | 2.68 / 3.36 (1.52%) |
| **all** | **3.32 / 4.86 (1.80%)** | **3.19 / 4.64 (1.76%)** | **2.98 / 4.19 (1.63%)** |
| mouse m4 (camera 1, 640×480) | 1.87 / 2.67 (1.57%) | 1.91 / 2.77 (1.61%) | 1.75 / 2.57 (1.48%) |
| mouse m8 (camera 2, close-up) | 5.66 / 7.08 (2.16%) | 5.25 / 6.62 (1.99%) | 4.96 / 5.93 (1.88%) |

In pixels, the close-up camera's error is about 3× larger because the mouse is 2.3× bigger in the image. As a share of body length the two cameras are similar (1.5–2.2%). The RMSE is noticeably above the mean, which means a few large misses (mostly the snout). I did not look at which frames they were.

### 4.2 Error versus number of training labels (GPU, 2,000 steps, mean px / RMSE px / % body)

| Labels | A from scratch | B pretrained |
|---|---|---|
| 50 | 3.56 / 5.27 / 1.94% | 3.42 / 4.94 / 1.88% |
| 100 | 3.40 / 4.97 / 1.85% | 3.33 / 4.86 / 1.84% |
| 200 | 3.12 / 4.38 / 1.72% | 3.23 / 4.60 / 1.79% |
| 878 (all) | 3.32 / 4.86 / 1.80% | 3.19 / 4.64 / 1.76% |

Every row is under the 4.6 px bar. More labels help only a little here, because all mice share two arenas, one strain and one lighting. Single runs with one seed: differences under about 0.2 px are within run-to-run noise (not measured, judged from the fluctuation of the training curves).

### 4.3 Training time

"Time to within 10%" = training wall-clock time (test evaluations excluded) until the test error first fell within 10% of that run's final error.

| Case | Device | Steps run | Time per step | Time to within 10% | Whole run | Final mean error |
|---|---|---|---|---|---|---|
| B pretrained, 100 labels | GPU | 2,000 | 0.047 s | **24 s** (500 steps) | 94 s | 3.33 px |
| B pretrained, 100 labels | **CPU only** | 700 | 0.55 s | **165 s = 2.7 min** (300 steps) | 383 s = 6.4 min | 3.66 px |
| A from scratch, 100 labels | GPU | 2,000 | 0.054 s | 54 s (1,000 steps) | 109 s | 3.40 px |
| A from scratch, 100 labels | **CPU only** | 900 | 0.57 s | **345 s = 5.7 min** (600 steps) | 516 s = 8.6 min | 3.99 px |
| B pretrained, all labels | GPU | 2,000 | 0.047 s | 33 s (700 steps) | 94 s | 3.19 px |
| A from scratch, all labels | GPU | 2,000 | 0.046 s | 51 s (1,100 steps) | 92 s | 3.32 px |

The CPU runs were shortened (700 and 900 steps instead of 2,000) to keep each under about 10 minutes. With a shorter learning-rate schedule the CPU runs end slightly worse than the 2,000-step GPU runs. **Not measured: CPU training with all labels.** The time per step does not depend on the number of labels, so 700–1,100 steps at 0.55 s would be roughly 6–10 min; that is an estimate, not a measurement. CPU training used PyTorch's default 10 threads and did data augmentation in the same process. The GPU runs were limited by that augmentation, not by the GPU (GPU utilisation was not recorded).

### 4.4 Inference with ONNX Runtime on the CPU (GPU hidden)

The network exported to ONNX (opset 17), input 1×1×256×256, batch 1. Median of 300 runs after 50 warm-up runs. The export and timing were done on an early, briefly trained checkpoint of the same network (test error 4.75 px), not on the final model B; speed and file size do not depend on the weights.

| Threads | Median time | 95th percentile | Frames per second |
|---|---|---|---|
| 1 | 19.2 ms | 37.5 ms | **52** |
| default (ONNX Runtime chooses) | 5.2 ms | 7.3 ms | **194** |

ONNX file: 17.9 MB. **ONNX matches PyTorch:** the largest heatmap difference over the 188 test crops was 4.5e-06, the largest decoded coordinate difference 0.0001 crop px, and the test error was identical to 0.001 px. The decoding step (numpy, outside the network) adds 0.21 ms per frame. These times do **not** include reading the video frame, cutting the crop, or the tracker.

## 5. Licences of pretrained weights

| Weights | Stated licence | What I found | Usable? |
|---|---|---|---|
| `DeepLabCut/DeepLabCut-Backbones` `cspnext_s.pt` (Hugging Face; used here) | Model card tagged **apache-2.0** | The card says the weights are "adapted from the CSPNeXt weights pre-trained on 7 public human pose estimation benchmarks" released with RTMPose. MMPose lists these 7 sets as AI Challenger, COCO, CrowdPose, MPII, sub-JHMDB, Halpe and PoseTrack18. MMPose's code is Apache-2.0, but its README gives no separate licence for weights, and several of those datasets carry their own (some research-only) terms. | Clear enough to **experiment with**. Before **bundling** them, ask a lawyer or get written confirmation from the publishers. |
| MMPose's CSPNeXt ImageNet weights | none stated for the weights | ImageNet's terms are non-commercial research | Not clearly open |
| torchvision ImageNet weights | torchvision code is BSD-3 | The docs say the weights "may have their own licenses or terms and conditions" and that it is the user's responsibility to check | Not clearly open; not used |

**Key finding: pretrained weights are not needed for this kind of data.** The from-scratch model matched the pretrained one at every label count. Pretraining mainly shortens training, by about 2× in steps.

## 6. What was NOT tested

- Other setups: different arenas, lighting, coat colours, side views, or a model trained on one lab's videos and used on another's. This data has one strain, two cameras and two arenas, so it is probably easy. **The general-model question in DESIGN section 12 is untouched.**
- A real tracker supplying the crop; frames where the animal is partly hidden; more than one animal.
- More than one seed per setting, so there is no spread estimate.
- CPU training with all labels; training on an Apple GPU; a smaller backbone (CSPNeXt-t) or a smaller input (e.g. 192×192), either of which would be faster.
- Full-video throughput (decode, crop and network together).
- DeepLabCut itself on our by-animal split. The dataset folders contain DeepLabCut prediction files, but I did not use them: their training split is unknown, and their side files are pickles, which I do not load from untrusted data.

## 7. Recommendation for the product design

- **Architecture:** keep the plan. Use a CSPNeXt-s backbone with a light pyramid decoder, a 64×64 heatmap at stride 4, and Taylor (DARK-style) sub-pixel decoding, with a 256×256 greyscale input. Size the crop to the animal: 2× the body length, from the tracker or calibration. The model must be trained with crop offsets as large as the tracker's real error.
- **Pretrained weights:** not required. Ship training from scratch as the default. Offer the Apache-tagged CSPNeXt start only after its licence is confirmed for redistribution. Even then it is only a speed-up (about 2× fewer steps).
- **Targets to write into DESIGN sections 11 and 12** (replacing the unverified ones):
  - Inference: ≥ 30 frames/s on one CPU thread for the network alone. Measured: 52 on 1 thread, 194 on default threads.
  - Training from 100 labels without a GPU: **under 10 minutes** to a usable model. Measured: 2.7 min pretrained, 5.7 min from scratch to within 10% of final. Run 2,000 steps by default: about 18 min CPU, under 2 min GPU. Show progress and allow early stopping.
  - Accuracy: fine-tuned error within 1.5× of DeepLabCut's published error, measured on **held-out animals**. Measured: 0.96–1.18× (3.0–3.7 px vs 3.09 px). Also report it as % of body length (about 2%) so that different cameras can be compared.
- **Keep the general-model bar open:** this test cannot answer it.

## How to rerun

Scripts are in `eval/spikes/pose_feasibility/`: `common.py` (data, crop, model, decoding), `describe_data.py`, `train.py` (one run; writes a JSON with the curve and per-point and per-video errors), `export_bench.py` (ONNX export, parity check, timing), and `run_all.sh [gpu|cpu|bench|all]`. Set them up as follows:
1. Create a separate environment outside the repository: `uv venv`, then `uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128` and `onnx onnxruntime onnxscript numpy opencv-python-headless`.
2. Put `cspnext_s.pt` from Hugging Face `DeepLabCut/DeepLabCut-Backbones` in `<scratch>/weights_dl/`.
3. Set `POSE_SPIKE_SCRATCH` to that folder.

Outputs (results JSON, checkpoints, ONNX file) go to the scratch folder, not the repository.


---
*Editor's note (main session, 2026-11-13): the experiment's author was interrupted before filling in the figures for CPU inference speed and for the from-scratch CPU training run. They were filled in afterwards from the experiment's own result files (`bench.json`, `scratch_100_cpu.log`), and the description of which checkpoint was timed was corrected. No number in this report was produced by anyone other than the experiment's scripts.*
