# Stack, licences, datasets (research record, 2026-11-12)

Versions and licences were checked against PyPI / GitHub on this date unless marked [M] (memory). "Measured" = on the reference laptop (i5-13450HX, 16 GB, Windows 11).

## Interface
- PySide6 6.12.0: LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only.
- Qt Multimedia is not frame-exact (QTBUG-140440, open). Do not use it on the analysis path.
- In use elsewhere: DeepLabCut 3.0.2 (PySide6 + napari), SLEAP 1.6.6 (PySide6), napari 0.10.0 (Qt + vispy), idtracker.ai 6.0.14 (PyQt6), SimBA 5.6.1 (tkinter [M]).
- No benchmark of video scrubbing performance was found for any toolkit.
- SLEAP's help pages (docs.sleap.ai/latest/help/) say some videos are "not reliably seekable" and tell users to re-encode; SLEAP discussion #2034 reports the GUI frame differing from the frame other readers return.
- DeepLabCut GUI issues read by title: freezing (#3462), segfaults (#3165), napari labelling showing no frames (#2783), PySide6 install failure on Linux (#2838).

## Video
- OpenCV: issue #9053 (inexact `CAP_PROP_POS_FRAMES`) still open; errors up to 33 frames on variable-frame-rate files.
- PyAV 19.0.2: BSD-3 source; wheel 19–35 MB; bundles FFmpeg 9.x.
- **Measured from the wheel binary:** all libav* report `LGPL version 3 or later`; configure flags include `--enable-version3 --enable-libx264 --enable-libx265 --enable-libvpx --enable-libsvtav1 --enable-libdav1d --enable-nvenc --enable-nvdec --enable-amf --enable-libvpl --enable-mediafoundation`, **no `--enable-gpl`**. Encoders present on Windows: `libx264, libx265, h264_nvenc, h264_qsv, h264_mf, h264_amf, libvpx-vp9, libsvtav1, mjpeg, mpeg4`. PyAV issue #2270 discusses the licence; the maintainer describes the wheels as LGPL-with-commercial-exception OR GPL. We treat the bundled x264/x265 as GPL code and do not call them.
- decord: dead (last release 2021, no arm64 wheels). torchcodec 0.17: needs torch and external FFmpeg.
- Frame-exact strategy: demux once, store (pts, dts, keyframe) per frame; to fetch frame *i*, seek to the preceding keyframe and decode forward to the matching PTS; batch analysis decodes sequentially and never seeks.
- **Measured** on `YMaze_MIR369` (1280×720 H.264, 14,442 frames): timestamp index 378 ms; decode to grey ≈ 900 fps; exact seek mean 27 ms, 28/30 exact in a throwaway script (to be made 30/30); keyframe every 30 frames.
- Writing H.264: OpenH264 patent cover applies only to Cisco's own binary; OS encoders (Media Foundation, VideoToolbox) avoid x264; VP9/AV1 are royalty-free [M].

## Neural runtimes
| Runtime | Version | Licence | Download |
|---|---|---|---|
| ONNX Runtime | 1.31.1 | MIT | 14–23 MB |
| OpenVINO | 2026.4.1 | Apache-2.0 | not checked |
| PyTorch | 2.15.0 | BSD-style | 121 MB Windows, 132 MB macOS arm64, 514 MB Linux; CUDA stack multi-GB |

CPU fine-tuning "in minutes" is unverified; plausible only with cached backbone features and a small head. Prototype before promising.

## Models
- RTMPose / RTMDet: Apache-2.0 code; MMPose last release v1.3.0 (Jan 2024), 309 open issues → implement the model ourselves. rtmlib (Apache-2.0) runs them with ONNX Runtime only; weight terms follow the training dataset.
- Ultralytics YOLO: AGPL-3.0 or paid → excluded.
- Assisted labelling candidates: SAM 2.1 (Apache-2.0 code and checkpoints), EdgeTAM (Apache-2.0), MobileSAM (Apache-2.0, ~3 s per image on a Mac i5 CPU). SAM 3 and DINOv3 have custom licences → excluded. DINOv2 Apache-2.0 [M].

## Packaging
- PyInstaller 6.22.3 (GPL with an exception allowing any app licence); Briefcase 0.4.7 (BSD-3; MSI, notarisation built in); PyApp (MIT/Apache).
- What others do: napari — signed .exe/.pkg/.sh; SLEAP — `uv tool install`; DeepLabCut, Cellpose — pip; ilastik, QuPath — native installers, QuPath explicitly unsigned with documented workarounds.
- Signing: SignPath Foundation free for open source (Windows); Azure Artifact Signing US$9.99/month; Apple US$99/year [M] with a waiver for educational institutions in eligible countries (check current terms).

## Data formats
- `movement` 0.18.0 (BSD-3): loads/saves DLC .h5/.csv, SLEAP .h5/.slp, LightningPose .csv, NWB (ndx-pose), VIA-tracks; native netCDF via xarray. Our per-video file follows its schema.
- ndx-pose 0.4.0 (BSD-3): PoseEstimationSeries with confidence, skeletons, training types; one subject per file.
- keypoint-MoSeq reads deeplabcut, sleap, anipose, nwb, facemap, freipose, DANNCE; its licence is academic-only → export to it, do not bundle. B-SOiD, VAME take DLC-style csv/h5 [M].

## Licence compatibility for a BSD-3 app
- Fine: PySide6 (LGPL, dynamically linked), OpenCV (Apache-2.0), NumPy/SciPy (BSD), ONNX Runtime (MIT), PyTorch (BSD), importing DeepLabCut as an unmodified library (LGPL).
- Not allowed: copying code from ezTrack, idtracker.ai, BehaviorDEPOT, DLCAnalyzer, Pathfinder, DBscorer (GPL-3), TRex, DeepLabCut-live (AGPL-3), sleap-nn (treat as GPL), SimBA (academic-only); Ultralytics; bundling SuperAnimal, DINOv3, SAM 3, keypoint-MoSeq.

## Public datasets for evaluation
| Dataset | Where | Size | Licence | Ground truth |
|---|---|---|---|---|
| DLC OpenField | zenodo.org/records/4008504 | 227 MB | CC-BY 4.0 | 1,066 frames, 4 keypoints, 7 mice |
| Sturman 2020 videos | zenodo.org/records/3608658 | 2.5 GB | CC-BY 4.0 | 24 EPM, 29 FST, 20 OFT videos |
| Sturman labels | github.com/ETHZ-INS/DLCAnalyzer `data/*/Labels` | 1 MB | GPL-3 repo (used for evaluation only, never copied into the product) | Downloaded 2026-11-16 to `eval/data/sturman_labels/`. FST: floating bouts, 4 raters, 10 videos. OFT: supported/unsupported rearing, grooming, jumping, 3 raters, 20 videos (no human centre time or distance). EPM: head dips, stretches, rearing, grooming, 3 raters, 5 videos. |
| Sturman DeepLabCut tracking | github.com/ETHZ-INS/DLCAnalyzer `data/OFT|EPM/Output_DLC` | 733 MB | GPL-3 repo (CSV data read for evaluation only, never copied into the product) | Downloaded 2026-11-16 with the owner's yes to `eval/data/sturman_dlc/` (20 open-field files matching the labelled videos, 24 plus-maze files). Per frame: arena points (open-field corners; plus-maze arm ends and centre-square corners) and 13 body points with likelihoods. The open-field files have 6 rows more than their videos have frames; the shift that fits best is 0 or 1 frame. EPM_15 is a 38-s video. |
| CalMS21 | data.caltech.edu/records/s0vdx-0k302 | 109.8 GB (videos 28.3 GB) | CC-BY 4.0 | > 1M frames of mouse-pair poses + behaviour labels. Design reviewer's recollection (unverified): black vs white mice, poses machine-generated — so not a same-coat identity test and not human pose labels. Verify before use. |
| MABe22 | data.caltech.edu/records/20186 | 13.4 GB | "other", unspecified | mouse triplets; internal use only |
| maDLC tri-mouse | zenodo.org/records/5851157, /8437103 | 36 MB | Zenodo CC-BY 4.0 vs benchmark site CC BY-NC 4.0 (conflict) | 161 frames, 12 keypoints, 3 mice |
| TopViewMouse-5K | zenodo.org/records/10618947 | 1.4 GB | academic non-commercial | internal evaluation only; never train shipped weights on it (superseded 2026-11-25 for internal use: see `docs/notes/licence-boundaries.md`) |

Not found: any open Y-maze or tail-suspension videos with manual scoring.
