#!/usr/bin/env bash
# Reruns the whole pose feasibility spike. Usage: bash run_all.sh [gpu|cpu|bench|all]
# Needs the scratch environment described in docs/research/feasibility-pose.md
# (POSE_SPIKE_SCRATCH points to it; it holds .venv, weights_dl/cspnext_s.pt, results/, ckpt/).
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
S="${POSE_SPIKE_SCRATCH:-~/AppData/Local/Temp/claude/eb38471e93522dea/8f2a3541-ed9c-41f7-b52e-522b34113773/scratchpad/pose_spike}"
PY="$S/.venv/Scripts/python.exe -I"
cd "$S"
what="${1:-all}"
if [[ $what == gpu || $what == all ]]; then
  $PY "$HERE/describe_data.py" > results/describe.txt
  for m in pretrained scratch; do
    for n in 50 100 200 0; do
      $PY "$HERE/train.py" --model $m --labels $n --device cuda --iters 2000 --eval-every 100 --tag "${m}_${n}_gpu" | tail -1
    done
  done
  $PY "$HERE/train.py" --model scratch --labels 0 --device cuda --iters 6000 --eval-every 250 --tag scratch_0_gpu_long | tail -1
fi
if [[ $what == cpu || $what == all ]]; then
  # GPU hidden; nothing else should be running during these
  # step counts shortened to keep each CPU run under ~10 min (as reported)
  CUDA_VISIBLE_DEVICES="" $PY "$HERE/train.py" --model pretrained --labels 100 --device cpu --iters 700 --eval-every 100 --tag pretrained_100_cpu | tail -1
  CUDA_VISIBLE_DEVICES="" $PY "$HERE/train.py" --model scratch --labels 100 --device cpu --iters 900 --eval-every 100 --tag scratch_100_cpu | tail -1
fi
if [[ $what == bench || $what == all ]]; then
  CUDA_VISIBLE_DEVICES="" $PY "$HERE/export_bench.py" --ckpt ckpt/pretrained_0_gpu.pt
fi
