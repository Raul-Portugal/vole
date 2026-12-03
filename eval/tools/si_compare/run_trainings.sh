#!/bin/sh
# Run the GPU jobs of the social-video comparison one after another (from the repository root).
# Each step skips what it has already made (models, outputs), so the queue can be run again after a stop.
# Stopping this shell on Windows does not stop the program it is running: stop that too.
SI="$1"
L=eval/out/si_compare
echo "vole $(date)"; uv run --extra train python eval/tools/si_compare/vole_run.py "$SI" > $L/vole.log 2>&1; echo "vole exit $?"
echo "dlc $(date)"; eval/envs/dlc/Scripts/python.exe eval/tools/si_compare/dlc_train.py "$SI" > $L/dlc_ma.log 2>&1; echo "dlc exit $?"
echo "sleap $(date)"; eval/envs/sleap/Scripts/python.exe eval/tools/si_compare/sleap_train.py "$SI" > $L/sleap.log 2>&1; echo "sleap exit $?"
echo "done $(date)"
