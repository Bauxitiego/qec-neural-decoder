#!/bin/bash
# Run after the main experiments, because both use the GPU.
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python
echo "===== waiting for run_rest.sh ====="
while pgrep -f run_rest.sh >/dev/null; do sleep 20; done
echo "===== budget probe ====="; $PY -u src/budget_probe.py
echo; echo "===== export results ====="; $PY -u src/export_results.py
echo; echo "AFTER-RUN DONE"
