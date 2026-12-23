#!/bin/bash
# Resume the experiments from regime A. The configurations already recorded are skipped, and
# the results of baseline.py and label_check.py are in the repository.
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python
echo "===== regime A (resuming) ====="; $PY -u src/train.py
echo; echo "===== regime B ====="; $PY -u src/regime_b.py
echo; echo "===== google device ====="; $PY -u src/google_eval.py
echo; echo "===== analysis ====="; $PY -u src/analyze.py
echo; echo "ALL DONE"
