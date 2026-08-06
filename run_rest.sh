#!/bin/bash
# Resume the sweep. Gates 1 and 2 already passed and their results are committed, so this
# picks up at regime A, which skips configurations already recorded.
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python
echo "===== regime A (resuming) ====="; $PY -u src/train.py
echo; echo "===== regime B ====="; $PY -u src/regime_b.py
echo; echo "===== google device ====="; $PY -u src/google_eval.py
echo; echo "===== analysis ====="; $PY -u src/analyze.py
echo; echo "ALL DONE"
