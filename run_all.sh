#!/bin/bash
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python
echo "===== baseline ====="; $PY src/baseline.py
echo; echo "===== label check ====="; $PY src/label_check.py
echo; echo "===== regime A ====="; $PY src/train.py
echo; echo "===== regime B ====="; $PY src/regime_b.py
echo; echo "===== analysis ====="; $PY src/analyze.py
echo; echo "ALL DONE"
