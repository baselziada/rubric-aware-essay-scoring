#!/usr/bin/env bash
# Regenerates every number, table and figure from the saved model outputs. No GPU needed.
# To regenerate the model outputs as well, first run: bash run.sh test 600
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
"$PY" src/prepare_data.py
"$PY" src/analyse.py --size 600 > /dev/null
"$PY" src/errors.py --size 600 > /dev/null
"$PY" src/figures.py
ls -l results
