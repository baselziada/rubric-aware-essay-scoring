#!/usr/bin/env bash
# Usage: bash run.sh pilot 20      (technical pilot on training essays)
#        bash run.sh test 600      (main experiment)
# Uses every visible GPU, one process per GPU.
set -euo pipefail
cd "$(dirname "$0")"
SPLIT=$1; LIMIT=$2; PY=${PYTHON:-python3}
"$PY" src/prepare_data.py
GPUS=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
mkdir -p results logs
export OMP_NUM_THREADS=1
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv | tee "logs/${SPLIT}_gpu.txt"
"$PY" -m pip freeze > "logs/${SPLIT}_packages.txt" 2>/dev/null || uv pip freeze --python "$PY" > "logs/${SPLIT}_packages.txt"
PIDS=()
for ((g = 0; g < GPUS; g++)); do
  CUDA_VISIBLE_DEVICES=$g "$PY" src/score.py --split "$SPLIT" --limit "$LIMIT" --shard "$g" --num-shards "$GPUS" \
    > "logs/${SPLIT}_gpu$g.log" 2>&1 &
  PIDS+=($!)
done
# Show progress once a minute while the scoring processes run.
while kill -0 "${PIDS[@]}" 2>/dev/null; do sleep 60; wc -l results/"${SPLIT}"_shard*.jsonl 2>/dev/null | tail -n 1 || true; done &
WATCH=$!
STATUS=0
for pid in "${PIDS[@]}"; do wait "$pid" || STATUS=1; done
kill "$WATCH" 2>/dev/null || true
tail -n 8 logs/"${SPLIT}"_gpu[0-9].log
[ "$STATUS" -eq 0 ] || { echo "A scoring process failed; see logs/"; exit 1; }
if [ "$SPLIT" = pilot ]; then "$PY" src/pilot_report.py; fi
if [ "$SPLIT" = test ]; then "$PY" src/analyse.py --size "$LIMIT"; fi
