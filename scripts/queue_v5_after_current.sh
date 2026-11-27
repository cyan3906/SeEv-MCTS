#!/usr/bin/env bash
set -u

current_scheduler_pid="$1"
project_root="/home/jncsnlp4/SSD2/ZJJ/VReST"
python_exec="/home/jncsnlp4/anaconda3/envs/rstar_zjj/bin/python"

echo "waiting for current GPU1 scheduler pid=${current_scheduler_pid} to finish $(date -Is)"
while kill -0 "${current_scheduler_pid}" 2>/dev/null; do
  sleep 30
done

echo "current GPU1 scheduler finished; starting v5 queue $(date -Is)"
cd "${project_root}"
exec "${python_exec}" scripts/gpu_queue.py \
  --task-set mctsv8_vpw_v5_rollout2 \
  --gpu-index 1 \
  --max-memory-used-mb 1024 \
  --max-utilization 10 \
  --poll-seconds 30
