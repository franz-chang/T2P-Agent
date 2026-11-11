#!/usr/bin/env bash
set -euo pipefail

REPO=/home/staff_xiaobo_jin/xbjin_data/T2P-Agent
BASE=/data/modelscope_staff_xiaobo_jin/T2P-Agent/pilots
PYTHON=/home/staff_xiaobo_jin/anaconda3/envs/spatialstack-qwen25/bin/python
TORCHRUN=/home/staff_xiaobo_jin/anaconda3/envs/spatialstack-qwen25/bin/torchrun

while true; do
  active=0
  for shard in 0 1 2 3 4 5; do
    pid_file=/tmp/t2p_grpo_rollout_v2_${shard}.pid
    if [[ -f "$pid_file" ]] && kill -0 "$(< "$pid_file")" 2>/dev/null; then
      active=1
    fi
  done
  [[ "$active" -eq 0 ]] && break
  sleep 60
done

ROLLS=()
for shard in 0 1 2 3 4 5; do
  ROLLS+=("$BASE/grpo_rollouts_v2_shard${shard}.jsonl")
done

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 "$TORCHRUN" --standalone --nproc_per_node=6 --master_port=29634 \
  "$REPO/scripts/run_grpo.py" train \
  --rollouts "${ROLLS[@]}" \
  --init-adapter "$BASE/student_qwen35_opd_2000_e3" \
  --output "$BASE/student_qwen35_grpo_2000" \
  --epochs 1 --batch-size 1 --gradient-accumulation-steps 4 \
  > /tmp/t2p_train_grpo.log 2>&1
