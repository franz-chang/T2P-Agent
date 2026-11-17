#!/usr/bin/env bash
# Continue the Qwen3.5-4B experiment after its independently launched SFT.
# Usage: bash scripts/continue_qwen35_4b_pipeline.sh <sft-pid-file>
set -euo pipefail

repo="/home/staff_xiaobo_jin/xbjin_data/T2P-Agent"
artifacts="/data/modelscope_staff_xiaobo_jin/T2P-Agent/pilots"
model="/data/modelscope_staff_xiaobo_jin/T2P-Agent/Qwen3.5-4B"
python="/home/staff_xiaobo_jin/anaconda3/envs/spatialstack-qwen25/bin/python"
sft="$artifacts/student_qwen35_4b_sft_2000"
opd="$artifacts/student_qwen35_4b_opd_2000"
grpo="$artifacts/student_qwen35_4b_grpo_2000"
pid_file="$1"
test -n "$pid_file"

echo "pipeline_waiting_for_sft pid_file=$pid_file"
while [[ -f "$pid_file" ]] && kill -0 "$(cat "$pid_file")" 2>/dev/null; do
  sleep 60
done
test -f "$sft/training_manifest.json"
echo "stage=sft_complete"

rollout_prefix="$artifacts/qwen35_4b_opd_rollouts"
for shard in 0 1; do
  CUDA_VISIBLE_DEVICES=$([[ "$shard" == 0 ]] && echo 0 || echo 5) PYTHONUNBUFFERED=1 \
    "$python" "$repo/scripts/generate_student_rollouts.py" \
      --replay "$artifacts/pilot2000_replay.jsonl" --model-path "$model" --adapter "$sft" \
      --output-prefix "$rollout_prefix" --shard "$shard" --shards 2 \
      > "$artifacts/logs/qwen35_4b_opd_rollout_shard$shard.log" 2>&1 &
done
wait
echo "stage=opd_rollout_complete"

feedback_prefix="$artifacts/qwen35_4b_opd_feedback"
for shard in 0 1; do
  PYTHONUNBUFFERED=1 "$python" "$repo/scripts/collect_opd_feedback.py" \
    --rollouts "$rollout_prefix"_shard0.jsonl "$rollout_prefix"_shard1.jsonl \
    --output-prefix "$feedback_prefix" --shard "$shard" --shards 2 --workers 8 \
    > "$artifacts/logs/qwen35_4b_opd_feedback_shard$shard.log" 2>&1 &
done
wait
echo "stage=opd_feedback_complete"

CUDA_VISIBLE_DEVICES=0,5 PYTHONUNBUFFERED=1 "$python" -m torch.distributed.run --standalone \
  --nproc_per_node=2 --master_port=29648 "$repo/scripts/train_opd.py" \
  --model-path "$model" --feedback "$feedback_prefix"_shard0.jsonl "$feedback_prefix"_shard1.jsonl \
  --init-adapter "$sft" --output "$opd" --epochs 3 --batch-size 1 --gradient-accumulation-steps 8 \
  > "$artifacts/logs/qwen35_4b_opd_train.log" 2>&1
echo "stage=opd_train_complete"

grpo_prefix="qwen35_4b_grpo_rollouts"
for shard in 0 1; do
  CUDA_VISIBLE_DEVICES=$([[ "$shard" == 0 ]] && echo 0 || echo 5) PYTHONUNBUFFERED=1 \
    "$python" "$repo/scripts/run_grpo.py" rollout \
      --feedback "$feedback_prefix"_shard0.jsonl "$feedback_prefix"_shard1.jsonl \
      --adapter "$opd" --artifact-dir "$artifacts" --output-prefix "$grpo_prefix" --model-path "$model" \
      --shard "$shard" --shards 2 > "$artifacts/logs/qwen35_4b_grpo_rollout_shard$shard.log" 2>&1 &
done
wait
echo "stage=grpo_rollout_complete"

CUDA_VISIBLE_DEVICES=0,5 PYTHONUNBUFFERED=1 "$python" -m torch.distributed.run --standalone \
  --nproc_per_node=2 --master_port=29649 "$repo/scripts/run_grpo.py" train \
  --rollouts "$artifacts/$grpo_prefix"_shard0.jsonl "$artifacts/$grpo_prefix"_shard1.jsonl \
  --init-adapter "$opd" --output "$grpo" --model-path "$model" --epochs 1 --batch-size 1 \
  --gradient-accumulation-steps 4 > "$artifacts/logs/qwen35_4b_grpo_train.log" 2>&1
echo "stage=grpo_train_complete"
