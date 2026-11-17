#!/usr/bin/env bash
set -Eeuo pipefail

REPO=/home/staff_xiaobo_jin/xbjin_data/T2P-Agent
BASE=/data/modelscope_staff_xiaobo_jin/T2P-Agent
PYTHON=/home/staff_xiaobo_jin/anaconda3/envs/spatialstack-qwen25/bin/python
TORCHRUN=/home/staff_xiaobo_jin/anaconda3/envs/spatialstack-qwen25/bin/torchrun
SFT_PID=${1:?usage: $0 <sft-pid> [existing-run-id]}
SFT="$BASE/artifacts/student_qwen35_sft_20k"
REPLAY="$BASE/pilots/replay_20k.jsonl"
MODEL="$BASE/Qwen3.5-2B"
ARTIFACTS="$BASE/pilots"
RUNS="$ARTIFACTS/runs"
RUN_ID="${2:-student20k_$(date +%Y%m%d_%H%M%S)}"
RUN_DIR="$RUNS/$RUN_ID"
LOCK="$RUNS/student20k_pipeline.lock"
STAGE="INIT"

mkdir -p "$RUNS"
if ! mkdir "$LOCK" 2>/dev/null; then
  printf 'another 20K pipeline is already running: %s\n' "$LOCK" >&2
  exit 2
fi
cleanup() { rmdir "$LOCK" 2>/dev/null || true; }
trap cleanup EXIT
on_error() {
  rc=$?
  printf 'FAILED stage=%s rc=%s time=%s\n' "$STAGE" "$rc" "$(date --iso-8601=seconds)" | tee -a "$RUN_DIR/pipeline.log" >&2
  printf '%s\n' "$rc" > "$RUN_DIR/${STAGE}.FAILED"
  exit "$rc"
}
trap on_error ERR

mkdir -p "$RUN_DIR"
exec > >(tee -a "$RUN_DIR/pipeline.log") 2>&1
printf 'RUN_ID=%s\nSFT_PID=%s\nSFT=%s\nREPLAY=%s\nMODEL=%s\n' "$RUN_ID" "$SFT_PID" "$SFT" "$REPLAY" "$MODEL"

stage_start() {
  STAGE="$1"
  printf 'stage=%s status=STARTED time=%s\n' "$STAGE" "$(date --iso-8601=seconds)"
  printf '%s\n' "$(date --iso-8601=seconds)" > "$RUN_DIR/${STAGE}.STARTED"
}
stage_done() {
  printf 'stage=%s status=DONE time=%s\n' "$STAGE" "$(date --iso-8601=seconds)"
  printf '%s\n' "$(date --iso-8601=seconds)" > "$RUN_DIR/${STAGE}.DONE"
}
require_file() { test -s "$1" || { printf 'missing_or_empty=%s\n' "$1" >&2; return 1; }; }
require_jsonl() { require_file "$1"; test "$(wc -l < "$1")" -gt 0; }

stage_start WAITING_FOR_SFT
while kill -0 "$SFT_PID" 2>/dev/null || pgrep -f '[t]rain_student.py.*replay_20k' >/dev/null 2>&1; do
  printf 'waiting_for_sft pid=%s time=%s\n' "$SFT_PID" "$(date --iso-8601=seconds)"
  sleep 60
done
printf 'sft_processes_stopped time=%s\n' "$(date --iso-8601=seconds)"

stage_start SFT_PREFLIGHT
require_file "$REPLAY"
require_file "$SFT/training_manifest.json"
require_file "$SFT/adapter_config.json"
find "$SFT" -maxdepth 1 -type f \( -name 'adapter_model.safetensors' -o -name 'adapter_model.bin' \) -size +0c -print -quit | grep -q .
find "$SFT" -maxdepth 1 -type f \( -name 'tokenizer.json' -o -name 'tokenizer_config.json' \) -size +0c -print -quit | grep -q .
SFT_SNAPSHOT_1=$(find "$SFT" -maxdepth 1 -type f -printf '%f:%s\n' | sort | sha256sum)
sleep 30
SFT_SNAPSHOT_2=$(find "$SFT" -maxdepth 1 -type f -printf '%f:%s\n' | sort | sha256sum)
test "$SFT_SNAPSHOT_1" = "$SFT_SNAPSHOT_2"
if nvidia-smi --query-compute-apps=pid,index --format=csv,noheader 2>/dev/null | awk -F, '$2+0 >= 1 && $2+0 <= 5 {found=1} END {exit found ? 0 : 1}'; then
  printf 'gpu_1_5_still_busy\n' >&2
  exit 1
fi
stage_done

OPD_ROLLOUT_PREFIX="$RUN_DIR/opd_rollouts"
FEEDBACK_PREFIX="$RUN_DIR/opd_feedback"
OPD="$ARTIFACTS/student_qwen35_opd_20k"
GRPO_ROLLOUT_ARTIFACT_DIR="$RUN_DIR/grpo_artifacts"
GRPO="$ARTIFACTS/student_qwen35_grpo_20k"

stage_start OPD_ROLLOUT
pids=()
ROLLOUT_GPUS=(1 2 3 4 5)
for shard in "${!ROLLOUT_GPUS[@]}"; do
  gpu="${ROLLOUT_GPUS[$shard]}"
  CUDA_VISIBLE_DEVICES="$gpu" PYTHONUNBUFFERED=1 "$PYTHON" "$REPO/scripts/generate_student_rollouts.py" \
    --replay "$REPLAY" --model-path "$MODEL" --adapter "$SFT" \
    --output-prefix "$OPD_ROLLOUT_PREFIX" --shard "$shard" --shards "${#ROLLOUT_GPUS[@]}" --max-new-tokens 512 \
    > "$RUN_DIR/opd_rollout_shard${shard}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
for shard in "${!ROLLOUT_GPUS[@]}"; do require_jsonl "${OPD_ROLLOUT_PREFIX}_shard${shard}.jsonl"; done
stage_done

stage_start OPD_FEEDBACK
pids=()
for shard in "${!ROLLOUT_GPUS[@]}"; do
  PYTHONUNBUFFERED=1 "$PYTHON" "$REPO/scripts/collect_opd_feedback.py" \
    --rollouts "${OPD_ROLLOUT_PREFIX}_shard0.jsonl" "${OPD_ROLLOUT_PREFIX}_shard1.jsonl" "${OPD_ROLLOUT_PREFIX}_shard2.jsonl" "${OPD_ROLLOUT_PREFIX}_shard3.jsonl" "${OPD_ROLLOUT_PREFIX}_shard4.jsonl" \
    --output-prefix "$FEEDBACK_PREFIX" --shard "$shard" --shards "${#ROLLOUT_GPUS[@]}" --workers 8 \
    > "$RUN_DIR/opd_feedback_shard${shard}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
for shard in "${!ROLLOUT_GPUS[@]}"; do require_jsonl "${FEEDBACK_PREFIX}_shard${shard}.jsonl"; done
stage_done

stage_start OPD_TRAIN
CUDA_VISIBLE_DEVICES=1,2,3,4,5 PYTHONUNBUFFERED=1 "$TORCHRUN" --standalone --nproc_per_node=5 --master_port=29660 \
  "$REPO/scripts/train_opd.py" --model-path "$MODEL" \
  --feedback "${FEEDBACK_PREFIX}_shard0.jsonl" "${FEEDBACK_PREFIX}_shard1.jsonl" "${FEEDBACK_PREFIX}_shard2.jsonl" "${FEEDBACK_PREFIX}_shard3.jsonl" "${FEEDBACK_PREFIX}_shard4.jsonl" \
  --init-adapter "$SFT" --output "$OPD" --epochs 1 --batch-size 1 --gradient-accumulation-steps 8 \
  > "$RUN_DIR/opd_train.log" 2>&1
require_file "$OPD/opd_manifest.json"
require_file "$OPD/training_manifest.json"
require_file "$OPD/adapter_config.json"
find "$OPD" -maxdepth 1 -type f \( -name 'adapter_model.safetensors' -o -name 'adapter_model.bin' \) -size +0c -print -quit | grep -q .
stage_done

stage_start GRPO_ROLLOUT
mkdir -p "$GRPO_ROLLOUT_ARTIFACT_DIR"
pids=()
for shard in "${!ROLLOUT_GPUS[@]}"; do
  gpu="${ROLLOUT_GPUS[$shard]}"
  CUDA_VISIBLE_DEVICES="$gpu" PYTHONUNBUFFERED=1 "$PYTHON" "$REPO/scripts/run_grpo.py" rollout \
    --feedback "${FEEDBACK_PREFIX}_shard0.jsonl" "${FEEDBACK_PREFIX}_shard1.jsonl" "${FEEDBACK_PREFIX}_shard2.jsonl" "${FEEDBACK_PREFIX}_shard3.jsonl" "${FEEDBACK_PREFIX}_shard4.jsonl" \
    --adapter "$OPD" --artifact-dir "$GRPO_ROLLOUT_ARTIFACT_DIR" --output-prefix grpo_rollouts \
    --model-path "$MODEL" --shard "$shard" --shards "${#ROLLOUT_GPUS[@]}" --group-size 4 --max-new-tokens 512 \
    > "$RUN_DIR/grpo_rollout_shard${shard}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
for shard in "${!ROLLOUT_GPUS[@]}"; do require_jsonl "$GRPO_ROLLOUT_ARTIFACT_DIR/grpo_rollouts_shard${shard}.jsonl"; done
stage_done

stage_start GRPO_TRAIN
CUDA_VISIBLE_DEVICES=1,2,3,4,5 PYTHONUNBUFFERED=1 "$TORCHRUN" --standalone --nproc_per_node=5 --master_port=29661 \
  "$REPO/scripts/run_grpo.py" train \
  --rollouts "$GRPO_ROLLOUT_ARTIFACT_DIR/grpo_rollouts_shard0.jsonl" "$GRPO_ROLLOUT_ARTIFACT_DIR/grpo_rollouts_shard1.jsonl" "$GRPO_ROLLOUT_ARTIFACT_DIR/grpo_rollouts_shard2.jsonl" "$GRPO_ROLLOUT_ARTIFACT_DIR/grpo_rollouts_shard3.jsonl" "$GRPO_ROLLOUT_ARTIFACT_DIR/grpo_rollouts_shard4.jsonl" \
  --init-adapter "$OPD" --output "$GRPO" --model-path "$MODEL" --epochs 1 \
  --learning-rate 1e-5 --batch-size 1 --gradient-accumulation-steps 4 \
  > "$RUN_DIR/grpo_train.log" 2>&1
require_file "$GRPO/grpo_manifest.json"
require_file "$GRPO/adapter_config.json"
find "$GRPO" -maxdepth 1 -type f \( -name 'adapter_model.safetensors' -o -name 'adapter_model.bin' \) -size +0c -print -quit | grep -q .
stage_done

STAGE=COMPLETE
printf 'stage=COMPLETE status=DONE time=%s\n' "$(date --iso-8601=seconds)"
printf '%s\n' "$(date --iso-8601=seconds)" > "$RUN_DIR/COMPLETE"
