#!/usr/bin/env bash
# Qwen3.5-4B, 20K replay: SFT -> OPD rollout/teacher feedback/train ->
# GRPO rollout/retry/train.  Only GPU 0, 3 and 4 are ever selected.
# GPU 0 may share a small pre-existing app process; GPU 3 and 4 must be idle.
set -Eeuo pipefail

REPO=/home/staff_xiaobo_jin/xbjin_data/T2P-Agent
BASE=/data/modelscope_staff_xiaobo_jin/T2P-Agent
PYTHON=/home/staff_xiaobo_jin/anaconda3/envs/spatialstack-qwen25/bin/python
TORCHRUN=/home/staff_xiaobo_jin/anaconda3/envs/spatialstack-qwen25/bin/torchrun
MODEL="$BASE/Qwen3.5-4B"
REPLAY="$BASE/pilots/replay_20k.jsonl"
ARTIFACTS="$BASE/pilots"
SFT="$BASE/artifacts/student_qwen35_4b_sft_20k"
OPD="$ARTIFACTS/student_qwen35_4b_opd_20k"
GRPO="$ARTIFACTS/student_qwen35_4b_grpo_20k"
RUN_ID="${1:-qwen35_4b_20k_$(date +%Y%m%d_%H%M%S)}"
RUN_DIR="$ARTIFACTS/runs/$RUN_ID"
LOCK="$ARTIFACTS/runs/qwen35_4b_20k_pipeline.lock"
GPUS=(0 3 4)
STAGE=INIT

mkdir -p "$ARTIFACTS/runs" "$RUN_DIR"
if ! mkdir "$LOCK" 2>/dev/null; then
  echo "another 4B-20K pipeline is active: $LOCK" >&2
  exit 2
fi
cleanup() { rmdir "$LOCK" 2>/dev/null || true; }
trap cleanup EXIT
on_error() {
  local rc=$?
  printf 'stage=%s status=FAILED rc=%s time=%s\n' "$STAGE" "$rc" "$(date --iso-8601=seconds)" | tee -a "$RUN_DIR/pipeline.log" >&2
  printf '%s\n' "$rc" > "$RUN_DIR/${STAGE}.FAILED"
  exit "$rc"
}
trap on_error ERR
exec > >(tee -a "$RUN_DIR/pipeline.log") 2>&1

stage_start() { STAGE="$1"; printf 'stage=%s status=STARTED time=%s\n' "$STAGE" "$(date --iso-8601=seconds)"; date --iso-8601=seconds > "$RUN_DIR/${STAGE}.STARTED"; }
stage_done() { printf 'stage=%s status=DONE time=%s\n' "$STAGE" "$(date --iso-8601=seconds)"; date --iso-8601=seconds > "$RUN_DIR/${STAGE}.DONE"; }
require_file() { test -s "$1" || { echo "missing_or_empty=$1" >&2; return 1; }; }
require_jsonl() { require_file "$1"; test "$(wc -l < "$1")" -gt 0; }

all_requested_gpus_idle() {
  local busy
  busy="$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null || true)"
  for gpu in "${GPUS[@]}"; do
    # The user explicitly authorized sharing GPU 0 with its resident app.py.
    [[ "$gpu" == "0" ]] && continue
    local uuid
    uuid="$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F, -v wanted="$gpu" '$1+0==wanted {gsub(/^ +| +$/, "", $2); print $2}')"
    [[ -n "$uuid" ]] && ! grep -Fxq "$uuid" <<< "$busy" || return 1
  done
}
wait_for_gpus() {
  while ! all_requested_gpus_idle; do
    printf 'waiting_for_gpus required_idle=3,4 shared_gpu=0 time=%s\n' "$(date --iso-8601=seconds)"
    sleep 60
  done
}
join_by_space() { printf '%s ' "$@"; }

printf 'RUN_ID=%s\nMODEL=%s\nREPLAY=%s\nGPUS=0,3,4\n' "$RUN_ID" "$MODEL" "$REPLAY"
require_file "$REPLAY"
require_file "$MODEL/config.json"

stage_start WAITING_FOR_GPUS
wait_for_gpus
stage_done

if [[ -f "$SFT/training_manifest.json" ]]; then
  printf 'stage=SFT status=SKIPPED reason=existing_checkpoint path=%s\n' "$SFT"
else
  stage_start SFT
  CUDA_VISIBLE_DEVICES=0,3,4 PYTHONUNBUFFERED=1 "$TORCHRUN" --standalone --nproc_per_node=3 --master_port=29710 \
    "$REPO/scripts/train_student.py" --replay "$REPLAY" --output "$SFT" --model-path "$MODEL" \
    --epochs 1 --batch-size 1 --gradient-accumulation-steps 8 > "$RUN_DIR/sft_train.log" 2>&1
  require_file "$SFT/training_manifest.json"
  require_file "$SFT/adapter_config.json"
  stage_done
fi

ROLLOUT_PREFIX="$RUN_DIR/opd_rollouts"
FEEDBACK_PREFIX="$RUN_DIR/opd_feedback"
ROLLOUT_ARGS=("${ROLLOUT_PREFIX}_shard0.jsonl" "${ROLLOUT_PREFIX}_shard1.jsonl" "${ROLLOUT_PREFIX}_shard2.jsonl")
FEEDBACK_ARGS=("${FEEDBACK_PREFIX}_shard0.jsonl" "${FEEDBACK_PREFIX}_shard1.jsonl" "${FEEDBACK_PREFIX}_shard2.jsonl")
GRPO_DIR="$RUN_DIR/grpo_artifacts"

stage_start OPD_ROLLOUT
pids=()
for shard in "${!GPUS[@]}"; do
  CUDA_VISIBLE_DEVICES="${GPUS[$shard]}" PYTHONUNBUFFERED=1 "$PYTHON" "$REPO/scripts/generate_student_rollouts.py" \
    --replay "$REPLAY" --model-path "$MODEL" --adapter "$SFT" --output-prefix "$ROLLOUT_PREFIX" \
    --shard "$shard" --shards 3 --max-new-tokens 512 > "$RUN_DIR/opd_rollout_shard${shard}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
for f in "${ROLLOUT_ARGS[@]}"; do require_jsonl "$f"; done
stage_done

stage_start OPD_FEEDBACK
pids=()
for shard in 0 1 2; do
  PYTHONUNBUFFERED=1 "$PYTHON" "$REPO/scripts/collect_opd_feedback.py" --rollouts "${ROLLOUT_ARGS[@]}" \
    --output-prefix "$FEEDBACK_PREFIX" --teacher-config "$REPO/configs/teacher.json" --shard "$shard" --shards 3 --workers 8 \
    > "$RUN_DIR/opd_feedback_shard${shard}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
for f in "${FEEDBACK_ARGS[@]}"; do require_jsonl "$f"; done
stage_done

stage_start OPD_FEEDBACK_RETRY
pids=()
for shard in 0 1 2; do
  PYTHONUNBUFFERED=1 "$PYTHON" "$REPO/scripts/collect_opd_feedback.py" --rollouts "${ROLLOUT_ARGS[@]}" \
    --output-prefix "$FEEDBACK_PREFIX" --teacher-config "$REPO/configs/teacher.json" --retry-errors --shard "$shard" --shards 3 --workers 8 \
    > "$RUN_DIR/opd_feedback_retry_shard${shard}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
stage_done

stage_start OPD_TRAIN
wait_for_gpus
CUDA_VISIBLE_DEVICES=0,3,4 PYTHONUNBUFFERED=1 "$TORCHRUN" --standalone --nproc_per_node=3 --master_port=29711 \
  "$REPO/scripts/train_opd.py" --model-path "$MODEL" --feedback "${FEEDBACK_ARGS[@]}" --init-adapter "$SFT" --output "$OPD" \
  --epochs 1 --batch-size 1 --gradient-accumulation-steps 8 > "$RUN_DIR/opd_train.log" 2>&1
require_file "$OPD/opd_manifest.json"
require_file "$OPD/adapter_config.json"
stage_done

stage_start GRPO_ROLLOUT
mkdir -p "$GRPO_DIR"
pids=()
for shard in "${!GPUS[@]}"; do
  CUDA_VISIBLE_DEVICES="${GPUS[$shard]}" PYTHONUNBUFFERED=1 "$PYTHON" "$REPO/scripts/run_grpo.py" rollout \
    --feedback "${FEEDBACK_ARGS[@]}" --adapter "$OPD" --artifact-dir "$GRPO_DIR" --output-prefix grpo_rollouts \
    --model-path "$MODEL" --shard "$shard" --shards 3 --group-size 4 --max-new-tokens 512 \
    > "$RUN_DIR/grpo_rollout_shard${shard}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
stage_done

stage_start GRPO_ROLLOUT_RETRY
pids=()
for shard in "${!GPUS[@]}"; do
  CUDA_VISIBLE_DEVICES="${GPUS[$shard]}" PYTHONUNBUFFERED=1 "$PYTHON" "$REPO/scripts/run_grpo.py" rollout \
    --feedback "${FEEDBACK_ARGS[@]}" --adapter "$OPD" --artifact-dir "$GRPO_DIR" --output-prefix grpo_rollouts --retry-errors \
    --model-path "$MODEL" --shard "$shard" --shards 3 --group-size 4 --max-new-tokens 512 \
    > "$RUN_DIR/grpo_rollout_retry_shard${shard}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
stage_done

stage_start GRPO_TRAIN
wait_for_gpus
CUDA_VISIBLE_DEVICES=0,3,4 PYTHONUNBUFFERED=1 "$TORCHRUN" --standalone --nproc_per_node=3 --master_port=29712 \
  "$REPO/scripts/run_grpo.py" train --rollouts "$GRPO_DIR/grpo_rollouts_shard0.jsonl" "$GRPO_DIR/grpo_rollouts_shard1.jsonl" "$GRPO_DIR/grpo_rollouts_shard2.jsonl" \
  --init-adapter "$OPD" --output "$GRPO" --model-path "$MODEL" --epochs 1 --learning-rate 1e-5 --batch-size 1 --gradient-accumulation-steps 4 \
  > "$RUN_DIR/grpo_train.log" 2>&1
require_file "$GRPO/grpo_manifest.json"
require_file "$GRPO/adapter_config.json"
stage_done

STAGE=COMPLETE
date --iso-8601=seconds > "$RUN_DIR/COMPLETE"
printf 'stage=COMPLETE status=DONE time=%s\n' "$(date --iso-8601=seconds)"
