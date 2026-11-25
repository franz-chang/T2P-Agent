#!/usr/bin/env bash
# Resume the existing 4B-20K run from OPD training only.
set -Eeuo pipefail
REPO=/home/staff_xiaobo_jin/xbjin_data/T2P-Agent
BASE=/data/modelscope_staff_xiaobo_jin/T2P-Agent
PYTHON=/home/staff_xiaobo_jin/anaconda3/envs/spatialstack-qwen25/bin/python
TORCHRUN=/home/staff_xiaobo_jin/anaconda3/envs/spatialstack-qwen25/bin/torchrun
RUN_ID=qwen35_4b_20k_20261121_001
RUN_DIR="$BASE/pilots/runs/$RUN_ID"
MODEL="$BASE/Qwen3.5-4B"
SFT="$BASE/artifacts/student_qwen35_4b_sft_20k"
OPD="$BASE/pilots/student_qwen35_4b_opd_20k"
GRPO="$BASE/pilots/student_qwen35_4b_grpo_20k"
FEEDBACK_PREFIX="$RUN_DIR/opd_feedback"
FEEDBACK_ARGS=("${FEEDBACK_PREFIX}_shard0.jsonl" "${FEEDBACK_PREFIX}_shard1.jsonl" "${FEEDBACK_PREFIX}_shard2.jsonl")
GRPO_DIR="$RUN_DIR/grpo_artifacts"
GPUS=(0)
STAGE=OPD_TRAIN

exec > >(tee -a "$RUN_DIR/pipeline.log") 2>&1
stage_start() { STAGE="$1"; printf 'stage=%s status=STARTED resume=true gpus=0 time=%s\n' "$STAGE" "$(date --iso-8601=seconds)"; date --iso-8601=seconds > "$RUN_DIR/${STAGE}.STARTED"; }
stage_done() { printf 'stage=%s status=DONE time=%s\n' "$STAGE" "$(date --iso-8601=seconds)"; date --iso-8601=seconds > "$RUN_DIR/${STAGE}.DONE"; }
require_file() { test -s "$1" || { echo "missing_or_empty=$1" >&2; return 1; }; }
require_jsonl() { require_file "$1"; test "$(wc -l < "$1")" -gt 0; }
on_error() { rc=$?; printf 'stage=%s status=FAILED rc=%s time=%s\n' "$STAGE" "$rc" "$(date --iso-8601=seconds)" | tee -a "$RUN_DIR/pipeline.log" >&2; printf '%s\n' "$rc" > "$RUN_DIR/${STAGE}.FAILED"; exit "$rc"; }
trap on_error ERR

# GPU 0 is explicitly authorized to share its resident lightweight app process.
wait_for_gpus() { :; }

for f in "${FEEDBACK_ARGS[@]}"; do require_jsonl "$f"; done

stage_start OPD_TRAIN
wait_for_gpus
CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 "$TORCHRUN" --standalone --nproc_per_node=1 --master_port=29711 \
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
    --model-path "$MODEL" --shard "$shard" --shards "${#GPUS[@]}" --group-size 4 --max-new-tokens 512 > "$RUN_DIR/grpo_rollout_shard${shard}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
stage_done

stage_start GRPO_ROLLOUT_RETRY
pids=()
for shard in "${!GPUS[@]}"; do
  CUDA_VISIBLE_DEVICES="${GPUS[$shard]}" PYTHONUNBUFFERED=1 "$PYTHON" "$REPO/scripts/run_grpo.py" rollout \
    --feedback "${FEEDBACK_ARGS[@]}" --adapter "$OPD" --artifact-dir "$GRPO_DIR" --output-prefix grpo_rollouts --retry-errors \
    --model-path "$MODEL" --shard "$shard" --shards "${#GPUS[@]}" --group-size 4 --max-new-tokens 512 > "$RUN_DIR/grpo_rollout_retry_shard${shard}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
stage_done

stage_start GRPO_TRAIN
wait_for_gpus
CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 "$TORCHRUN" --standalone --nproc_per_node=1 --master_port=29712 \
  "$REPO/scripts/run_grpo.py" train --rollouts "$GRPO_DIR/grpo_rollouts_shard0.jsonl" \
  --init-adapter "$OPD" --output "$GRPO" --model-path "$MODEL" --epochs 1 --learning-rate 1e-5 --batch-size 1 --gradient-accumulation-steps 4 > "$RUN_DIR/grpo_train.log" 2>&1
require_file "$GRPO/grpo_manifest.json"
require_file "$GRPO/adapter_config.json"
stage_done

STAGE=COMPLETE
date --iso-8601=seconds > "$RUN_DIR/COMPLETE"
printf 'stage=COMPLETE status=DONE time=%s\n' "$(date --iso-8601=seconds)"
