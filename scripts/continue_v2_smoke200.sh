#!/usr/bin/env bash
set -Eeuo pipefail
cd /home/staff_xiaobo_jin/xbjin_data/T2P-Agent
base=/data/modelscope_staff_xiaobo_jin/T2P-Agent/v2_smoke200
model=/data/modelscope_staff_xiaobo_jin/T2P-Agent/Qwen3.5-4B
python=/home/staff_xiaobo_jin/anaconda3/envs/spatialstack-qwen25/bin/python
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1
while kill -0 2057134 2>/dev/null; do sleep 30; done
test -s "$base/sft_4b/manifest.json"
test -s "$base/sft_4b/adapter/adapter_model.safetensors"
echo "stage=opd started $(date --iso-8601=seconds)"
"$python" scripts/run_v2.py opd --data "$base/data" --prior "$base/prior/m1_gru.pt" \
  --replay-dir "$base/replay_teacher" --output "$base/opd_4b" --model "$model" \
  --adapter "$base/sft_4b/adapter" --rounds 1 --rollouts 10 --calibration-limit 100 \
  > "$base/opd.log" 2>&1
adapter=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["final_adapter"])' "$base/opd_4b/manifest.json")
echo "stage=evaluate started $(date --iso-8601=seconds)"
"$python" scripts/run_v2.py evaluate --data "$base/data" --prior "$base/prior/m1_gru.pt" \
  --replay-dir "$base/replay_teacher" --output "$base/eval_4b" --model "$model" \
  --adapter "$adapter" --limit 10 > "$base/eval.log" 2>&1
echo "stage=complete $(date --iso-8601=seconds)"
