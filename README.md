# T2P-Agent

## Proposal v2

The v2 workflow uses Qwen3.5-4B or Qwen3.5-9B. Joint SFT trains one LoRA adapter on
subjective state, legal GUI actions, and retrospective choice tendencies. OPD
collects trajectories with the current student, uses that same snapshot to
propose tendencies, and fits and confirms each tendency against separate user
logs. Confirmed tendencies set fixed KL targets over legal clicks on pages the
student visited. Each update includes replay supervision. Rounds with no
calibrated targets keep the input adapter.

```bash
# Run from the T2P-Agent repository, in the existing Qwen training environment.
BASE=/data/modelscope_staff_xiaobo_jin/T2P-Agent
WORK="$BASE/v2"
MODEL="$BASE/Qwen3.5-4B"  # Or "$BASE/Qwen3.5-9B"

python scripts/run_v2.py prepare --source data/processed --output "$WORK/data"
python -m t2p.prior --data "$WORK/data" --out "$WORK/prior" --epochs 20
PRIOR="$WORK/prior/m1_gru.pt"
python scripts/run_v2.py replay --data "$WORK/data" --prior "$PRIOR" \
  --output "$WORK/replay" --limit 1000 --teacher-config configs/teacher.json \
  --state-samples 100 --reflection-samples 20
python scripts/run_v2.py sft --data "$WORK/data" --prior "$PRIOR" \
  --replay-dir "$WORK/replay" --output "$WORK/sft-4b" --model "$MODEL"
python scripts/run_v2.py opd --data "$WORK/data" --prior "$PRIOR" \
  --replay-dir "$WORK/replay" --output "$WORK/opd-4b" --model "$MODEL" \
  --adapter "$WORK/sft-4b/adapter" --rounds 2
```

Use the same replay corpus, GRU and `--rag-k` across stages. The v2 runner checks
data provenance and writes the final usable adapter path to the OPD run's
`manifest.json`. The `evaluate` command takes that adapter and a held-out
`--split val|test`. The `act` command takes the adapter and an external
`--objective` JSON in the same format as the `objective_state` in `replay.jsonl`.
Both use the normal state and action prompts.

The v2 runner uses the deterministic simulated feed, with a rendered page image
and a structured page description. The fixed group for calibration is each
item's first catalog group. The default calibration grid is
`0 0.1 0.25 0.5`, with at least 20 eligible prefixes and 10 distinct users
in each calibration subset, and a confirmation NLL improvement greater than
0.001. The runner considers up to 1,000 prefixes per calibration subset by
default. Set `--calibration-limit 0` to consider all of them. An OPD round stores
its trajectories, parsed tendencies, calibration report, and soft targets.
The existing external teacher API is used only for v2 replay state and example
reflections. The model runtime uses the existing PyTorch, Transformers 5.3,
PEFT, bitsandbytes, and Pillow environment.

## Legacy prototype

This repository implements the **data reserve and code scaffold** for the attached proposal. It does not claim that MovieLens ratings are observed GUI clicks or psychological state. Current pages are explicitly `simulated`; teacher states and screenshots require later integrations.

## Current pipeline

```bash
python3 -m t2p.data --raw data/raw/ml-1m --out data/processed
python3 -m t2p.prior --data data/processed --out artifacts --epochs 20
python3 -m t2p.replay --data data/processed --checkpoint artifacts/m1_gru.pt --limit 1000
python3 -m unittest discover -s tests -v
```

`data/processed/manifest.json` records counts, split rules, and metadata limitations. `ratings.dat` entries with rating >= 4 become positive *rating interactions*. Users are SHA256 split 80/10/10. User ID is only used for aggregation and splitting. M1 trains on train users. The static MovieLens catalog has no historical availability timestamps; title/genres are therefore tagged `unknown_static_catalog` and should not be treated as proof of historical exposure.

`replay.py` builds page candidates from the history and M1, freezes a versioned page, calls the teacher interface with prefix-only objective state, and only then reads the true next item for behavior labels. When the target is absent, the action is `NAVIGATE`. Cases with `teacher_status=pending_api` are **not** eligible for SFT or memory retrieval.

## Integration points

- `configs/teacher.json` specifies `glm-5.3-flash` through Zhipu AI's OpenAI-compatible Chat Completions endpoint: `https://open.bigmodel.cn/api/paas/v4/chat/completions`. `t2p/teacher.py` reads `ZAI_API_KEY` from the environment or a private `.env` file. `config.example.env` contains only placeholders. Default replay remains offline. Once a key is supplied, run `python3 -m t2p.replay --teacher zhipu --limit 100`. Never pass the target or suffix. Current simulated pages have structured cards but no screenshot yet, so this teacher call is text-only despite using a vision-capable model.

Run `python3 scripts/verify_teacher.py` to send one causal, prefix-only teacher request and validate its returned state. Use a standard model API Key from the Zhipu platform; Coding Plan, personal, team, and standard model keys are managed separately and are not interchangeable.
- `page_from_prefix` in `t2p/replay.py`: replace fixed simulated cards with a renderer/simulator and screenshot. Keep origin and page version.
- `StudentPlaceholder` in `t2p/student.py`: attach Qwen-4B-VL checkpoint/backend, then implement SFT -> on-policy action distillation -> GRPO. These stages deliberately raise until dependencies are supplied.
- `CaseMemory` in `t2p/memory.py`: only loads teacher-complete train cases; exact item support and group support remain separate.

The provided M1 checkpoint is an initial smoke-trained artifact if present. Run the full command above for a longer baseline; tune and evaluate on held-out users before research claims.
