# T2P-Agent prototype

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
