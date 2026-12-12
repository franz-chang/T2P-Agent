# T2P-Agent

## Current workflow

The workflow uses Qwen3.5-4B or Qwen3.5-9B. Joint SFT trains one LoRA adapter on
subjective state, legal GUI actions, and retrospective choice tendencies. OPD
collects trajectories with the current student, uses that same snapshot to
propose tendencies, and fits and confirms each tendency against separate user
logs. Confirmed tendencies set fixed KL targets over legal clicks on pages the
student visited. Each update includes replay supervision. Rounds with no
calibrated targets keep the input adapter.

### Self-Evolving OPD (latest proposal)

Each frozen student snapshot browses the simulated GUI, then samples multiple
grounded subjective states on each visited page (`--state-candidates`, default 3).
Samples are merged when the preference objects and strengths, intent type,
target groups and intent confidence all match. Their frequencies define the
initial state weights, and valid evidence is retained. For
each state, the same snapshot retrieves from the fixed replay memory and scores
clicks over the currently visible items. A retrospective rule is only a
candidate: disjoint fit and check users select and confirm its bounded strength
from `--alpha-grid`. Pages, states, retrievals and click distributions are
frozen before the logged next item is read; only visible next items enter the
calibration likelihood, marginalized over latent states. Calibration and
distillation require both supported and unsupported state–item pairs on a page.
A rule also needs the required held-out NLL gain and coverage to be distilled.

Accepted rules reweight state-item pairs jointly. The saved target includes
state weights, each state's frozen retrieval window, and its conditional click
distribution. The default OPD objective uses conditional click KL and replay
supervision (`η=0`, `λ=0.1`). The joint variant adds weighted state sequence
NLL on pages with multiple valid states. `--compare` selects a positive `η`
from `--joint-state-weight-grid` by next item NLL on separate validation users.
For a smoke test, `--state-weight` and `--replay-weight` select a single pair.
The updated adapter is the frozen snapshot for the next round. Deployment
uses the ordinary state, retrieval and action path.

```bash
# Run from the T2P-Agent repository, in the existing Qwen training environment.
WORK=/path/to/experiment
MODEL=/path/to/Qwen3.5-4B  # Or the local Qwen3.5-9B checkpoint.

python -m t2p.data --raw /path/to/ml-1m --out "$WORK/processed"
python scripts/run.py prepare --source "$WORK/processed" --output "$WORK/data"
python -m t2p.prior --data "$WORK/data" --out "$WORK/prior" --epochs 20
PRIOR="$WORK/prior/m1_gru.pt"
python scripts/run.py replay --data "$WORK/data" --prior "$PRIOR" \
  --output "$WORK/replay" --limit 0 --teacher-config configs/teacher.json \
  --state-samples 100 --reflection-samples 20
python scripts/run.py sft --data "$WORK/data" --prior "$PRIOR" \
  --replay-dir "$WORK/replay" --output "$WORK/sft-4b" --model "$MODEL"
python scripts/run.py opd --data "$WORK/data" --prior "$PRIOR" \
  --replay-dir "$WORK/replay" --output "$WORK/opd-4b" --model "$MODEL" \
  --adapter "$WORK/sft-4b/adapter" --rounds 2
python scripts/run.py opd --data "$WORK/data" --prior "$PRIOR" \
  --replay-dir "$WORK/replay" --output "$WORK/opd-4b-controls" --model "$MODEL" \
  --adapter "$WORK/sft-4b/adapter" --rounds 2 --compare
```

Use the same replay corpus, GRU and `--rag-k` across stages. The runner checks
data provenance and writes the final usable adapter path to the OPD run's
`manifest.json`. The `evaluate` command takes that adapter and a held-out
`--split val|test`. The `act` command takes the adapter and an external
`--objective` JSON in the same format as the `objective_state` in `replay.jsonl`.
Both use the normal state and action prompts.
Use `act --user-id` or a `user_id` field in the objective envelope to enable
retrieval with same-user exclusion. When the user is unknown, retrieval is
disabled. The action output records state and retrieval evidence IDs separately.

Full replay generates a record for every training prefix. Each contains the
path and SHA-256 of the frozen simulated screenshot. The trajectory index groups
replay positions under pseudonymous IDs without copying the underlying records.
The retrieval index includes objective-only positions, and the prompt receives
neither raw user IDs nor posthoc behavior labels. For SFT, `--task-mix-grid`
compares the empirical mixture with a balanced mixture by default. Passing
`--task-mix-grid empirical` runs one mixture. Candidate summaries include state
intent and click distributions, next item NLL, and action legality.

The runner uses the deterministic simulated feed, with a rendered page image
and a structured page description. The fixed group for calibration is each
item's first catalog group. The default calibration grid is
`0 0.1 0.25 0.5`, with at least 20 eligible prefixes and 10 distinct users
in each calibration subset, and a confirmation NLL improvement of at least
0.001. The runner considers up to 1,000 prefixes per calibration subset by
default. Set `--calibration-limit 0` to consider all of them. An OPD round stores
its trajectories, parsed tendencies, calibration report, and soft targets.
It also reports valid state count and pairwise click total variation for each
visited page, calibration next-item visibility by page and prefix, and rule
applicability and update rates by browsing step. `--compare` locks the user
cohorts, page panel and optimizer budgets for fixed rules vs. student reflection,
item-only vs. joint distillation, and single vs. multiple updates. Missing common
pages prevent evaluation of the affected comparison. The independent test
reports next-item NLL, action legality, and navigation behavior.

`python -m t2p.data --metadata-availability FILE` accepts externally verified
catalog availability timestamps and preserves event timestamps. Dated future
metadata stays out of a prefix's candidates. Raw MovieLens `movies.dat` has
no catalog-availability timestamps. Its entries retain `unknown_static_catalog`
provenance, which cannot establish historical availability.
The existing external teacher API is used only for replay state and example
reflections. Set `DASHSCOPE_API_KEY` in the private `.env` before requesting
teacher examples. The model runtime uses the existing PyTorch, Transformers 5.3,
PEFT, bitsandbytes, and Pillow environment.
The `t2p-v2` tag and `t2p_v2.json` are retained for artifact compatibility.
