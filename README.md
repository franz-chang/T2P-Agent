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

### Agent Memory

New SFT runs default to `--memory-mode dual-v1 --rag-k 5`. The full replay
trajectories stay frozen. One index points to valid visible clicks, another to
legal next-page actions. A record without an action may supply earlier context.
A match must share an item in the last ten interactions or on the page.
Ranking uses 70% scene similarity, 20% group overlap and 10% overlap between
the endpoints of the last five interactions. Scene similarity averages history
and page Jaccard scores. When both intents are known, intent agreement gets
10% of that scene score. The selected item never enters the ranking features.

The default budget allows four clicks and one navigation example when a next
page is legal and a navigation example matches. Otherwise all five slots are
available to clicks. The prompt shrinks to three, one (prefer a click), then
zero examples if needed. Only retained windows contribute support. Navigation
support is separate from item and primary-group support. These scores inform
the action prompt and do not override the legal-action decoder.

For controlled SFT comparisons, `click-v1` uses the weighted click index alone,
`scene-v1` ranks that index by scene alone, and `legacy` keeps the old mixed
index. Use `--rag-k 0` for the no-retrieval control. OPD, evaluation and
deployment read `memory_mode` from the adapter's `t2p_v2.json`. Missing keys
select `legacy`. Explicit mode mismatches are rejected. Direct Python callers
should pass the mode to `ReplayMemory` as its constructor retains the legacy
default for existing scripts.

### Browsing decisions

`act` and `evaluate` share the same decoder. The default `--decoding sample`
first draws an action type from its total probability, then draws a legal
action of that type from the conditional distribution. This preserves the
model's joint probabilities. The draw uses `--seed` (default 42) and the
page version, so sharding and evaluation order do not change it. Repeated
visits to the same page version with the same probabilities and seed give
the same result. Change the seed for an independent simulation.

Use `--decoding flat` to reproduce the original maximum-probability action,
or `--decoding type_greedy` to maximize type mass before choosing a card.
For example, a single navigation action with probability 0.44 wins a flat
comparison against eight clicks of 0.07 each. Type-greedy always clicks in
this example. Sampling navigates with probability 0.44. Use the same
decoder, seed and prefix panel for paired model comparisons.

Episode logs contain probabilities in legal-action order and the totals by
type. The manifest reports realized action sequences, legality and the
number of clicks on pages containing the target. All-page NLL is evaluated
separately and does not measure the chance of reaching a target page.
OPD rollouts keep their existing sequential random stream.

Full replay generates a record for every training prefix. Each contains the
path and SHA-256 of the frozen simulated screenshot. The trajectory index groups
replay positions under pseudonymous IDs without copying the underlying records.
Retrieval prompts omit raw user IDs and posthoc behavior labels. For SFT, `--task-mix-grid`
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

### Action code layout

New SFT models vary the letter-to-action mapping across pages. The mapping
depends only on the displayed item IDs, scroll position and prior history.
The same mapping is inverted before scoring the legal actions. Preserve
`action_codes.json` when copying the adapter. OPD and inference inherit the
snapshot's mapping. Older adapters without this file retain the fixed
alphabetical mapping, so their predictions remain comparable with prior runs.

### Distributed training sources

The profiles in `training/` keep the fixed action encoding used for adapter
continuation separate from the general CLI. Stage a profile in a new directory
outside this repository. This command copies code only and starts no jobs.

```bash
python3 training/stage.py qwen4b /path/to/new-4b-workdir
python3 training/stage.py qwen9b /path/to/new-9b-workdir
```

- **4B** uses six replicas. The ordered implementation in
  `src/start_ordered6.sh` resumes a compatible optimizer checkpoint and needs
  the length plan generated by `runtime/lengths6.py`. Set `PYTHON` to the
  environment interpreter. The original training and fallback code is included.
- **9B** uses two replicas. Staging copies the shared runtime first, then
  applies the 9B policy and distributed OPD modules. Review `src/env.sh` for
  the environment layout and device selection before using `src/start_fast69.sh`.

These profiles target a prepared WebSim workspace. Supply the base model
alongside the workspace, local GPU UUIDs, `source.json`, replay and image
inputs, the prior and data under `runtime/artifacts/stage1_glm`, a warm-start
adapter in `init/`, the retrieval windows and `src/opd/comparison_prefixes.json`.
Set `T2P_INIT_SHA256` and `T2P_PREFIXES_SHA256` to trusted digests for the
initial adapter weights and prefix file. The 9B profile also checks
`T2P_WINDOWS_SHA256` for the retrieval windows.

The optional 4B evaluation scripts under `paper/` require independently
prepared panels, a local code checksum file and WebSim. Configure
`T2P_FAIR_ROOT`, `T2P_PANEL_ROOT`, `T2P_WEBSIM_ROOT` and the corresponding
`T2P_SCORER_SHA256`, `T2P_PANEL_SHA256`, `T2P_PAGES_SHA256` for the scorer,
panel manifest and compressed pages. Supply the expected panel counts in
`paper/private/expected.json` using keys `heldout_prefixes`, `heldout_users`,
`test_visible`, `test_visible_users` and `val_visible`.

The distributed DeltaNet kernels adapt the Qwen3.5 implementation from
Hugging Face Transformers. See [Apache License 2.0](training/LICENSE-Transformers).
