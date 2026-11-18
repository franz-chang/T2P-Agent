"""Build Batch API request JSONL for teacher replay (infer_state).

For each case_id NOT in the excluded pilot set, builds an objective from
train_sequences + M1 prior + items, then writes one Batch API chat-completions
request per line.  Also writes a companion manifest JSONL with the objective
and metadata needed for post-processing.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def case_id(user, position):
    return hashlib.sha256((user + ":" + str(position)).encode()).hexdigest()[:16]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--checkpoint", default="artifacts/m1_gru.pt")
    parser.add_argument("--config", default="configs/teacher.json")
    parser.add_argument("--exclude", nargs="+", required=True)
    parser.add_argument("--count", type=int, default=18000)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    from t2p.prior import PriorPredictor
    from t2p.replay import page_from_prefix

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load teacher config
    teacher_cfg = json.loads(Path(args.config).read_text())
    system_prompt = (
        "Infer a constrained hypothesis about the user's next content choice. "
        "Return only one JSON object with keys preference_profile, latent_intent, evidence_ids. "
        "preference_profile: at most three [group, HIGH|MEDIUM|LOW] pairs. "
        "latent_intent: {type: REVISIT|CONTINUE|EXPLORE|COMPARE|UNKNOWN, "
        "target_groups: at most three groups, confidence: HIGH|MEDIUM|LOW}. "
        "Use only groups in allowed_groups. evidence_ids must be copied exactly from "
        "allowed_evidence_ids; do not substitute item IDs for their positions. "
        "Never infer psychological facts. "
        "The true next item is not available; do not invent one."
    )

    # Build exclusion set
    excluded = set()
    for path in args.exclude:
        p = Path(path)
        if not p.exists():
            continue
        with p.open() as f:
            for line in f:
                try:
                    excluded.add(json.loads(line).get("case_id"))
                except: pass
    print(f"excluded {len(excluded)} case_ids", file=sys.stderr)

    # Load data
    sequences = json.loads((Path(args.data) / "train_sequences.json").read_text())
    items = json.loads((Path(args.data) / "items.json").read_text())
    prior = PriorPredictor(args.checkpoint)

    batch_path = output_dir / "batch_requests.jsonl"
    manifest_path = output_dir / "batch_manifest.jsonl"
    bp = batch_path.open("w")
    mp = manifest_path.open("w")

    count = 0
    for user, seq in sequences.items():
        for pos in range(1, len(seq)):
            cid = case_id(user, pos)
            if cid in excluded:
                continue

            # Build objective
            history = seq[:pos]
            page, candidates = page_from_prefix(history, prior, items)
            objective = {
                "history_items": history,
                "history_context": [{"item_id": item, "title": items[item]["title"],
                                     "groups": items[item]["groups"]}
                                    for item in history[-50:]],
                "page_context": page, "sequence_prior": candidates}

            # Build teacher-specific fields
            groups = sorted({g for card in objective["history_context"] for g in card["groups"]} |
                           {g for card in objective["page_context"]["visible_items"] for g in card["groups"]})
            allowed_evidence_ids = (
                [f"history_item_{i}" for i in range(len(objective["history_items"]))] +
                [f"page_card_{i}" for i in range(len(objective["page_context"]["visible_items"]))] +
                [f"prior_item_{i}" for i in range(len(objective["sequence_prior"]))] +
                [f"page_version_{objective['page_context']['page_version']}"])
            user_content = json.dumps(
                {"objective_state": objective, "allowed_groups": groups,
                 "allowed_evidence_ids": allowed_evidence_ids},
                ensure_ascii=False)

            # Batch API request body
            req_id = f"case_{cid}"
            request_body = {
                "model": teacher_cfg["model"],
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content}],
                "stream": False,
                "temperature": 0.1,
                "response_format": {"type": "json_object"},
                "max_tokens": 512}

            bp.write(json.dumps({"id": req_id, "custom_id": req_id, "method": "POST",
                                 "url": "/v4/chat/completions", "body": request_body},
                                ensure_ascii=False) + "\n")
            mp.write(json.dumps({"case_id": cid, "user": user, "position": pos,
                                 "next_item": seq[pos], "objective_state": objective},
                                ensure_ascii=False) + "\n")
            count += 1
            if count >= args.count:
                break
        if count >= args.count:
            break

    bp.close(); mp.close()
    print(f"built {count} batch requests → {batch_path}", file=sys.stderr)
    print(f"manifest → {manifest_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
