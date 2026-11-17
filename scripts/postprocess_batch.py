"""Post-process BigModel Batch results into replay JSONL.

Reads batch_results.jsonl (from Batch API) + batch_manifest.jsonl (from build step),
and produces replay rows compatible with teacher_replay_worker.py output format.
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
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True, help="Batch results JSONL")
    p.add_argument("--manifest", required=True, help="Batch manifest JSONL from build step")
    p.add_argument("--output", required=True, help="Output replay JSONL")
    args = p.parse_args()

    from t2p.replay import validate_teacher_state, label_after_freeze
    from t2p.prior import PriorPredictor  # needed only if replay needs items; we pass directly

    # Load manifest
    manifest = {}
    for line in Path(args.manifest).open():
        row = json.loads(line)
        manifest[row["case_id"]] = row

    # PriorPredictor and items for label_after_freeze
    items = json.loads(Path("data/processed/items.json").read_text())

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    ok = 0; fail = 0; skipped = 0

    with out.open("w") as w:
        for line in Path(args.results).open():
            line = line.strip()
            if not line: continue
            try:
                resp = json.loads(line)
            except: continue

            # BigModel batch result format varies — handle multiple known shapes
            req_id = resp.get("custom_id") or resp.get("id") or ""
            cid = req_id.replace("case_", "") if req_id.startswith("case_") else ""
            if not cid: skipped += 1; continue

            manifest_row = manifest.get(cid)
            if not manifest_row: skipped += 1; continue

            result = resp.get("result") or resp.get("response") or {}
            body = result.get("body") or result.get("body") or result

            # Extract assistant content
            content = None
            choices = body.get("choices") or []
            if choices:
                msg = choices[0].get("message") or {}
                content = msg.get("content", "")
            if not content:
                content = body.get("content", "")

            try:
                subjective_state = json.loads(content.strip())
            except Exception as exc:
                print(f"WARN: bad JSON for {cid}: {exc}", file=sys.stderr)
                fail += 1; continue

            objective = manifest_row["objective_state"]
            next_item = manifest_row["next_item"]
            history = objective["history_items"]

            try:
                if not validate_teacher_state(subjective_state, objective):
                    raise ValueError("validate_teacher_state failed")
                behavior, action = label_after_freeze(next_item, history,
                                                     objective["page_context"], items)
                row = {"case_id": cid,
                       "objective_state": objective,
                       "subjective_state": subjective_state,
                       "behavior_label": behavior,
                       "action": action,
                       "evidence_ids": subjective_state.get("evidence_ids", []),
                       "origin": "simulated_batch",
                       "teacher_status": "complete"}
                w.write(json.dumps(row, ensure_ascii=False) + "\n")
                ok += 1
            except Exception as exc:
                print(f"WARN: postprocess fail {cid}: {exc}", file=sys.stderr)
                fail += 1

    print(f"ok={ok} fail={fail} skipped={skipped} → {out}")


if __name__ == "__main__":
    main()
