"""Send one prefix-only teacher request and report the integration result."""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from t2p.prior import PriorPredictor
from t2p.replay import page_from_prefix, validate_teacher_state
from t2p.teacher import ZhipuTeacher


def main():
    root = ROOT
    data = root / "data" / "processed"
    items = json.loads((data / "items.json").read_text())
    sequences = json.loads((data / "train_sequences.json").read_text())
    history = next(iter(sequences.values()))[:3]
    page, candidates = page_from_prefix(history, PriorPredictor(root / "artifacts" / "m1_gru.pt"), items)
    objective = {"history_items": history,
                 "history_context": [{"item_id": item, "title": items[item]["title"], "groups": items[item]["groups"]}
                                     for item in history],
                 "page_context": page, "sequence_prior": candidates}
    started = time.monotonic()
    state = ZhipuTeacher().infer_state(objective)
    result = {"request_success": True,
              "schema_valid": validate_teacher_state(state, objective),
              "elapsed_seconds": round(time.monotonic() - started, 2),
              "intent": state["latent_intent"]["type"],
              "evidence_count": len(state["evidence_ids"])}
    if os.getenv("SHOW_TEACHER_STATE") == "1":
        result["state"] = state
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
