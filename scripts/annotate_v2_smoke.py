"""Annotate the existing 200 frozen v2 cases without exposing behavior labels."""
import concurrent.futures
import hashlib
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_v2 import trace
from t2p.prior import PriorPredictor
from t2p.teacher import ZhipuTeacher
from t2p.v2 import DIRECTIONS, WINDOWS, Feed, ReplayMemory, Tendency, parse_tendency, read_json, read_rows, valid_state, write_json, write_rows

base = Path("/data/modelscope_staff_xiaobo_jin/T2P-Agent/v2_smoke200")
source = base / "replay"
out = base / "replay_teacher"
out.mkdir(parents=True, exist_ok=True)
rows = list(read_rows((out if (out / "replay.jsonl").exists() else source) / "replay.jsonl"))
items = read_json(base / "data/items.json")
users = read_json(base / "data/replay_sequences.json")
prior = PriorPredictor(base / "prior/m1_gru.pt")
teacher = ZhipuTeacher()


def annotate(pair):
    i, row = pair
    for attempt in range(3):
        try:
            state = teacher.infer_state(row["objective_state"], bind_preference_evidence=True)
            if valid_state(state, row["objective_state"]):
                return i, state, None
            error = "invalid_state"
        except Exception as exc:
            error = type(exc).__name__ + ": " + str(exc)[:200]
        time.sleep(2 ** attempt)
    return i, None, error


failures = []
pending = [(i, row) for i, row in enumerate(rows) if row.get("subjective_state") is None]
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
    for done, (i, state, error) in enumerate(pool.map(annotate, pending), 1):
        rows[i]["subjective_state"] = state
        if error:
            failures.append({"mode": "state", "case_id": rows[i]["case_id"], "error": error})
        if done % 10 == 0:
            print(json.dumps({"state_processed": done, "state_success": done - len(failures)}), flush=True)
write_rows(out / "replay.jsonl", rows)
memory = ReplayMemory(rows, users)
reflections = []
for i, row in enumerate(rows):
    if len(reflections) >= 20:
        break
    history = row["objective_state"]["history_items"]
    if len(history) < 3:
        continue
    feed = Feed(history, prior, items)
    trajectory = trace(feed, memory, 0, random.Random(42 + i), greedy=True)
    if not trajectory:
        continue
    rules = [Tendency(d, w, c) for d in DIRECTIONS for w in WINDOWS for c in range(2, w + 1)]
    eligible = [{"direction": rule.direction, "window": rule.window, "min_count": rule.min_count,
                 "evidence_steps": [event["step"] for event in trajectory
                                    if rule.mask(event["context"]["objective"]) is not None]}
                for rule in rules]
    eligible = [candidate for candidate in eligible if candidate["evidence_steps"]]
    if not eligible:
        continue
    try:
        from t2p.v2_policy import REFLECTION_INSTRUCTION, reflect_payload
        tendency = teacher._request_json({
            "model": teacher.config["model"],
            "messages": [
                {"role": "system", "content": REFLECTION_INSTRUCTION + " Select exactly one candidate from the supplied list if supported by the trajectory. Copy it verbatim. Evidence steps are trajectory step numbers, not history positions."},
                {"role": "user", "content": json.dumps({"trajectory": reflect_payload(trajectory), "eligible_candidates": eligible}, ensure_ascii=False)},
            ],
            "stream": False, "temperature": 0.1, "response_format": {"type": "json_object"},
        })
        parse_tendency(tendency, trajectory)
        reflections.append({"user": row["user"], "split": "replay", "trajectory": trajectory, "target": tendency})
    except Exception as exc:
        failures.append({"mode": "reflection", "case_id": row["case_id"],
                         "error": type(exc).__name__ + ": " + str(exc)[:200]})
    print(json.dumps({"reflection_attempt": i + 1, "reflection_success": len(reflections)}), flush=True)
write_rows(out / "reflections.jsonl", reflections)
write_rows(out / "teacher_failures.jsonl", failures)
manifest = read_json(source / "manifest.json")
manifest.update(state=sum(r["subjective_state"] is not None for r in rows), reflection=len(reflections),
                teacher_failures=len(failures))
write_json(out / "manifest.json", manifest)
print(json.dumps(manifest), flush=True)
