"""Resumable, concurrent on-policy teacher feedback collection for OPD."""
import concurrent.futures, hashlib, json, os, sys, threading
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from t2p.student import validate_output
from t2p.teacher import ZhipuTeacher

BASE = Path(os.environ.get("T2P_ARTIFACT_DIR", "/data/modelscope_staff_xiaobo_jin/T2P-Agent/pilots"))
SHARD = int(os.environ.get("T2P_SHARD", "0"))
SHARDS = int(os.environ.get("T2P_SHARDS", "2"))
WORKERS = max(1, int(os.environ.get("T2P_API_WORKERS", "8")))
INPUTS = [BASE / "opd_real_rollouts.jsonl", BASE / "opd_real_rollouts_shard0.jsonl", BASE / "opd_real_rollouts_shard1.jsonl"]
OUT = BASE / f"opd_feedback_v2_shard{SHARD}.jsonl"
ERR = BASE / f"opd_feedback_v2_shard{SHARD}.errors.jsonl"

def load_done(*paths):
    done = set()
    for path in paths:
        if path.exists():
            with path.open() as f:
                for line in f:
                    if line.strip():
                        try: done.add(json.loads(line)["case_id"])
                        except Exception: pass
    return done

def main():
    teacher = ZhipuTeacher(os.environ.get("T2P_TEACHER_CONFIG", "configs/teacher.json"))
    done = load_done(OUT, ERR)
    rows = []; seen = set()
    for path in INPUTS:
        if not path.exists(): continue
        with path.open() as f:
            for line in f:
                if not line.strip(): continue
                row = json.loads(line); cid = row["case_id"]
                if cid in seen or cid in done: continue
                seen.add(cid)
                bucket = int(hashlib.sha256(cid.encode()).hexdigest(), 16) % SHARDS
                if bucket == SHARD: rows.append(row)
    print(f"teacher_feedback_ready shard={SHARD}/{SHARDS} pending={len(rows)} resumed={len(done)} workers={WORKERS}", flush=True)
    lock = threading.Lock()
    completed = 0
    def one(rollout):
        cid = rollout["case_id"]
        try:
            objective = rollout["objective_state"]; student = rollout["student_output"]
            if not validate_output(student, objective): raise ValueError("invalid_student_output")
            feedback = teacher.infer_action(objective, student)
            row = {"case_id": cid, "objective_state": objective, "subjective_state": student["subjective_state"],
                "behavior_label": feedback.get("behavior_label", {}), "action": feedback["action"],
                "evidence_ids": feedback.get("evidence_ids", []), "action_distribution": feedback.get("action_distribution", []),
                "teacher_status": "complete", "origin": "student_rollout_opd"}
            return True, row
        except Exception as exc:
            return False, {"case_id": cid, "error": str(exc)[:500]}
    with OUT.open("a") as good, ERR.open("a") as bad:
        with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
            futures = [pool.submit(one, row) for row in rows]
            for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
                ok, row = future.result()
                with lock:
                    (good if ok else bad).write(json.dumps(row, ensure_ascii=False) + "\n")
                    (good if ok else bad).flush()
                print(f"feedback {i}/{len(rows)} {'ok' if ok else 'failed'} case={row['case_id']}", flush=True)

if __name__ == "__main__": main()
