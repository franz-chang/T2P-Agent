"""Concurrent, resumable teacher feedback collection for generic OPD rollouts."""
import argparse
import concurrent.futures
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from t2p.student import validate_output
from t2p.teacher import ZhipuTeacher


def load_rows(paths):
    rows, seen = [], set()
    for path in paths:
        for line in Path(path).open():
            if line.strip():
                row = json.loads(line)
                if row["case_id"] not in seen:
                    seen.add(row["case_id"])
                    rows.append(row)
    return rows


def done_ids(*paths):
    return {row["case_id"] for row in load_rows([p for p in paths if Path(p).exists()])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollouts", nargs="+", required=True)
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument("--teacher-config", default="configs/teacher.json")
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--retry-errors", action="store_true",
                        help="Retry only previously failed cases; successful cases remain immutable.")
    args = parser.parse_args()
    prefix = Path(args.output_prefix)
    output = Path(str(prefix) + "_shard%d.jsonl" % args.shard)
    errors = Path(str(prefix) + "_shard%d.errors.jsonl" % args.shard)
    output.parent.mkdir(parents=True, exist_ok=True)
    success_ids = done_ids(output)
    error_ids = done_ids(errors)
    if args.retry_errors:
        # Error files hold only case IDs, so reconstruct their source rows from
        # the immutable rollout files.  A success always wins over an older error.
        retry_ids = error_ids - success_ids
        rows = [row for row in load_rows(args.rollouts)
                if row["case_id"] in retry_ids and
                int(hashlib.sha256(row["case_id"].encode()).hexdigest(), 16) % args.shards == args.shard]
        resumed = len(success_ids)
    else:
        done = success_ids | error_ids
        rows = [row for row in load_rows(args.rollouts)
                if row["case_id"] not in done and
                int(hashlib.sha256(row["case_id"].encode()).hexdigest(), 16) % args.shards == args.shard]
        resumed = len(done)
    teacher = ZhipuTeacher(args.teacher_config)
    print("teacher_feedback_ready shard=%d/%d pending=%d resumed=%d workers=%d retry_errors=%s" %
          (args.shard, args.shards, len(rows), resumed, args.workers, args.retry_errors), flush=True)

    def feedback(rollout):
        cid, objective, student = rollout["case_id"], rollout["objective_state"], rollout["student_output"]
        try:
            if not validate_output(student, objective):
                raise ValueError("invalid_student_output")
            result = teacher.infer_action(objective, student)
            return True, {"case_id": cid, "objective_state": objective,
                          "subjective_state": student["subjective_state"],
                          "behavior_label": result.get("behavior_label", {}),
                          "action": result["action"], "evidence_ids": result.get("evidence_ids", []),
                          "action_distribution": result.get("action_distribution", []),
                          "teacher_status": "complete", "origin": "student_rollout_opd"}
        except Exception as exc:
            return False, {"case_id": cid, "error": str(exc)[:500]}

    with output.open("a") as good, errors.open("a") as bad:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = [pool.submit(feedback, row) for row in rows]
            for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
                ok, row = future.result()
                (good if ok else bad).write(json.dumps(row, ensure_ascii=False) + "\n")
                (good if ok else bad).flush()
                print("feedback %d/%d %s case=%s" %
                      (index, len(rows), "ok" if ok else "failed", row["case_id"]), flush=True)


if __name__ == "__main__":
    main()
