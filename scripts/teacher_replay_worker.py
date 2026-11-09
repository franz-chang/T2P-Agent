"""Resumable, causally-safe, concurrent teacher-replay shard worker.

Each process handles one deterministic shard.  Completed cases are appended as
soon as their teacher call succeeds, so restarting the exact command resumes
without paying for those calls again.  Failed calls are recorded separately and
remain eligible on the next run.
"""
import argparse
import concurrent.futures
import hashlib
import json
import threading
import time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from t2p.prior import PriorPredictor
from t2p.replay import label_after_freeze, page_from_prefix, validate_teacher_state
from t2p.teacher import ZhipuTeacher


def case_id(user, position):
    return hashlib.sha256((user + ":" + str(position)).encode()).hexdigest()[:16]


def read_completed(output):
    if not output.exists():
        return set()
    done = set()
    with output.open() as source:
        for line in source:
            try:
                row = json.loads(line)
                if row.get("teacher_status") == "complete":
                    done.add(row["case_id"])
            except (KeyError, ValueError):
                continue
    return done


def objective(history, prior, items):
    page, candidates = page_from_prefix(history, prior, items)
    return {"history_items": history,
            "history_context": [{"item_id": item, "title": items[item]["title"], "groups": items[item]["groups"]}
                                for item in history[-50:]],
            "page_context": page, "sequence_prior": candidates}


def run(args):
    if args.workers < 1:
        raise ValueError("workers must be positive")
    data = Path(args.data)
    output = Path(args.output)
    errors = output.with_suffix(output.suffix + ".errors.jsonl")
    output.parent.mkdir(parents=True, exist_ok=True)
    sequences = json.loads((data / "train_sequences.json").read_text())
    items = json.loads((data / "items.json").read_text())
    prior = PriorPredictor(args.checkpoint)
    complete = read_completed(output)
    lock = threading.Lock()
    local = threading.local()
    counters = {"completed": len(complete), "failed": 0, "scheduled": 0}

    def infer(work):
        user, position, history, state_objective, next_item, ident = work
        if not hasattr(local, "teacher"):
            local.teacher = ZhipuTeacher(args.teacher_config) if args.teacher_config else ZhipuTeacher()
        last_error = None
        for attempt in range(args.retries + 1):
            try:
                state = local.teacher.infer_state(state_objective)
                if not validate_teacher_state(state, state_objective):
                    raise ValueError("teacher state violates schema or evidence binding")
                behavior, action = label_after_freeze(next_item, history, state_objective["page_context"], items)
                return {"case_id": ident, "objective_state": state_objective, "subjective_state": state,
                        "behavior_label": behavior, "action": action, "evidence_ids": state["evidence_ids"],
                        "origin": "simulated", "teacher_status": "complete"}
            except Exception as error:  # preserve a shard-level audit trail, then retry.
                last_error = "%s: %s" % (type(error).__name__, error)
                if attempt < args.retries:
                    # Provider 429 responses are account-level, so short retries
                    # simply waste quota.  Use a conservative exponential cooldown.
                    time.sleep(min(120, args.retry_base_seconds * (2 ** attempt)))
        return {"case_id": ident, "user": user, "position": position, "error": last_error}

    def work_items():
        global_index = 0
        emitted = 0
        for user, sequence in sequences.items():
            for position in range(1, len(sequence)):
                if global_index % args.num_shards == args.shard_id:
                    ident = case_id(user, position)
                    if ident not in complete:
                        history = sequence[:position]
                        # Build the frozen page on the producer thread.  The shared
                        # PyTorch prior is therefore never invoked concurrently.
                        yield user, position, history, objective(history, prior, items), sequence[position], ident
                        emitted += 1
                        if args.limit and emitted >= args.limit:
                            return
                global_index += 1

    iterator = iter(work_items())
    started = time.time()
    with output.open("a") as writer, errors.open("a") as error_writer, \
            concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = {}
        for _ in range(args.workers):
            try:
                future = pool.submit(infer, next(iterator))
                pending[future] = True
                counters["scheduled"] += 1
            except StopIteration:
                break
        while pending:
            finished, _ = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in finished:
                del pending[future]
                row = future.result()
                if row.get("teacher_status") == "complete":
                    writer.write(json.dumps(row, ensure_ascii=False) + "\n")
                    writer.flush()
                    counters["completed"] += 1
                else:
                    error_writer.write(json.dumps(row, ensure_ascii=False) + "\n")
                    error_writer.flush()
                    counters["failed"] += 1
                if (counters["completed"] + counters["failed"]) % args.log_every == 0:
                    print(json.dumps(dict(counters, elapsed_seconds=round(time.time() - started, 1))), flush=True)
                try:
                    replacement = pool.submit(infer, next(iterator))
                    pending[replacement] = True
                    counters["scheduled"] += 1
                except StopIteration:
                    pass
    print(json.dumps(dict(counters, elapsed_seconds=round(time.time() - started, 1),
                          output=str(output), errors=str(errors))), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--checkpoint", default="artifacts/m1_gru.pt")
    parser.add_argument("--output", required=True)
    parser.add_argument("--teacher-config", default="configs/teacher.json")
    parser.add_argument("--num-shards", type=int, default=512)
    parser.add_argument("--shard-id", type=int, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--retry-base-seconds", type=int, default=15)
    parser.add_argument("--limit", type=int, default=0, help="0 means the entire shard")
    parser.add_argument("--log-every", type=int, default=10)
    options = parser.parse_args()
    if not 0 <= options.shard_id < options.num_shards:
        parser.error("shard-id must be in [0, num-shards)")
    run(options)
