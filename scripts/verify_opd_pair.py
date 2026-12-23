"""Recalibrate frozen real-data artifacts and verify a paired OPD update."""
import argparse
import gc
import hashlib
import json
import random
from pathlib import Path

from run import examples, make_targets, optimize_opd, rollout_diagnostics
from t2p.policy import QwenPolicy
from t2p.protocol import (
    SPLITS, CalibrationConfig, ReplayMemory, calibrate, parse_tendency, read_json, read_rows,
    validate_splits, write_json, write_rows,
)


def verify(args):
    from safetensors.torch import load_file

    args.output.mkdir(parents=True, exist_ok=False)
    splits = {name: read_json(args.data / f"{name}_sequences.json") for name in SPLITS}
    validate_splits(splits)
    traces = list(read_rows(args.trajectories))
    rules = {parse_tendency(proposal["tendency"], traces[proposal["trajectory_index"]])
             for proposal in read_rows(args.tendencies)}
    fit, check = list(read_rows(args.fit)), list(read_rows(args.check))
    for name, rows in (("fit", fit), ("check", check)):
        for user, objective, target, _ in rows:
            seq = splits[name].get(user, [])
            history = objective["history_items"]
            if not history or not any(
                    seq[t - len(history):t] == history and seq[t] == target
                    for t in range(len(history), len(seq))
            ):
                raise ValueError(f"{name} record does not match its designated user's logged prefix and target")
    reports = calibrate(rules, fit, check, CalibrationConfig(min_samples=2, min_users=2))
    write_json(args.output / "calibration.json", list(reports.values()))
    targets = list(make_targets(traces, reports))
    write_rows(args.output / "distillation_targets.jsonl", targets)
    selected = next((row for row in targets if len(row.get("state_candidates", [])) > 1), None)
    if selected is None:
        raise RuntimeError("No confirmed multi-state target. The state loss control cannot be exercised.")
    selected_targets = [selected]
    write_rows(args.output / "paired_training_targets.jsonl", selected_targets)
    rows = list(read_rows(args.replay_dir / "replay.jsonl"))
    info = read_json(args.adapter / "t2p_v2.json")
    mode = info.get("memory_mode", "legacy")
    if info["rag_k"] != args.rag_k or any(
            c.get("memory_mode", "legacy") != mode for c in selected["state_candidates"]):
        raise ValueError("Use matching adapter, targets and retrieval budget")
    memory = ReplayMemory(rows, splits["replay"], mode=mode)
    supervised = list(examples(rows, list(read_rows(args.replay_dir / "reflections.jsonl")), memory, args.rag_k))
    weights_file = "adapter_model.safetensors"
    original = load_file(str(args.adapter / weights_file))
    details = {"dataset": "frozen real logged fit/check prefixes", "input_adapter": str(args.adapter),
               "fit_rows": len(fit), "check_rows": len(check), "targets": len(targets),
               "replay_weight": args.replay_weight, "paired_pages": 1, "seed": args.seed,
               "pair_target_sha256": hashlib.sha256((args.output / "paired_training_targets.jsonl").read_bytes()).hexdigest(),
               "page_diagnostics": rollout_diagnostics(traces, reports, selected_targets),
               "arms": {}}
    write_json(args.output / "verification.json", details)
    for name, eta in (("item_only", 0.0), ("joint", args.joint_eta)):
        print(json.dumps({"arm": name, "eta": eta, "stage": "loading"}), flush=True)
        policy = QwenPolicy(args.model, args.adapter, trainable=True, max_tokens=args.max_tokens)
        torch = policy.torch
        torch.manual_seed(args.seed)
        stats = optimize_opd(policy, selected_targets, supervised, args, random.Random(args.seed),
                             eta, args.replay_weight)
        destination = args.output / name / "adapter"
        policy.save(destination)
        write_json(destination / "t2p_v2.json", read_json(args.adapter / "t2p_v2.json"))
        saved = load_file(str(destination / weights_file))
        if saved.keys() != original.keys() or not all(torch.isfinite(t).all().item() for t in saved.values()):
            raise RuntimeError(f"{name}: saved adapter has mismatched keys or non-finite values")
        changed = sum(not torch.equal(original[key], saved[key]) for key in original)
        if not changed or stats["updates"] != 1:
            raise RuntimeError(f"{name}: expected one update and changed tensors")
        result = {**stats, "eta": eta, "adapter": str(destination), "device": str(policy.device),
                  "changed_tensors": changed, "total_tensors": len(saved),
                  "sha256": hashlib.sha256((destination / weights_file).read_bytes()).hexdigest()}
        details["arms"][name] = result
        write_json(args.output / "verification.json", details)
        print(json.dumps({"arm": name, **result}), flush=True)
        del policy, saved
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if details["arms"]["item_only"]["sha256"] == details["arms"]["joint"]["sha256"]:
        raise RuntimeError("Both arms saved identical adapter weights")
    details["page_diagnostics"] = rollout_diagnostics(traces, reports, selected_targets, trained=True)
    details["verified"] = True
    write_json(args.output / "verification.json", details)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "replay-dir", "fit", "check", "trajectories", "tendencies", "adapter", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--rag-k", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--joint-eta", type=float, default=1.0)
    parser.add_argument("--replay-weight", type=float, default=0.1)
    parser.set_defaults(epochs=1, grad_accum=1, learning_rate=1e-5)
    args = parser.parse_args()
    if args.joint_eta <= 0 or args.replay_weight <= 0:
        parser.error("joint eta and replay weight must be positive")
    verify(args)
