"""Run causal replay, joint SFT and behavior-calibrated OPD."""
import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from t2p.data import write_json
from t2p.v2 import (
    SPLITS, UNKNOWN_STATE, CalibrationConfig, Feed, ReplayMemory, calibrate, click_items,
    make_replay_case, make_targets, parse_tendency, prefix_refs, prepare_splits,
    read_json, read_rows, validate_splits, write_rows,
)
from t2p.v2_policy import QwenV2Policy, context_for


def trace(feed, memory, rag_k, rng, policy=None, greedy=False):
    trajectory = []
    page_index = 0
    for step in range(1, feed.max_steps + 1):
        objective = feed.objective(page_index)
        legal = objective["page_context"]["legal_actions"]
        if not legal:
            break
        state = policy.state(objective) if policy else UNKNOWN_STATE
        context = context_for(objective, state, memory, rag_k)
        if policy:
            probabilities, clicks = policy.distributions(context)
        else:
            probabilities = [1 / len(legal)] * len(legal)
            clicks = [1 / len(click_items(objective))] * len(click_items(objective))
        index = (max(range(len(legal)), key=probabilities.__getitem__) if greedy else
                 rng.choices(range(len(legal)), weights=probabilities)[0])
        action = legal[index]
        clicked = action["type"] == "CLICK_ITEM"
        trajectory.append({"step": step, "context": context, "action": action, "click_probabilities": clicks,
                           "feedback": {"result": "item_opened" if clicked else "navigated",
                                        "done": clicked}})
        if clicked:
            break
        page_index += 1
    return trajectory


def examples(rows, reflections, memory, rag_k):
    for row in rows:
        objective, state, action = row["objective_state"], row["subjective_state"], row["action"]
        if state is not None:
            yield {"mode": "state", "objective": objective, "target": state}
        if action is not None:
            yield {"mode": "action", "context": context_for(objective, state or UNKNOWN_STATE, memory, rag_k,
                                                           exclude=row["case_id"]), "target": action}
    for row in reflections:
        parse_tendency(row["target"], row["trajectory"])
        yield {"mode": "reflection", "trajectory": row["trajectory"], "target": row["target"]}


def calibration_rows(sequences, refs, feed_for, policy, memory, rag_k, rules):
    rows = []
    for user, t in refs:
        feed = feed_for(sequences[user][:t])
        comparable = []
        for index in range(feed.max_steps):
            objective = feed.objective(index)
            if any(rule.mask(objective) is not None for rule in rules):
                comparable.append(objective)
        if not comparable:
            continue
        target = sequences[user][t]  # Candidate pages were frozen before label access.
        for objective in comparable:
            if target in click_items(objective):
                context = context_for(objective, policy.state(objective), memory, rag_k)
                _, clicks = policy.distributions(context)
                rows.append((user, objective, target, clicks))
                break  # Disjoint feed pages give at most one calibration row per prefix.
    return rows


def optimize(policy, rows, loss_fn, args, rng):
    torch = policy.torch
    optimizer = torch.optim.AdamW((p for p in policy.model.parameters() if p.requires_grad),
                                  lr=args.learning_rate)
    updates, total_loss = 0, 0.0
    policy.model.train()
    for _ in range(args.epochs):
        order = list(range(len(rows)))
        rng.shuffle(order)
        for start in range(0, len(order), args.grad_accum):
            batch = order[start:start + args.grad_accum]
            optimizer.zero_grad()
            for i in batch:
                loss = loss_fn(rows[i])
                if not torch.isfinite(loss).item():
                    raise ValueError("Non-finite training loss")
                (loss / len(batch)).backward()
                total_loss += loss.item() / len(batch)
            torch.nn.utils.clip_grad_norm_(policy.model.parameters(), 1.0)
            optimizer.step()
            updates += 1
            if updates == 1 or updates % 10 == 0:
                print(json.dumps({"updates": updates, "mean_loss": total_loss / updates}), flush=True)
    return {"updates": updates, "mean_loss": total_loss / updates}


def replay(args, splits, feed_for):
    from t2p.teacher import ZhipuTeacher

    teacher = ZhipuTeacher(args.teacher_config) if args.teacher_config else None
    if teacher is None and (args.state_samples or args.reflection_samples):
        raise ValueError("--teacher-config is required to collect state or reflection supervision")
    users = splits["replay"]
    rng = random.Random(args.seed)
    refs = prefix_refs(users, args.limit, args.seed)
    failures, rows, reflections = [], [], []

    class StateTeacher:
        def infer_state(self, objective):
            return teacher.infer_state(objective, bind_preference_evidence=True)

    for i, (user, t) in enumerate(refs):
        feed = feed_for(users[user][:t])
        get_target = lambda: users[user][t]
        state_teacher = StateTeacher() if i < args.state_samples else None
        try:
            row = make_replay_case(feed, user, t, get_target, state_teacher)
        except (ValueError, RuntimeError, OSError) as exc:
            if state_teacher is None:
                raise
            failures.append({"mode": "state", "row": i, "error_type": type(exc).__name__})
            row = make_replay_case(feed, user, t, get_target)
        rows.append(row)
    memory = ReplayMemory(rows, users)
    if args.reflection_samples:
        attempted = 0
        for i, (user, t) in enumerate(refs):
            if t < 3:
                continue
            trajectory = trace(feed_for(users[user][:t]), memory, 0, rng)
            if not trajectory:
                continue
            attempted += 1
            try:
                target = teacher.infer_tendency(trajectory)
                parse_tendency(target, trajectory)
                reflections.append({"user": user, "split": "replay", "trajectory": trajectory, "target": target})
            except (ValueError, RuntimeError, OSError) as exc:
                failures.append({"mode": "reflection", "row": i, "error_type": type(exc).__name__})
            if attempted >= args.reflection_samples:
                break
    write_rows(args.output / "replay.jsonl", rows)
    write_rows(args.output / "reflections.jsonl", reflections)
    write_rows(args.output / "teacher_failures.jsonl", failures)
    return {"replay": len(rows), "state": sum(r["subjective_state"] is not None for r in rows),
            "action": sum(r["action"] is not None for r in rows), "reflection": len(reflections),
            "teacher_failures": len(failures)}


def train(args, splits, feed_for):
    from gc import collect

    rows = list(read_rows(args.replay_dir / "replay.jsonl"))
    memory = ReplayMemory(rows, splits["replay"])
    if args.command != "sft":
        adapter_info = read_json(args.adapter / "t2p_v2.json")
        if (adapter_info.get("protocol") != "t2p-v2" or adapter_info.get("rag_k") != args.rag_k
                or adapter_info.get("provenance") != args.provenance):
            raise ValueError("Use a v2 adapter trained with the same replay corpus, prior and RAG configuration")

    def save_policy(policy, path):
        policy.save(path)
        write_json(path / "t2p_v2.json", {"protocol": "t2p-v2", "rag_k": args.rag_k,
                                         "provenance": args.provenance})

    if args.command == "act":
        objective = read_json(args.objective)
        # Accept only fields that are part of the frozen policy input schema.
        objective = {k: objective[k] for k in ("history_items", "history_context", "sequence_prior", "page_context")}
        policy = QwenV2Policy(args.model, args.adapter, max_tokens=args.max_tokens)
        state = policy.state(objective)
        context = context_for(objective, state, memory, args.rag_k)
        probabilities, _ = policy.distributions(context)
        action = objective["page_context"]["legal_actions"][max(range(len(probabilities)), key=probabilities.__getitem__)]
        result = {"subjective_state": state, "action": action,
                  "retrieval_evidence_ids": [case["case_id"] for case in context["retrieved"]]}
        write_json(args.output / "action.json", result)
        return result
    if args.command == "evaluate":
        rng = random.Random(args.seed)
        sequences = splits[args.split]
        policy = QwenV2Policy(args.model, args.adapter, max_tokens=args.max_tokens)
        episodes = []
        for user, t in prefix_refs(sequences, args.limit, args.seed):
            feed = feed_for(sequences[user][:t])
            trajectory = trace(feed, memory, args.rag_k, rng, policy, greedy=True)
            target = sequences[user][t]
            chosen = trajectory[-1]["action"].get("item_id") if trajectory else None
            episodes.append({"user": user, "prefix_length": t, "target_item": target, "clicked_item": chosen,
                             "success": chosen == target, "reachable": feed.supervised_action(target) is not None,
                             "trajectory": trajectory})
        write_rows(args.output / "episodes.jsonl", episodes)
        hits = sum(row["success"] for row in episodes)
        return {"split": args.split, "episodes": len(episodes), "successes": hits,
                "success_rate": hits / len(episodes) if episodes else None,
                "reachable": sum(row["reachable"] for row in episodes)}

    reflections = list(read_rows(args.replay_dir / "reflections.jsonl"))
    if any(row.get("split") != "replay" or row.get("user") not in splits["replay"] for row in reflections):
        raise ValueError("Reflection supervision must come from replay users")
    supervised = list(examples(rows, reflections, memory, args.rag_k))
    modes = Counter(example["mode"] for example in supervised)
    if not all(modes.get(mode) for mode in ("state", "action", "reflection")):
        raise ValueError(f"Joint SFT/OPD replay requires all three supervision modes. Found {dict(modes)}")
    rng = random.Random(args.seed)
    if args.command == "sft":
        policy = QwenV2Policy(args.model, trainable=True, max_tokens=args.max_tokens)
        stats = optimize(policy, supervised, policy.supervised_loss, args, rng)
        save_policy(policy, args.output / "adapter")
        return {"examples": dict(modes), "rag_k": args.rag_k, **stats}

    adapter = args.adapter
    stats = []
    users = splits["replay"]
    fit_refs = prefix_refs(splits["fit"], args.calibration_limit, args.seed)
    check_refs = prefix_refs(splits["check"], args.calibration_limit, args.seed)
    config = CalibrationConfig(tuple(args.alpha_grid), args.min_samples, args.min_users, args.delta)
    for round_number in range(1, args.rounds + 1):
        folder = args.output / f"round_{round_number:03d}"
        folder.mkdir(parents=True, exist_ok=False)
        frozen = QwenV2Policy(args.model, adapter, max_tokens=args.max_tokens)
        trajectories, rules, proposals = [], set(), []
        for user, t in prefix_refs(users, args.rollouts, args.seed + round_number):
            trajectory = trace(feed_for(users[user][:t]), memory, args.rag_k, rng, frozen)
            if not trajectory:
                continue
            trajectories.append(trajectory)
            try:
                proposal = frozen.analyze(trajectory)
                rule = parse_tendency(proposal, trajectory)
            except ValueError:
                continue
            rules.add(rule)
            proposals.append({"trajectory_index": len(trajectories) - 1, "tendency": proposal})
        write_rows(folder / "trajectories.jsonl", trajectories)
        write_rows(folder / "tendencies.jsonl", proposals)
        fit = calibration_rows(splits["fit"], fit_refs, feed_for, frozen, memory, args.rag_k, rules) if rules else []
        check = calibration_rows(splits["check"], check_refs, feed_for, frozen, memory, args.rag_k, rules) if rules else []
        reports = calibrate(rules, fit, check, config)
        targets = list(make_targets(trajectories, reports))
        write_json(folder / "calibration.json", list(reports.values()))
        write_rows(folder / "distillation_targets.jsonl", targets)
        torch = frozen.torch
        del frozen
        collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        overview = {"round": round_number, "snapshot": str(adapter), "trajectories": len(trajectories),
                    "proposals": len(proposals), "fit_rows": len(fit), "check_rows": len(check),
                    "accepted_rules": sum(report["alpha"] > 0 for report in reports.values()), "targets": len(targets)}
        if targets:
            policy = QwenV2Policy(args.model, adapter, trainable=True, max_tokens=args.max_tokens)

            def loss(row):
                logits = policy.click_logits(row["context"])
                q = torch.tensor(row["target_distribution"], device=logits.device, dtype=logits.dtype)
                kl = torch.nn.functional.kl_div(logits.log_softmax(0), q, reduction="sum")
                return kl + args.replay_weight * policy.supervised_loss(rng.choice(supervised))

            overview.update(optimize(policy, targets, loss, args, rng))
            adapter = folder / "adapter"
            save_policy(policy, adapter)
            del policy
            collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        else:
            overview["skipped"] = "no calibrated distillation targets"
        overview["output_adapter"] = str(adapter)
        write_json(folder / "manifest.json", overview)
        print(json.dumps(overview), flush=True)
        stats.append(overview)
    return {"rounds": stats, "final_adapter": str(adapter), "rag_k": args.rag_k}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--source", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--seed", type=int, default=42)

    for name in ("replay", "sft", "opd", "evaluate", "act"):
        command = commands.add_parser(name)
        for flag in ("data", "prior", "output"):
            command.add_argument(f"--{flag}", type=Path, required=True)
        command.add_argument("--seed", type=int, default=42)
        if name == "replay":
            command.add_argument("--limit", type=int, default=1000)
            command.add_argument("--teacher-config", type=Path)
            command.add_argument("--state-samples", type=int, default=0)
            command.add_argument("--reflection-samples", type=int, default=0)
            continue
        command.add_argument("--model", required=True)
        command.add_argument("--replay-dir", type=Path, required=True)
        command.add_argument("--rag-k", type=int, default=5)
        command.add_argument("--max-tokens", type=int, default=8192)
        if name in ("sft", "opd"):
            command.add_argument("--epochs", type=int, default=1)
            command.add_argument("--grad-accum", type=int, default=8)
            command.add_argument("--learning-rate", type=float, default=2e-4 if name == "sft" else 1e-5)
        if name in ("opd", "evaluate", "act"):
            command.add_argument("--adapter", type=Path, required=True)
        if name == "act":
            command.add_argument("--objective", type=Path, required=True)
        if name == "opd":
            command.add_argument("--rounds", type=int, default=2)
            command.add_argument("--rollouts", type=int, default=100)
            command.add_argument("--calibration-limit", type=int, default=1000, help="0 uses all prefixes per split")
            command.add_argument("--alpha-grid", type=float, nargs="+", default=(0, 0.1, 0.25, 0.5))
            command.add_argument("--min-samples", type=int, default=20)
            command.add_argument("--min-users", type=int, default=10)
            command.add_argument("--delta", type=float, default=0.001)
            command.add_argument("--replay-weight", type=float, default=0.1)
        if name == "evaluate":
            command.add_argument("--split", choices=("val", "test"), default="val")
            command.add_argument("--limit", type=int, default=50)
    args = parser.parse_args()

    if args.command == "prepare":
        if args.source.resolve() == args.output.resolve():
            parser.error("Use a separate output directory for v2 splits")
        if args.output.exists() and any(args.output.iterdir()):
            parser.error("Choose an empty or new output directory")
        print(json.dumps(prepare_splits(args.source, args.output, args.seed)))
        return
    from t2p.prior import PriorPredictor, sequence_fingerprint

    if args.command == "opd" and (args.rounds < 1 or args.rollouts < 1 or args.replay_weight <= 0):
        parser.error("OPD requires positive rounds, rollouts and replay weight")
    if args.command in ("sft", "opd") and min(args.epochs, args.grad_accum) < 1:
        parser.error("Epochs and gradient accumulation must be positive")
    if any(getattr(args, flag, 0) < 0 for flag in ("limit", "calibration_limit", "rag_k",
                                                   "state_samples", "reflection_samples")):
        parser.error("Sample limits and RAG k must be nonnegative")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose an empty or new output directory")
    splits = {name: read_json(args.data / f"{name}_sequences.json") for name in SPLITS}
    validate_splits(splits)
    prior = PriorPredictor(args.prior)
    if prior.training_sequences_sha256 != sequence_fingerprint(splits["replay"]):
        parser.error("Train the GRU on the v2 replay split before running this command")
    provenance = {"prior_sha256": hashlib.sha256(args.prior.read_bytes()).hexdigest(),
                  "replay_users_and_sequences_sha256": sequence_fingerprint(splits["replay"])}
    if args.command != "replay":
        manifest = read_json(args.replay_dir / "manifest.json")
        if manifest.get("protocol") != "t2p-v2" or manifest.get("provenance") != provenance:
            parser.error("Replay must come from the same v2 replay split and GRU checkpoint")
        args.provenance = {**provenance,
                           "replay_sha256": hashlib.sha256((args.replay_dir / "replay.jsonl").read_bytes()).hexdigest()}
    items = read_json(args.data / "items.json")

    def feed_for(history):
        return Feed(history, prior, items)

    result = replay(args, splits, feed_for) if args.command == "replay" else train(args, splits, feed_for)
    write_json(args.output / "manifest.json",
               {"protocol": "t2p-v2", "stage": args.command, "provenance": provenance, **result})
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
