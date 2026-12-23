"""Run causal replay, joint SFT and behavior-calibrated OPD."""
import argparse
import hashlib
import json
import math
import os
import random
import shutil
import sys
from copy import copy
from tempfile import NamedTemporaryFile, TemporaryDirectory
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from itertools import combinations

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from t2p.data import write_json
from t2p.protocol import (
    SPLITS, UNKNOWN_STATE, CalibrationConfig, Feed, ReplayMemory, Tendency, calibrate, click_items,
    make_replay_case, make_targets, parse_tendency, prefix_refs, prepare_splits,
    read_json, read_rows, trajectory_id, validate_splits, validate_timestamps, write_rows,
)
from t2p.policy import QwenPolicy, context_for, screenshot
from t2p.websim import WebSimError, WebSimFeed, WebSimSession


class ValidationCoverageError(RuntimeError):
    pass


def candidate_distributions(policy, objective, memory, rag_k, count, exclude_user=None):
    candidates = policy.sample_states(objective, count)
    for candidate in candidates:
        context = context_for(objective, candidate["state"], memory, rag_k, exclude_user=exclude_user)
        actions, candidate["click_probabilities"] = policy.distributions(context)
        candidate["retrieved"] = context["retrieved"]
        candidate["memory_mode"] = context.get("memory_mode","legacy")
        candidate["action"] = objective["page_context"]["legal_actions"][
            max(range(len(actions)), key=actions.__getitem__)]
    return candidates


def state_diagnostics(candidates):
    candidates = [candidate for candidate in candidates if not candidate.get("fallback")]
    distances = [0.5 * math.fsum(abs(p - q) for p, q in zip(a["click_probabilities"], b["click_probabilities"]))
                 for a, b in combinations(candidates, 2)]
    return {"effective_states": len(candidates),
            "mean_pairwise_click_tv": math.fsum(distances) / len(distances) if distances else None,
            "max_pairwise_click_tv": max(distances, default=None)}


def prefix_feed(feed_for, sequences, user, t):
    history = sequences[user][:t]
    at_prefix = getattr(feed_for, "at_prefix", None)
    return at_prefix(history, user, t) if at_prefix else feed_for(history)


def trace(feed, memory, rag_k, rng, policy=None, greedy=False, state_samples=0, exclude_user=None):
    with feed:
        trajectory = []
        page_index = 0
        for step in range(1, feed.max_steps + 1):
            objective = feed.objective(page_index)
            legal = objective["page_context"]["legal_actions"]
            if not legal:
                break
            state = policy.state(objective) if policy else UNKNOWN_STATE
            context = context_for(objective, state, memory, rag_k, exclude_user=exclude_user)
            if policy:
                probabilities, clicks = policy.distributions(context)
            else:
                probabilities = [1 / len(legal)] * len(legal)
                clicks = [1 / len(click_items(objective))] * len(click_items(objective))
            index = (max(range(len(legal)), key=probabilities.__getitem__) if greedy else
                     rng.choices(range(len(legal)), weights=probabilities)[0])
            action = legal[index]
            clicked = action["type"] == "CLICK_ITEM"
            event = {"step": step, "context": context, "action": action, "click_probabilities": clicks,
                               "feedback": {"result": "item_opened" if clicked else "navigated",
                                            "done": clicked}}
            if policy and state_samples:
                candidates = candidate_distributions(policy, objective, memory, rag_k, state_samples, exclude_user)
                event["state_candidates"] = candidates
                event["state_diagnostics"] = state_diagnostics(candidates)
            trajectory.append(event)
            if clicked:
                feed.click(action)
                break
            page_index += 1
        return trajectory


def examples(rows, reflections, memory, rag_k):
    for row in rows:
        objective, state, action = row["objective_state"], row["subjective_state"], row["action"]
        source = {"case_id": row["case_id"], "page_version": objective["page_context"]["page_version"]}
        if state is not None:
            yield {"mode": "state", "objective": objective, "target": state, "source": source}
        if action is not None:
            yield {"mode": "action", "context": context_for(objective, state or UNKNOWN_STATE, memory, rag_k,
                                                           exclude=row["case_id"], exclude_user=row["user"]),
                   "target": action, "source": source}
    for row in reflections:
        if row["target"] != {}:
            parse_tendency(row["target"], row["trajectory"])
        yield {"mode": "reflection", "trajectory": row["trajectory"], "target": row["target"],
               "source": {"page_versions": [event["context"]["objective"]["page_context"]["page_version"]
                                            for event in row["trajectory"]]}}


def mixed_examples(supervised, proportions, rng):
    modes = ("state", "action", "reflection")
    pools = {mode: [row for row in supervised if row["mode"] == mode] for mode in modes}
    if proportions == "empirical":
        return supervised
    weights = [float(value) for value in proportions.split(",")]
    if len(weights) != len(modes) or any(not math.isfinite(w) or w <= 0 for w in weights):
        raise ValueError("Task mix must be empirical or three positive weights for state, action, reflection")
    counts = [max(1, round(len(supervised) * weight / sum(weights))) for weight in weights]
    mixed = []
    for mode, count in zip(modes, counts):
        pool = pools[mode]
        mixed.extend(rng.sample(pool, count) if count <= len(pool) else
                     pool + rng.choices(pool, k=count - len(pool)))
    return mixed


def validate_policy(policy, sequences, refs, feed_for, memory, rag_k, state_samples=1):
    states, items = Counter(), Counter()
    losses, entropy = [], []
    legal_count = pages = 0
    for user, t in refs:
        feed = prefix_feed(feed_for, sequences, user, t)
        with feed:
            frozen = []
            for index in range(feed.max_steps):
                objective = feed.objective(index)
                selectable = click_items(objective)
                if not selectable:
                    continue
                candidates = candidate_distributions(policy, objective, memory, rag_k, state_samples,
                                                     exclude_user=user)
                marginal = [sum(c["weight"] * c["click_probabilities"][i] for c in candidates)
                            for i in range(len(selectable))]
                for candidate in candidates:
                    states[candidate["state"]["latent_intent"]["type"]] += candidate["weight"]
                items.update(dict(zip(selectable, marginal)))
                entropy.append(-sum(p * math.log(max(p, 1e-30)) for p in marginal))
                page = objective["page_context"]
                visible = {(card["item_id"], card["bbox_id"]) for card in page["visible_items"]}
                legal_count += all(c["action"] in page["legal_actions"] and
                                   (c["action"]["type"] != "CLICK_ITEM" or
                                    (c["action"]["item_id"], c["action"]["bbox_id"]) in visible)
                                   for c in candidates)
                pages += 1
                frozen.append((selectable, marginal))
        target = sequences[user][t]
        for selectable, marginal in frozen:
            if target in selectable:
                losses.append(-math.log(max(marginal[selectable.index(target)], 1e-30)))
                break
    return {"visible_targets": len(losses), "next_item_nll": math.fsum(losses) / len(losses) if losses else None,
            "state_intent_distribution": {key: value / pages for key, value in states.items()},
            "click_distribution": {key: value / pages for key, value in items.items()},
            "mean_click_entropy": math.fsum(entropy) / pages if pages else None,
            "legal_action_rate": legal_count / pages if pages else None, "pages": pages}


def choose_adapter(choices, train_candidate, validation, save_policy, destination, require_validation=False):
    """Select on validation NLL among candidates that take legal actions."""
    from gc import collect

    scores = []
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".validation-", dir=destination.parent) as tmp:
        for index, choice in enumerate(choices):
            policy, stats = train_candidate(choice)
            policy.model.eval()
            metrics = validation(policy)
            save_policy(policy, Path(tmp) / str(index))
            scores.append({"choice": choice, "training": stats, "validation": metrics})
            torch = policy.torch
            del policy
            collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        ranked = [(result["validation"]["next_item_nll"], index)
                  for index, result in enumerate(scores)
                  if result["validation"]["next_item_nll"] is not None
                  and result["validation"]["legal_action_rate"] == 1.0]
        if (require_validation or len(choices) > 1) and not ranked:
            write_json(destination.parent / f"{destination.name}_validation_candidates.json", scores)
            raise ValidationCoverageError("No candidate had validation targets and fully legal actions")
        index = min(ranked)[1] if ranked else 0
        shutil.copytree(Path(tmp) / str(index), destination)
    return {**scores[index]["training"], "selected": scores[index]["choice"],
            "validation": scores[index]["validation"], "validation_candidates": scores}


def optimize_opd(policy, targets, supervised, args, rng, eta, replay_weight):
    torch = policy.torch

    def loss(row):
        objective = row["context"]["objective"]
        candidates = row["state_candidates"]
        for index, candidate in enumerate(candidates):
            weight = row["target_state_weights"][index]
            if len(candidates) > 1 and eta:
                yield eta * weight * policy.supervised_loss(
                    {"mode": "state", "objective": objective, "target": candidate["state"]},
                    reduction="sum")
            context = {"objective": objective, "state": candidate["state"],
                       "retrieved": candidate["retrieved"], "memory_mode": candidate.get("memory_mode","legacy")}
            logits = policy.click_logits(context)
            q = torch.tensor(row["target_conditional_clicks"][index], device=logits.device, dtype=logits.dtype)
            yield weight * torch.nn.functional.kl_div(logits.log_softmax(0), q, reduction="sum")
        yield replay_weight * policy.supervised_loss(rng.choice(supervised))

    return optimize(policy, targets, loss, args, rng)


def fit_opd_adapter(args, snapshot, targets, supervised, choices, validation, save_policy,
                    destination, seed, epochs=None):
    import torch

    budget = copy(args)
    if epochs is not None:
        budget.epochs = epochs

    def train_candidate(weights):
        eta, replay_weight = weights
        torch.manual_seed(seed)
        policy = QwenPolicy(args.model, snapshot, trainable=True, max_tokens=args.max_tokens)
        stats = optimize_opd(policy, targets, supervised, budget, random.Random(seed), eta, replay_weight)
        return policy, stats

    result = choose_adapter(choices, train_candidate, validation, save_policy, destination,
                            require_validation=args.compare and any(eta > 0 for eta, _ in choices))
    return {**result, "adapter": str(destination), "target_pages": len(targets),
            "multi_state_target_pages": sum(len(row["state_candidates"]) > 1 for row in targets),
            "epochs": budget.epochs, "grad_accum": budget.grad_accum, "seed": seed}


def target_key(row):
    return (row["trajectory_index"], row["step"], row["context"]["objective"]["page_context"]["page_version"])


def comparison_panel(targets, fixed_targets, limit):
    """Prefer a panel usable by both rule sources, and lock it before training."""
    fixed_keys = {target_key(row) for row in fixed_targets}
    overlap = [row for row in targets if target_key(row) in fixed_keys]
    choices = overlap or targets
    return [target_key(row) for row in sorted(choices, key=lambda row: (
        len(row["state_candidates"]) < 2, row["step"], row["trajectory_index"]))[:limit]]


def match_panel(targets, keys):
    by_key = {target_key(row): row for row in targets}
    return [by_key[key] for key in keys] if all(key in by_key for key in keys) else []


def calibration_rows(sequences, refs, feed_for, policy, memory, rag_k, rules, state_samples=3,
                     page_budget=None, diagnostics=None):
    rows = []
    visible_prefixes = visible_pages = pages = 0
    for processed, (user, t) in enumerate(refs, 1):
        feed = prefix_feed(feed_for, sequences, user, t)
        with feed:
            comparable = []
            for index in range(min(feed.max_steps, page_budget or feed.max_steps)):
                objective = feed.objective(index)
                if click_items(objective):
                    comparable.append((objective, any(1 in (rule.mask(objective) or ()) for rule in rules)))
            frozen = [(objective, candidate_distributions(policy, objective, memory, rag_k, state_samples, user)
                       if relevant else None) for objective, relevant in comparable]
        target = sequences[user][t]  # All pages, states, retrievals and probabilities are frozen first.
        visibility = [target in click_items(objective) for objective, _ in frozen]
        pages += len(frozen)
        visible_pages += sum(visibility)
        visible_prefixes += any(visibility)
        for (objective, candidates), visible in zip(frozen, visibility):
            if visible and candidates:
                rows.append((user, objective, target, candidates))
                break  # Disjoint feed pages give at most one calibration row per prefix.
        if processed == 1 or processed % 5 == 0 or processed == len(refs):
            print(json.dumps({"stage": "calibration", "processed": processed, "total": len(refs),
                              "visible_targets": len(rows)}), flush=True)
    if diagnostics is not None:
        diagnostics.update(prefixes=len(refs), visible_prefixes=visible_prefixes,
                           next_item_visible_prefix_rate=rate(visible_prefixes, len(refs)),
                           pages=pages, visible_pages=visible_pages,
                           next_item_visible_page_rate=rate(visible_pages, pages),
                           visible_rows_with_candidate_distributions=len(rows))
    return rows


def rate(numerator, denominator):
    return numerator / denominator if denominator else None


def rollout_diagnostics(trajectories, reports, targets, trained=False):
    confirmed = [rule for rule, report in reports.items() if report["alpha"] > 0]
    selected = {(row["trajectory_index"], row["step"]) for row in targets}
    by_step = {}
    for index, trajectory in enumerate(trajectories):
        for event in trajectory:
            step = event["step"]
            row = by_step.setdefault(step, {"visited_pages": 0, "applicable_pages": 0, "update_pages": 0})
            row["visited_pages"] += 1
            objective = event["context"]["objective"]
            row["applicable_pages"] += any(rule.supported(objective, event.get("state_candidates"))
                                           for rule in confirmed)
            row["update_pages"] += trained and (index, step) in selected
    for row in by_step.values():
        row["rule_applicability_rate"] = rate(row["applicable_pages"], row["visited_pages"])
        row["update_page_rate"] = rate(row["update_pages"], row["visited_pages"])
    return by_step


def navigation_metrics(episodes):
    eligible = started = reached = actions = nav_actions = 0
    for episode in episodes:
        trajectory = episode["trajectory"]
        actions += len(trajectory)
        nav_actions += sum(event["action"]["type"] == "NAVIGATE" for event in trajectory)
        if not episode["navigation_required"]:
            continue
        eligible += 1
        started += bool(trajectory and trajectory[0]["action"]["type"] == "NAVIGATE")
        reached += any(episode["target_item"] in click_items(event["context"]["objective"])
                       for event in trajectory[1:])
    return {"navigation_required_episodes": eligible, "navigation_started": started,
            "navigation_target_page_reached": reached, "navigation_start_rate": rate(started, eligible),
            "navigation_reach_rate": rate(reached, eligible), "navigation_actions": nav_actions,
            "navigation_action_rate": rate(nav_actions, actions)}


def evaluate_adapter(args, adapter, sequences, refs, feed_for, memory, output):
    policy = QwenPolicy(args.model, adapter, max_tokens=args.max_tokens)
    policy.torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    episodes = []
    for user, t in refs:
        feed = prefix_feed(feed_for, sequences, user, t)
        trajectory = trace(feed, memory, args.rag_k, rng, policy, greedy=True, exclude_user=user)
        target = sequences[user][t]
        chosen = trajectory[-1]["action"].get("item_id") if trajectory else None
        if isinstance(feed, WebSimFeed):
            with prefix_feed(feed_for, sequences, user, t) as observed:
                expected = observed.supervised_action(target)
        else:
            expected = feed.supervised_action(target)
        episodes.append({"user": user, "prefix_length": t, "target_item": target, "clicked_item": chosen,
                         "success": chosen == target, "reachable": expected is not None,
                         "navigation_required": bool(expected and expected["type"] == "NAVIGATE"),
                         "trajectory": trajectory})
    write_rows(output / "episodes.jsonl", episodes)
    hits = sum(row["success"] for row in episodes)
    metrics = validate_policy(policy, sequences, refs, feed_for, memory, args.rag_k, args.validation_states)
    return {"episodes": len(episodes), "successes": hits, "success_rate": rate(hits, len(episodes)),
            "reachable": sum(row["reachable"] for row in episodes),
            "test_next_item_visible_rate": rate(metrics["visible_targets"], len(episodes)),
            **metrics, **navigation_metrics(episodes)}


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
                terms = loss_fn(rows[i])
                with torch.autograd.graph.save_on_cpu(pin_memory=policy.device.type == "cuda"):
                    for loss in (terms,) if torch.is_tensor(terms) else terms:
                        if not torch.isfinite(loss).item():
                            raise ValueError("Non-finite training loss")
                        (loss / len(batch)).backward()
                        total_loss += loss.item() / len(batch)
            torch.nn.utils.clip_grad_norm_(policy.model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            updates += 1
            if updates == 1 or updates % 10 == 0:
                print(json.dumps({"updates": updates, "mean_loss": total_loss / updates}), flush=True)
    return {"updates": updates, "mean_loss": total_loss / updates}


def replay(args, splits, feed_for):
    from t2p import teacher as teacher_api

    teacher_class = getattr(teacher_api, "Teacher", None) or teacher_api.ZhipuTeacher
    teacher_config = read_json(args.teacher_config) if args.teacher_config else {}
    key_names = teacher_config.get("env_keys")
    if key_names:
        teacher = teacher_api.ParallelReplayTeacher(args.teacher_config, key_names)
    else:
        teacher = teacher_class(args.teacher_config) if args.teacher_config else None
    if teacher is None and (args.state_samples or args.reflection_samples):
        raise ValueError("--teacher-config is required to collect state or reflection supervision")
    users = splits["replay"]
    rng = random.Random(args.seed)
    refs = prefix_refs(users, args.limit, args.seed)
    failures, rows, reflections = [], [], []
    args.output.mkdir(parents=True, exist_ok=True)
    partial = args.output / "replay.partial.jsonl"
    if partial.exists():
        rows = list(read_rows(partial))
        if [(row["user"], row["prefix_length"]) for row in rows] != refs[:len(rows)]:
            raise ValueError("Partial replay does not match the requested prefix sample")
        if any(row["objective_state"]["page_context"].get("websim") != args.websim_settings for row in rows):
            raise ValueError("Use a new output directory when changing the replay environment")

    def capture(page):
        from io import BytesIO

        out = BytesIO()
        screenshot(page).save(out, format="PNG")
        data = out.getvalue()
        sha = hashlib.sha256(data).hexdigest()
        relative = Path("screenshots") / f"{sha}.png"
        path = args.output / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
                handle.write(data)
            os.replace(handle.name, path)
        return {"path": relative.as_posix(), "sha256": sha}

    class StateTeacher:
        def infer_state(self, objective):
            return teacher.infer_state(objective, bind_preference_evidence=True)

    def record_failure(mode, row, error):
        failure = {"mode": mode, "row": row, "error_type": type(error).__name__}
        if isinstance(error, teacher_api.TeacherHTTPError):
            failure["http_status"] = error.status
        failures.append(failure)

    def build_case(pair):
        i, (user, t) = pair
        feed = prefix_feed(feed_for, users, user, t)
        get_target = lambda: users[user][t]
        state_teacher = StateTeacher() if i < args.state_samples else None
        with feed:
            try:
                row = make_replay_case(feed, user, t, get_target, state_teacher, capture)
            except (ValueError, RuntimeError, OSError) as exc:
                if state_teacher is None or isinstance(exc, WebSimError):
                    raise
                record_failure("state", i, exc)
                row = make_replay_case(feed, user, t, get_target, capture=capture)
        return row

    workers = teacher.workers if key_names else (
        max(1, int(os.environ.get("T2P_TEACHER_WORKERS", "8"))) if teacher else 1
    )
    with ThreadPoolExecutor(max_workers=workers) as pool, partial.open("a") as checkpoint:
        for row in pool.map(build_case, enumerate(refs[len(rows):], len(rows))):
            rows.append(row)
            checkpoint.write(json.dumps(row, ensure_ascii=False) + "\n")
            checkpoint.flush()
            if len(rows) == 1 or len(rows) % 25 == 0 or len(rows) == len(refs):
                print(json.dumps({"stage": "replay", "completed": len(rows), "total": len(refs)}), flush=True)
    memory = ReplayMemory(rows, users)
    if args.reflection_samples:
        jobs = []
        for i, (user, t) in enumerate(refs):
            if t < 3:
                continue
            trajectory = trace(prefix_feed(feed_for, users, user, t), memory, 0, rng)
            if trajectory:
                jobs.append((i, user, trajectory))
            if len(jobs) == args.reflection_samples:
                break

        def reflect(job):
            i, user, trajectory = job
            try:
                target = teacher.infer_tendency(trajectory)
                if target != {}:
                    parse_tendency(target, trajectory)
                return {"user": user, "split": "replay", "trajectory": trajectory, "target": target}
            except (ValueError, RuntimeError, OSError) as exc:
                record_failure("reflection", i, exc)
                return None

        with ThreadPoolExecutor(max_workers=workers if key_names else 1) as pool:
            reflections = [result for result in pool.map(reflect, jobs) if result is not None]
    write_rows(args.output / "replay.jsonl", rows)
    write_rows(args.output / "trajectory_index.jsonl",
               ({"trajectory_id": trajectory_id(user),
                 "origin": "simulated", "positions": [{"position": row["prefix_length"], "case_id": row["case_id"]}
                                                      for row in sequence]}
                for user, sequence in memory.by_user.items()))
    write_rows(args.output / "reflections.jsonl", reflections)
    write_rows(args.output / "teacher_failures.jsonl", sorted(failures, key=lambda row: (row["mode"], row["row"])))
    partial.unlink(missing_ok=True)
    return {"replay": len(rows), "state": sum(r["subjective_state"] is not None for r in rows),
            "action": sum(r["action"] is not None for r in rows), "reflection": len(reflections),
            "teacher_failures": len(failures)}


def train(args, splits, feed_for):
    from gc import collect

    rows = list(read_rows(args.replay_dir / "replay.jsonl"))
    mode = "dual-v1" if args.command=="sft" else read_json(args.adapter/"t2p_v2.json").get("memory_mode","legacy")
    memory = ReplayMemory(rows, splits["replay"],mode=mode)
    if args.command != "sft":
        adapter_info = read_json(args.adapter / "t2p_v2.json")
        if (adapter_info.get("protocol") != "t2p-v2" or adapter_info.get("rag_k") != args.rag_k
                or adapter_info.get("provenance") != args.provenance):
            raise ValueError("Use a v2 adapter trained with the same replay corpus, prior and RAG configuration")

    def save_policy(policy, path):
        policy.save(path)
        write_json(path / "t2p_v2.json", {"protocol": "t2p-v2", "memory_mode": mode, "rag_k": args.rag_k,
                                         "provenance": args.provenance})

    if args.command == "act":
        objective = read_json(args.objective)
        owner = objective.get("user_id", objective.get("user"))
        if owner is not None and args.user_id is not None and str(owner) != args.user_id:
            raise ValueError("Conflicting retrieval user IDs in the objective and command line")
        owner = args.user_id if args.user_id is not None else str(owner) if owner is not None else None
        objective = objective.get("objective_state", objective)
        # Accept only fields that are part of the frozen policy input schema.
        objective = {k: objective[k] for k in ("history_items", "history_context", "sequence_prior", "page_context")}
        policy = QwenPolicy(args.model, args.adapter, max_tokens=args.max_tokens)
        state = policy.state(objective)
        context = context_for(objective, state, memory, args.rag_k if owner is not None else 0,
                              exclude_user=owner)
        probabilities, _ = policy.distributions(context)
        action = objective["page_context"]["legal_actions"][max(range(len(probabilities)), key=probabilities.__getitem__)]
        result = {"subjective_state": {k: v for k, v in state.items() if k != "evidence_ids"}, "action": action,
                  "evidence_ids": state.get("evidence_ids", []),
                  "retrieval_evidence_ids": [case["case_id"] for case in context["retrieved"]]}
        write_json(args.output / "action.json", result)
        return result
    if args.command == "evaluate":
        sequences = splits[args.split]
        metrics = evaluate_adapter(args, args.adapter, sequences, prefix_refs(sequences, args.limit, args.seed),
                                   feed_for, memory, args.output)
        return {"split": args.split, **metrics}

    reflections = list(read_rows(args.replay_dir / "reflections.jsonl"))
    if any(row.get("split") != "replay" or row.get("user") not in splits["replay"] for row in reflections):
        raise ValueError("Reflection supervision must come from replay users")
    supervised = list(examples(rows, reflections, memory, args.rag_k))
    modes = Counter(example["mode"] for example in supervised)
    if not all(modes.get(mode) for mode in ("state", "action", "reflection")):
        raise ValueError(f"Joint SFT/OPD replay requires all three supervision modes. Found {dict(modes)}")
    rng = random.Random(args.seed)
    validation_refs = prefix_refs(splits["val"], args.validation_limit, args.seed)

    def validation(policy):
        policy.torch.manual_seed(args.seed)
        return validate_policy(policy, splits["val"], validation_refs, feed_for, memory,
                               args.rag_k, args.validation_states)

    if args.command == "sft":
        def train_candidate(mix):
            import torch

            torch.manual_seed(args.seed)
            candidate_rng = random.Random(args.seed)
            selected = mixed_examples(supervised, mix, candidate_rng)
            policy = QwenPolicy(args.model, trainable=True, max_tokens=args.max_tokens)
            stats = optimize(policy, selected, policy.supervised_loss, args, candidate_rng)
            write_rows(args.output / f"sft_sources_{args.task_mix_grid.index(mix):02d}.jsonl",
                       ({"mode": row["mode"], **row["source"]} for row in selected))
            return policy, {**stats, "sampled_examples": dict(Counter(row["mode"] for row in selected))}

        stats = choose_adapter(args.task_mix_grid, train_candidate, validation, save_policy,
                               args.output / "adapter")
        return {"examples": dict(modes), "rag_k": args.rag_k, **stats}

    adapter = args.adapter
    stats = []
    users = splits["replay"]
    fit_refs = prefix_refs(splits["fit"], args.calibration_limit, args.seed)
    check_refs = prefix_refs(splits["check"], args.calibration_limit, args.seed)
    if args.calibration_prefixes:
        sample = read_json(args.calibration_prefixes)
        fit_refs = validate_refs(sample["fit"], splits["fit"])
        check_refs = validate_refs(sample["check"], splits["check"])
    config = CalibrationConfig(tuple(args.alpha_grid), args.min_samples, args.min_users, args.delta)
    fixed_rule = Tendency("CONTINUE", 3, 2)
    comparison = {"fixed_rule": {"direction": "CONTINUE", "window": 3, "min_count": 2},
                  "seed": args.seed, "replay_weight": args.replay_weight, "arms": {}, "panel": []}
    if args.compare:
        shared_refs = (validate_refs(read_json(args.rollout_prefixes), users) if args.rollout_prefixes
                       else prefix_refs(users, args.rollouts, args.seed + 1))
        if len(shared_refs) != args.rollouts:
            raise ValueError("Comparison requires the requested number of fixed rollout prefixes")
        test_refs = prefix_refs(splits["test"], args.comparison_test_limit, args.seed)
        write_json(args.output / "comparison_prefixes.json", {
            name: [{"user": user, "prefix_length": t} for user, t in refs]
            for name, refs in {"rollout": shared_refs, "fit": fit_refs, "check": check_refs,
                               "validation": validation_refs, "test": test_refs}.items()
        })
    for round_number in range(1, args.rounds + 1):
        folder = args.output / f"round_{round_number:03d}"
        folder.mkdir(parents=True, exist_ok=False)
        frozen = QwenPolicy(args.model, adapter, max_tokens=args.max_tokens)
        frozen.torch.manual_seed(args.seed + round_number)
        trajectories, rules, proposals = [], set(), []
        refs = prefix_refs(users, args.rollouts, args.seed + round_number)
        if args.rollout_prefixes:
            refs = validate_refs(read_json(args.rollout_prefixes), users)
            if len(refs) != args.rollouts:
                raise ValueError("Rollout manifest must contain the requested number of prefixes")
        if args.compare:
            refs = shared_refs
        for user, t in refs:
            trajectory = trace(prefix_feed(feed_for, users, user, t), memory, args.rag_k, rng,
                               frozen, state_samples=args.state_candidates, exclude_user=user)
            if not trajectory and not args.compare:
                continue
            trajectories.append(trajectory)
            with (folder / "trajectories.jsonl").open("a") as handle:
                handle.write(json.dumps(trajectory, ensure_ascii=False) + "\n")
            print(json.dumps({"stage": "opd_rollout", "completed": len(trajectories),
                              "proposals": len(proposals)}), flush=True)
            try:
                proposal = frozen.analyze(trajectory)
                rule = parse_tendency(proposal, trajectory)
            except ValueError:
                continue
            rules.add(rule)
            proposals.append({"trajectory_index": len(trajectories) - 1, "tendency": proposal})
            with (folder / "tendencies.jsonl").open("a") as handle:
                handle.write(json.dumps(proposals[-1], ensure_ascii=False) + "\n")
        write_rows(folder / "trajectories.jsonl", trajectories)
        write_rows(folder / "tendencies.jsonl", proposals)
        calibrated_rules = rules | {fixed_rule} if args.compare and round_number == 1 else rules
        fit_diagnostics, check_diagnostics = {}, {}
        print(json.dumps({"stage": "fit", "prefixes": len(fit_refs), "rules": len(calibrated_rules)}), flush=True)
        fit = calibration_rows(splits["fit"], fit_refs, feed_for, frozen, memory, args.rag_k,
                               calibrated_rules, args.state_candidates, args.calibration_page_budget, fit_diagnostics)
        print(json.dumps({"stage": "check", "prefixes": len(check_refs)}), flush=True)
        check = calibration_rows(splits["check"], check_refs, feed_for, frozen, memory, args.rag_k,
                                 calibrated_rules, args.state_candidates, args.calibration_page_budget, check_diagnostics)
        all_reports = calibrate(calibrated_rules, fit, check, config)
        reports = {rule: all_reports[rule] for rule in rules}
        targets = list(make_targets(trajectories, reports))
        write_json(folder / "calibration.json", list(all_reports.values()))
        write_json(folder / "calibration_diagnostics.json", {"fit": fit_diagnostics, "check": check_diagnostics})
        write_rows(folder / "distillation_targets.jsonl", targets)
        torch = frozen.torch
        del frozen
        collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        overview = {"round": round_number, "snapshot": str(adapter), "trajectories": len(trajectories),
                    "proposals": len(proposals), "fit_rows": len(fit), "check_rows": len(check),
                    "accepted_rules": sum(report["alpha"] > 0 for report in reports.values()), "targets": len(targets)}
        selected_targets = targets
        if args.compare:
            if round_number == 1:
                fixed_targets = list(make_targets(trajectories, {fixed_rule: all_reports[fixed_rule]}))
                comparison["panel"] = comparison_panel(targets, fixed_targets, args.compare_pages)
                write_rows(folder / "fixed_distillation_targets.jsonl", fixed_targets)
            selected_targets = match_panel(targets, comparison["panel"])
        if selected_targets:
            print(json.dumps({"stage": "opd_update", "targets": len(targets)}), flush=True)
            choices = [(eta, replay_weight) for eta in args.state_weight_grid
                       for replay_weight in args.replay_weight_grid]
            seed = args.seed + round_number
            if args.compare:
                choices = [(0.0, args.replay_weight)]
                if round_number == 1:
                    arms = comparison["arms"]
                    try:
                        if any(len(row["state_candidates"]) > 1 for row in selected_targets):
                            arms["joint"] = fit_opd_adapter(
                                args, adapter, selected_targets, supervised,
                                [(eta, args.replay_weight) for eta in args.joint_state_weight_grid],
                                validation, save_policy, folder / "joint_adapter", seed)
                        else:
                            arms["joint"] = {"skipped": "locked panel has no multi-state pages"}
                    except ValidationCoverageError as exc:
                        arms["joint"] = {"skipped": str(exc), "candidate_metrics": str(
                            folder / "joint_adapter_validation_candidates.json")}
                    shared_fixed = match_panel(fixed_targets, comparison["panel"])
                    if shared_fixed:
                        arms["fixed_rule"] = fit_opd_adapter(
                            args, adapter, shared_fixed, supervised, choices,
                            validation, save_policy, folder / "fixed_adapter", seed)
                        arms["fixed_rule"]["identical_to_student_targets"] = shared_fixed == selected_targets
                    else:
                        arms["fixed_rule"] = {"skipped": "no shared pages after rule confirmation"}
                    if args.rounds > 1:
                        arms["single_round"] = fit_opd_adapter(
                            args, adapter, selected_targets, supervised, choices,
                            validation, save_policy, folder / "single_round_adapter", seed,
                            epochs=args.epochs * args.rounds)
            overview.update(fit_opd_adapter(args, adapter, selected_targets, supervised, choices,
                                            validation, save_policy, folder / "adapter", seed))
            adapter = folder / "adapter"
        else:
            overview["skipped"] = ("no applicable targets on the locked comparison panel"
                                   if args.compare else "no calibrated distillation targets")
        overview["rollout_diagnostics"] = rollout_diagnostics(trajectories, reports, selected_targets,
                                                              trained=bool(overview.get("updates")))
        overview["output_adapter"] = str(adapter)
        write_json(folder / "manifest.json", overview)
        print(json.dumps(overview), flush=True)
        stats.append(overview)
        if args.compare and not selected_targets:
            break
    result = {"rounds": stats, "final_adapter": str(adapter), "rag_k": args.rag_k}
    if args.compare:
        arms = comparison["arms"]
        first = stats[0]
        first_arm_fields = ("adapter", "selected", "updates", "target_pages", "multi_state_target_pages",
                            "epochs", "grad_accum", "seed", "validation")
        arms["item_only"] = {key: first[key] for key in first_arm_fields if key in first}
        if "skipped" in first:
            arms["item_only"]["skipped"] = first["skipped"]
        total = sum(row.get("updates", 0) for row in stats)
        single = arms.get("single_round", {})
        arms["multi_round"] = {"updates": total, "adapter": str(adapter), "validation": stats[-1].get("validation"),
                               "complete": len(stats) == args.rounds and all(row.get("updates") for row in stats),
                               "matched_optimizer_budget": total == single.get("updates")}
        for name in ("fixed_rule", "joint"):
            if arms.get(name, {}).get("updates"):
                arms[name]["matched_optimizer_budget"] = arms[name]["updates"] == first["updates"]
        write_json(args.output / "comparison.json", comparison)
        for name, arm in arms.items():
            if not arm.get("updates") or not arm.get("matched_optimizer_budget", True):
                continue
            output = args.output / "comparison_test" / name
            arm["test"] = evaluate_adapter(args, Path(arm["adapter"]), splits["test"], test_refs,
                                           feed_for, memory, output)
            collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            write_json(args.output / "comparison.json", comparison)
        result["comparison"] = comparison
    return result


def validate_refs(rows, sequences):
    refs = [(row["user"], row["prefix_length"]) for row in rows]
    if (not refs or len(set(refs)) != len(refs) or any(
            user not in sequences or type(t) is not int or not 1 <= t < len(sequences[user]) for user, t in refs)):
        raise ValueError("Manifest must contain distinct valid prefixes from its designated split")
    return refs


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
        command.add_argument("--websim-url", help="Use a WebSim HTTP deployment for the browsing environment")
        command.add_argument("--websim-dataset", default="ml1m")
        command.add_argument("--websim-model", default="bert4rec")
        if name == "replay":
            command.add_argument("--limit", type=int, default=1000)
            command.add_argument("--teacher-config", type=Path)
            command.add_argument("--state-samples", type=int, default=0)
            command.add_argument("--reflection-samples", type=int, default=0)
            command.add_argument("--export-json", action="store_true",
                                 help="Also export stage1_results.json with all replay outputs")
            continue
        command.add_argument("--model", required=True)
        command.add_argument("--replay-dir", type=Path, required=True)
        command.add_argument("--rag-k", type=int, default=5)
        command.add_argument("--max-tokens", type=int, default=8192)
        if name in ("sft", "opd"):
            command.add_argument("--epochs", type=int, default=1)
            command.add_argument("--grad-accum", type=int, default=8)
            command.add_argument("--learning-rate", type=float, default=2e-4 if name == "sft" else 1e-5)
            command.add_argument("--validation-limit", type=int, default=32)
        if name in ("sft", "opd", "evaluate"):
            command.add_argument("--validation-states", type=int, default=2)
        if name == "sft":
            command.add_argument("--task-mix-grid", nargs="+", default=("empirical", "1,1,1"))
        if name in ("opd", "evaluate", "act"):
            command.add_argument("--adapter", type=Path, required=True)
        if name == "act":
            command.add_argument("--objective", type=Path, required=True)
            command.add_argument("--user-id", help="Opaque owner ID, used only to exclude that user's memory")
        if name == "opd":
            command.add_argument("--rounds", type=int, default=2)
            command.add_argument("--rollouts", type=int, default=100)
            command.add_argument("--rollout-prefixes", type=Path)
            command.add_argument("--calibration-limit", type=int, default=1000, help="0 uses all prefixes per split")
            command.add_argument("--calibration-prefixes", type=Path)
            command.add_argument("--calibration-page-budget", type=int, choices=(1, 2, 3))
            command.add_argument("--alpha-grid", type=float, nargs="+", default=(0, 0.1, 0.25, 0.5))
            command.add_argument("--min-samples", type=int, default=20)
            command.add_argument("--min-users", type=int, default=10)
            command.add_argument("--delta", type=float, default=0.001)
            command.add_argument("--replay-weight", type=float, help="Use one replay weight for a smoke test")
            command.add_argument("--replay-weight-grid", nargs="+", type=float, default=(0.1,))
            command.add_argument("--state-candidates", type=int, default=3)
            command.add_argument("--state-weight", type=float, help="Use one state weight for a smoke test")
            command.add_argument("--state-weight-grid", nargs="+", type=float, default=(0.0,))
            command.add_argument("--compare", action="store_true", help="Run paired Proposal ablations")
            command.add_argument("--compare-pages", type=int, default=8)
            command.add_argument("--comparison-test-limit", type=int, default=50)
            command.add_argument("--joint-state-weight-grid", nargs="+", type=float, default=(0.1, 1.0))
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

    if args.command == "opd":
        if args.compare and args.replay_weight is None:
            args.replay_weight = 0.1
        if args.replay_weight is not None:
            args.replay_weight_grid = [args.replay_weight]
        if args.state_weight is not None:
            args.state_weight_grid = [args.state_weight]
        if (min(args.rounds, args.rollouts, args.state_candidates, args.compare_pages,
                args.comparison_test_limit) < 1
                or any(not math.isfinite(w) or w <= 0 for w in args.replay_weight_grid)
                or any(not math.isfinite(w) or w <= 0 for w in args.joint_state_weight_grid)
                or any(not math.isfinite(w) or w < 0 for w in args.state_weight_grid)
                or (args.compare and args.rounds < 2)):
            parser.error("Invalid OPD rounds, rollout count, state candidate count or weights")
    if getattr(args, "validation_states", 1) < 1 or getattr(args, "validation_limit", 1) < 1:
        parser.error("Validation sample counts must be positive")
    if args.command in ("sft", "opd") and min(args.epochs, args.grad_accum) < 1:
        parser.error("Epochs and gradient accumulation must be positive")
    if any(getattr(args, flag, 0) < 0 for flag in ("limit", "calibration_limit", "rag_k",
                                                   "state_samples", "reflection_samples")):
        parser.error("Sample limits and RAG k must be nonnegative")
    resuming_replay = (args.command == "replay" and (args.output / "replay.partial.jsonl").is_file()
                       and not (args.output / "manifest.json").exists())
    if args.output.exists() and any(args.output.iterdir()) and not resuming_replay:
        parser.error("Choose an empty or new output directory")
    splits = {name: read_json(args.data / f"{name}_sequences.json") for name in SPLITS}
    validate_splits(splits)
    prior = PriorPredictor(args.prior)
    if prior.training_sequences_sha256 != sequence_fingerprint(splits["replay"]):
        parser.error("Train the GRU on the v2 replay split before running this command")
    provenance = {"prior_sha256": hashlib.sha256(args.prior.read_bytes()).hexdigest(),
                  "replay_users_and_sequences_sha256": sequence_fingerprint(splits["replay"])}
    items_path = args.data / "items.json"
    items = read_json(items_path)
    availability = {item: meta["metadata_available_at"] for item, meta in items.items()
                    if "metadata_available_at" in meta}
    if any(type(t) is not int or t < 0 for t in availability.values()):
        parser.error("Catalog availability must use nonnegative Unix timestamps")

    args.websim_settings = None
    if args.websim_url:
        if availability:
            parser.error("WebSim does not support time-filtered catalogs")
        args.websim_settings = {"url": args.websim_url.rstrip("/"), "dataset": args.websim_dataset,
                                "model": args.websim_model}
        if args.command != "act":
            service = WebSimSession(**args.websim_settings).request("/health")
            models = service.get("datasets", {}).get(args.websim_dataset, {}).get("available_models", [])
            if args.websim_model not in models:
                parser.error("Requested dataset/model is unavailable on WebSim")
        provenance["websim"] = args.websim_settings

    def feed_for(history):
        if args.websim_settings:
            return WebSimFeed(history, prior, items, args.websim_settings)
        return Feed(history, prior, items)

    if availability:
        times = {}
        timestamp_hashes = {}
        for name in SPLITS:
            path = args.data / f"{name}_timestamps.json"
            if not path.is_file():
                parser.error(f"Dated catalog metadata requires {path.name}")
            timestamps = read_json(path)
            validate_timestamps(timestamps, splits[name])
            times.update(timestamps)
            timestamp_hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        provenance.update(catalog_sha256=hashlib.sha256(items_path.read_bytes()).hexdigest(),
                          prefix_timestamps_sha256=timestamp_hashes)

        def at_prefix(history, user, t):
            return Feed(history, prior, items, as_of=times[user][t - 1], availability=availability)

        feed_for.at_prefix = at_prefix
    if args.command != "replay":
        manifest = read_json(args.replay_dir / "manifest.json")
        if manifest.get("protocol") != "t2p-v2" or manifest.get("provenance") != provenance:
            parser.error("Replay must come from the same v2 replay split and GRU checkpoint")
        args.provenance = {**provenance,
                           "replay_sha256": hashlib.sha256((args.replay_dir / "replay.jsonl").read_bytes()).hexdigest()}
    result = replay(args, splits, feed_for) if args.command == "replay" else train(args, splits, feed_for)
    manifest = {"protocol": "t2p-v2", "stage": args.command, "provenance": provenance, **result}
    write_json(args.output / "manifest.json", manifest)
    if args.command == "replay" and args.export_json:
        teacher_config = read_json(args.teacher_config) if args.teacher_config else {}
        source_files = {"replay": "replay.jsonl", "trajectory_index": "trajectory_index.jsonl",
                        "reflections": "reflections.jsonl", "teacher_failures": "teacher_failures.jsonl"}
        export = {
            "manifest": manifest,
            "teacher": {"model": teacher_config.get("model"), "base_url": teacher_config.get("base_url"),
                        "configured_lanes": len(teacher_config.get("env_keys", [])) or None,
                        "requested_states": args.state_samples, "requested_reflections": args.reflection_samples},
            **{name: list(read_rows(args.output / filename)) for name, filename in source_files.items()},
        }
        temp = args.output / "stage1_results.json.tmp"
        write_json(temp, export)
        temp.replace(args.output / "stage1_results.json")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
