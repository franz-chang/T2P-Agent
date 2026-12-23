"""Data boundaries, simulator and log calibration for the v2 protocol."""
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from .data import write_json


WINDOWS = (3, 5)
DIRECTIONS = ("CONTINUE", "SWITCH")
UNKNOWN_STATE = {
    "preference_profile": [],
    "latent_intent": {"type": "UNKNOWN", "target_groups": [], "confidence": "LOW"},
    "evidence_ids": [],
}
SPLITS = ("replay", "fit", "check", "val", "test")


def read_json(path):
    return json.loads(Path(path).read_text())


def read_rows(path):
    with Path(path).open() as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def prepare_splits(source, output, seed=42):
    source, output = Path(source), Path(output)
    splits = {name: {} for name in SPLITS}
    for user, sequence in read_json(source / "train_sequences.json").items():
        digest = hashlib.sha256(f"t2p-v2:{seed}:{user}".encode()).digest()
        bucket = int.from_bytes(digest[:8], "big") % 100
        splits["replay" if bucket < 80 else "fit" if bucket < 90 else "check"][user] = sequence
    for name in ("val", "test"):
        splits[name] = read_json(source / f"{name}_sequences.json")
    validate_splits(splits)
    for name, sequences in splits.items():
        write_json(output / f"{name}_sequences.json", sequences)
    # The existing GRU entry point reads train_sequences.json.
    write_json(output / "train_sequences.json", splits["replay"])
    items = read_json(source / "items.json")
    write_json(output / "items.json", items)
    source_names = {name: "train" if name in ("replay", "fit", "check") else name for name in SPLITS}
    time_files = {name: source / f"{name}_timestamps.json" for name in set(source_names.values())}
    if any(path.is_file() for path in time_files.values()):
        if not all(path.is_file() for path in time_files.values()):
            raise ValueError("Provide timestamp sidecars for every source split")
        source_times = {name: read_json(path) for name, path in time_files.items()}
        for name, sequences in splits.items():
            timestamps = {user: source_times[source_names[name]][user] for user in sequences}
            validate_timestamps(timestamps, sequences)
            write_json(output / f"{name}_timestamps.json", timestamps)
    vocab = sorted({item for seq in splits["replay"].values() for item in seq})
    write_json(output / "vocab.json", {item: i + 1 for i, item in enumerate(vocab)})
    manifest = {"protocol": "t2p-v2", "seed": seed,
                "train_partition": "SHA256 t2p-v2:seed:user mod 100, replay/fit/check = 80/10/10",
                "counts": {name: len(users) for name, users in splits.items()},
                "catalog_items": len(items),
                "catalog_items_with_verified_availability": sum("metadata_available_at" in item for item in items.values())}
    write_json(output / "manifest.json", manifest)
    return manifest


def validate_splits(splits):
    seen = set()
    for name in SPLITS:
        users = set(splits[name])
        if seen & users:
            raise ValueError(f"User overlap detected at split {name}")
        seen.update(users)


def validate_timestamps(timestamps, sequences):
    if set(timestamps) != set(sequences) or any(
            len(times) != len(sequences[user]) or any(type(t) is not int or t < 0 for t in times)
            or any(left > right for left, right in zip(times, times[1:]))
            for user, times in timestamps.items()):
        raise ValueError("Event timestamps must be ordered and aligned with the user sequences")


def prefix_refs(sequences, limit=0, seed=42):
    refs = [(user, t) for user in sorted(sequences) for t in range(1, len(sequences[user]))]
    random.Random(seed).shuffle(refs)
    return refs[:limit] if limit else refs


def primary_group(card):
    return next(iter(card.get("groups", [])), None)


class Feed:
    """Freeze simulated pages from a history and its GRU candidates."""

    def __init__(self, history, prior, items, page_size=12, max_steps=3, prior_k=36, *,
                 as_of=None, availability=None):
        if page_size < 1 or max_steps < 1 or prior_k < page_size:
            raise ValueError("Invalid page size, step budget or prior size")
        self.history = list(history)
        self.items = items
        self.page_size, self.max_steps = page_size, max_steps
        if availability:
            if as_of is None:
                raise ValueError("Dated catalog metadata requires a prefix timestamp")
            if any(availability.get(item, 0) > as_of for item in self.history):
                raise ValueError("A historical interaction predates its catalog metadata")
            ranked = prior.topk(self.history, len(items), include_seen=True)
            self.candidates = [row for row in ranked if availability.get(row["item_id"], 0) <= as_of][:prior_k]
        else:
            self.candidates = prior.topk(self.history, prior_k, include_seen=True)

    def card(self, item):
        meta = self.items[item]
        card = {"item_id": item, "title": meta["title"], "groups": list(meta["groups"]),
                "metadata_source": meta.get("metadata_source", "unspecified"),
                "metadata_as_of": meta.get("metadata_as_of", "unknown")}
        if "availability_source" in meta:
            card["availability_source"] = meta["availability_source"]
        return card

    def objective(self, page_index=0):
        start = page_index * self.page_size
        cards = [self.card(row["item_id"]) for row in self.candidates[start:start + self.page_size]]
        has_next = page_index + 1 < self.max_steps and start + self.page_size < len(self.candidates)
        return self.page_objective(cards, page_index, has_next)

    def page_objective(self, cards, page_index, has_next, **page_metadata):
        visible = []
        for i, card in enumerate(cards):
            x, y = 12 + i % 4 * 108, 54 + i // 4 * 72
            visible.append({**card, "bbox_id": i, "bbox_xyxy": [x, y, x + 100, y + 62]})
        actions = [{"type": "CLICK_ITEM", "item_id": card["item_id"], "bbox_id": card["bbox_id"]}
                   for card in visible]
        if has_next:
            actions.append({"type": "NAVIGATE", "destination": "next_page"})
        page = {"page_type": "feed", "scroll_position": page_index, "load_state": "complete",
                "renderer": "t2p_v2_feed_1", "environment_origin": "simulated",
                "visible_items": visible, "legal_actions": actions, **page_metadata}
        page["page_version"] = hashlib.sha256(
            json.dumps(page, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()[:16]
        return {"history_items": self.history[-50:], "history_context": [self.card(i) for i in self.history[-50:]],
                "sequence_prior": self.candidates, "page_context": page}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def click(self, action):
        """The in-memory feed terminates at the chosen item."""

    def supervised_action(self, target, page_index=0):
        for index in range(page_index, self.max_steps):
            legal = self.objective(index)["page_context"]["legal_actions"]
            match = next((action for action in legal if action.get("item_id") == target), None)
            if match is not None:
                return match if index == page_index else {"type": "NAVIGATE", "destination": "next_page"}
            if not any(action["type"] == "NAVIGATE" for action in legal):
                break
        return None


def make_replay_case(feed, user, t, get_target, teacher=None, capture=None):
    objective = feed.objective()
    if capture:
        objective["page_context"]["screenshot"] = capture(objective["page_context"])
    state = None if teacher is None else teacher.infer_state(objective)
    if state is not None and not valid_state(state, objective):
        raise ValueError("Invalid teacher state or evidence")
    # Read the logged outcome only after the page and teacher state are frozen.
    target = get_target()
    action = feed.supervised_action(target)
    group = primary_group(feed.card(target))
    previous = {primary_group(card) for card in objective["history_context"][-10:]}
    mode = "UNREACHABLE" if action is None else "CLICK_VISIBLE" if action["type"] == "CLICK_ITEM" else "NAVIGATE"
    return {"case_id": hashlib.sha256(f"{user}:{t}".encode()).hexdigest()[:20],
            "trajectory_id": trajectory_id(user), "position": t,
            "user": user, "prefix_length": t, "split": "replay", "objective_state": objective,
            "subjective_state": state, "action": action, "origin": "simulated",
            "behavior_label": {"source": "logged_next_interaction", "next_item": target, "target_group": group,
                               "transition_type": "CONTINUE" if group in previous else "EXPLORE",
                               "execution_mode": mode}}


INTENTS = {"REVISIT", "CONTINUE", "EXPLORE", "COMPARE", "UNKNOWN"}
CONFIDENCE = {"HIGH", "MEDIUM", "LOW"}


def validate_teacher_state(state, objective):
    """Validate a prefix-only teacher hypothesis and positional evidence IDs."""
    if not isinstance(state, dict):
        return False
    try:
        profile = state["preference_profile"]
        intent = state["latent_intent"]
        if not isinstance(profile, list) or not isinstance(intent, dict):
            return False
        if len(profile) > 3 or len(intent["target_groups"]) > 3:
            return False
        if any(not isinstance(pair, list) or len(pair) != 2 or pair[1] not in CONFIDENCE for pair in profile):
            return False
        if intent["type"] not in INTENTS or intent["confidence"] not in CONFIDENCE:
            return False
        groups = {g for card in objective["history_context"] for g in card["groups"]}
        groups.update(g for card in objective["page_context"]["visible_items"] for g in card["groups"])
        if any(pair[0] not in groups for pair in profile):
            return False
        if any(group not in groups for group in intent["target_groups"]):
            return False
        allowed = {"history_item_%d" % i for i in range(len(objective["history_items"]))}
        allowed |= {"page_card_%d" % i for i in range(len(objective["page_context"]["visible_items"]))}
        allowed |= {"prior_item_%d" % i for i in range(len(objective["sequence_prior"]))}
        allowed.add("page_version_" + objective["page_context"]["page_version"])
        evidence = state.get("evidence_ids", [])
        if not isinstance(evidence, list) or not all(isinstance(item, str) for item in evidence):
            return False
        if (profile or intent["type"] != "UNKNOWN") and not evidence:
            return False
        return set(evidence).issubset(allowed)
    except (KeyError, TypeError, ValueError):
        return False


def valid_state(state, objective):
    try:
        if not validate_teacher_state(state, objective):
            return False
        # Each preference needs a citation to a shown history entry or page card
        # with that group. Prior/version citations are useful for other claims.
        evidence = set(state["evidence_ids"])
        grounded = set()
        for prefix, cards in (("history_item", objective["history_context"]),
                              ("page_card", objective["page_context"]["visible_items"])):
            for i, card in enumerate(cards):
                if f"{prefix}_{i}" in evidence:
                    grounded.update(card["groups"])
        return all(group in grounded for group, _ in state["preference_profile"])
    except (KeyError, TypeError, ValueError):
        return False


def safe_case(case):
    """The only fields exposed to retrieval prompts; no log target or user ID."""
    return {"case_id": case["case_id"], "subjective_state": case["subjective_state"],
            "action": case["action"]}


def window_objective(objective):
    page = objective["page_context"]
    return {"history_items": objective["history_items"][-5:],
            "page_context": {"page_version": page["page_version"],
                             "environment_origin": page["environment_origin"],
                             "visible_items": [{"item_id": card["item_id"], "groups": card["groups"]}
                                               for card in page["visible_items"]]},
            "sequence_prior": objective["sequence_prior"][:5]}


def state_groups(state):
    return {g for g, _ in state["preference_profile"]} | set(state["latent_intent"]["target_groups"])


def page_groups(objective):
    return {g for card in objective["page_context"]["visible_items"] for g in card["groups"]}


def trajectory_id(user):
    return "traj_" + hashlib.sha256(f"t2p:replay:{user}".encode()).hexdigest()[:20]


def state_key(state):
    intent = state["latent_intent"]
    return (tuple(sorted({tuple(preference) for preference in state["preference_profile"]})),
            intent["type"], tuple(sorted(set(intent["target_groups"]))), intent["confidence"])


def merge_states(states, objective):
    """Merge equivalent grounded samples with stable text and evidence."""
    page_evidence = {f"page_card_{i}" for i in range(len(objective["page_context"]["visible_items"]))}
    history_evidence = {f"history_item_{i}" for i in range(len(objective["history_context"]))}
    grouped = defaultdict(list)
    for state in states:
        if not valid_state(state, objective):
            continue
        intent = state["latent_intent"]
        if (state["preference_profile"] or intent["target_groups"] or intent["type"] != "UNKNOWN") and not (
                set(state["evidence_ids"]) & (page_evidence | history_evidence)):
            continue
        grouped[state_key(state)].append(state)
    total = sum(map(len, grouped.values()))
    if not total:
        return [{"state": UNKNOWN_STATE, "weight": 1.0, "fallback": True}]
    merged = []
    for (profile, intent, targets, confidence), samples in sorted(grouped.items()):
        state = {"preference_profile": [list(pair) for pair in profile],
                 "latent_intent": {"type": intent, "target_groups": list(targets), "confidence": confidence},
            "evidence_ids": sorted({evidence for sample in samples for evidence in sample["evidence_ids"]})}
        merged.append({"state": state, "weight": len(samples) / total})
    return merged


class ReplayMemory:
    def __init__(self, rows, replay_users, *, mode="legacy"):
        from .retrieval import ActionMemory, resolve_mode
        self.mode = resolve_mode(mode)
        self.action_memory = None
        self.by_anchor = defaultdict(list)
        self.by_group = defaultdict(list)
        self.by_user = defaultdict(list)
        for case in rows:
            if case.get("split") != "replay" or case.get("user") not in replay_users:
                raise ValueError("Only replay users can enter RAG")
            self.by_user[case["user"]].append(case)
            if self.mode != "legacy":
                continue
            objective = case["objective_state"]
            for anchor in set(self.anchors(objective)) - {None}:
                self.by_anchor[anchor].append(case)
            for group in state_groups(case["subjective_state"] or UNKNOWN_STATE) | page_groups(objective):
                self.by_group[group].append(case)
        for sequence in self.by_user.values():
            sequence.sort(key=lambda case: case["prefix_length"])

        if self.mode != "legacy":
            self.action_memory = ActionMemory(self.by_user, self.mode)

    @staticmethod
    def anchors(objective):
        recent = objective["history_items"][-5:]
        return (recent[0], recent[-1]) if recent else (None, None)

    def search(self, objective, state, k=5, exclude=None, exclude_user=None, window=2):
        if self.action_memory is not None:
            return self.action_memory.search(objective, state, k, exclude, exclude_user, window)
        if k == 0:
            return []
        anchors = self.anchors(objective)
        history = set(objective["history_items"][-10:])
        groups = state_groups(state) | page_groups(objective)
        visible = {card["item_id"] for card in objective["page_context"]["visible_items"]}
        pool = {case["case_id"]: case for anchor in set(anchors)
                for case in self.by_anchor.get(anchor, ()) if case["case_id"] != exclude
                and case["user"] != exclude_user}
        for group in groups:
            for case in self.by_group.get(group, ()):
                if case["case_id"] != exclude and case["user"] != exclude_user:
                    pool[case["case_id"]] = case
        ranked = []
        for case in pool.values():
            old, old_state = case["objective_state"], case["subjective_state"] or UNKNOWN_STATE
            if old["history_items"] == objective["history_items"]:
                continue  # Do not retrieve the logged action for the current prefix.
            overlap = groups & (state_groups(old_state) | page_groups(old))
            anchor_match = len((set(anchors) & set(self.anchors(old))) - {None})
            if anchor_match or overlap:
                old_visible = {card["item_id"] for card in old["page_context"]["visible_items"]}
                scene = (len(history & set(old["history_items"][-10:])) + len(visible & old_visible)
                         + int(state != UNKNOWN_STATE and
                               state["latent_intent"]["type"] == old_state["latent_intent"]["type"]))
                ranked.append((anchor_match, len(overlap), scene, case["case_id"], case))
        ranked.sort(key=lambda row: (-row[0], -row[1], -row[2], row[3]))
        results = []
        for anchor_score, group_score, scene, _, case in ranked[:k]:
            sequence = self.by_user[case["user"]]
            position = sequence.index(case)
            context = sequence[max(0, position - window + 1):position + 1]
            card = next((card for card in case["objective_state"]["page_context"]["visible_items"]
                         if card["item_id"] == (case["action"] or {}).get("item_id")), None)
            results.append({**safe_case(case), "trajectory_id": trajectory_id(case["user"]),
                            "position": case["prefix_length"],
                            "trajectory_window": [{**safe_case(step), "position": step["prefix_length"],
                                                   "objective_state": window_objective(step["objective_state"])}
                                                  for step in context],
                            "similarity": 3 * anchor_score + 2 * group_score + scene,
                            "action_group": primary_group(card) if card else None})
        return results


def action_support(retrieved):
    items, groups = Counter(), Counter()
    for case in retrieved:
        if (case["action"] or {}).get("type") == "CLICK_ITEM":
            items[case["action"]["item_id"]] += case["similarity"]
            if case["action_group"]:
                groups[case["action_group"]] += case["similarity"]
    return {"exact_item_support": dict(items), "group_support": dict(groups)}


@dataclass(frozen=True, order=True)
class Tendency:
    direction: str
    window: int
    min_count: int

    def __post_init__(self):
        if (self.direction not in DIRECTIONS or type(self.window) is not int or self.window not in WINDOWS
                or type(self.min_count) is not int or not 2 <= self.min_count <= self.window):
            raise ValueError("Tendency outside the fixed rule space")

    def mask(self, objective, state=None):
        if state is not None:
            intent = state.get("latent_intent", {}).get("type")
            if intent != ("CONTINUE" if self.direction == "CONTINUE" else "EXPLORE"):
                return None
        history = objective["history_context"]
        if len(history) < self.window:
            return None
        recent = [primary_group(card) for card in history[-self.window:]]
        anchor = recent[-1]
        if anchor is None or recent.count(anchor) < self.min_count:
            return None
        groups = {card["item_id"]: primary_group(card) for card in objective["page_context"]["visible_items"]}
        items = click_items(objective)
        if any(groups[item] is None for item in items):
            return None
        return [int((groups[item] == anchor) == (self.direction == "CONTINUE")) for item in items]

    def supported(self, objective, candidates):
        """Require both combination types over the full state × item support."""
        if not candidates:
            return set(self.mask(objective) or ()) == {0, 1}
        zeros = [0] * len(click_items(objective))
        indicators = {bit for candidate in candidates
                      for bit in (self.mask(objective, candidate["state"]) or zeros)}
        return indicators == {0, 1}


def parse_tendency(value, trajectory):
    if not isinstance(value, dict) or set(value) != {"direction", "window", "min_count", "evidence_steps"}:
        raise ValueError("Expected one tendency and evidence_steps")
    rule = Tendency(value["direction"], value["window"], value["min_count"])
    evidence = value["evidence_steps"]
    if (not isinstance(evidence, list) or not evidence or any(type(i) is not int or not 1 <= i <= len(trajectory)
                                                             for i in evidence)):
        raise ValueError("Evidence must refer to visited steps")
    if not any(1 in (rule.mask(trajectory[i - 1]["context"]["objective"]) or ()) for i in evidence):
        raise ValueError("Rule does not apply at any cited step")
    return rule


def click_items(objective):
    return list(dict.fromkeys(a["item_id"] for a in objective["page_context"]["legal_actions"]
                              if a["type"] == "CLICK_ITEM"))


def tilt(probabilities, mask, alpha):
    weights = [p * math.exp(alpha * d) for p, d in zip(probabilities, mask)]
    total = sum(weights)
    return [p / total for p in weights]


def joint_target(candidates, rule, objective, alpha):
    """Reweight state-item pairs, then return state and conditional click targets."""
    if not candidates:
        raise ValueError("At least one state candidate is required")
    item_count = len(click_items(objective))
    if (item_count == 0 or any(len(c["click_probabilities"]) != item_count or c["weight"] < 0
                               or any(p < 0 for p in c["click_probabilities"]) for c in candidates)
            or not math.isclose(sum(c["weight"] for c in candidates), 1.0, abs_tol=1e-6)):
        raise ValueError("Invalid state-item candidate distribution")
    weights = []
    for candidate in candidates:
        mask = rule.mask(objective, candidate["state"])
        weights.append([candidate["weight"] * p * math.exp(alpha * d)
                        for p, d in zip(candidate["click_probabilities"], mask or [0] * len(candidate["click_probabilities"]))])
    total = math.fsum(map(math.fsum, weights))
    if total <= 0:
        raise ValueError("Empty joint state-item support")
    state_weights = [math.fsum(row) / total for row in weights]
    conditional = [[value / math.fsum(row) for value in row] for row in weights]
    marginal = [math.fsum(weights[z][i] for z in range(len(weights))) / total
                for i in range(len(weights[0]))]
    return state_weights, conditional, marginal


@dataclass(frozen=True)
class CalibrationConfig:
    grid: tuple = (0.0, 0.1, 0.25, 0.5)
    min_samples: int = 20
    min_users: int = 10
    delta: float = 0.001

    def __post_init__(self):
        if (0.0 not in self.grid or any(not 0 <= a <= 1 for a in self.grid)
                or self.min_samples < 1 or self.min_users < 1 or not self.delta > 0):
            raise ValueError("Calibration needs a small nonnegative grid including zero and positive thresholds")


def calibrate(rules, fit, check, config):
    """Rows carry (user, frozen objective, isolated next item, cached probabilities)."""
    if {row[0] for row in fit} & {row[0] for row in check}:
        raise ValueError("Calibration fit/check users must be disjoint")
    results = {}
    for rule in sorted(set(rules)):
        def eligible(rows):
            output = []
            for user, objective, target, probabilities in rows:
                mask = rule.mask(objective)
                items = click_items(objective)
                joint = probabilities and isinstance(probabilities[0], dict)
                supported = rule.supported(objective, probabilities if joint else None)
                if target in items and supported:
                    output.append((user, objective, probabilities, mask, items.index(target)))
            return output

        fit_rows, check_rows = eligible(fit), eligible(check)
        fit_users, check_users = (len({row[0] for row in rows}) for rows in (fit_rows, check_rows))
        report = {**asdict(rule), "alpha": 0.0, "fit_alpha": None, "check_delta": None,
                  "fit_samples": len(fit_rows), "check_samples": len(check_rows),
                  "fit_users": fit_users, "check_users": check_users}
        results[rule] = report
        if (min(len(fit_rows), len(check_rows)) < config.min_samples
                or min(fit_users, check_users) < config.min_users):
            continue

        def nll(rows, alpha):
            def probability(row):
                _, objective, probs, mask, i = row
                if probs and isinstance(probs[0], dict):
                    return joint_target(probs, rule, objective, alpha)[2][i]
                return tilt(probs, mask, alpha)[i]
            return math.fsum(-math.log(max(probability(row), 1e-30)) for row in rows) / len(rows)

        alpha = min(config.grid, key=lambda a: (nll(fit_rows, a), a))
        delta = nll(check_rows, 0) - nll(check_rows, alpha)
        report.update(fit_alpha=alpha, check_delta=delta, check_nll_base=nll(check_rows, 0),
                      check_nll_adjusted=nll(check_rows, alpha))
        if delta >= config.delta:
            report["alpha"] = alpha
    return results


def make_targets(trajectories, calibration):
    for trajectory_index, trajectory in enumerate(trajectories):
        for event in trajectory:
            context = event["context"]
            objective = context["objective"]
            candidates = event.get("state_candidates")
            options = [(rule, stats, mask) for rule, stats in calibration.items() if stats["alpha"] > 0
                       for mask in [rule.mask(objective)]
                       if rule.supported(objective, candidates)]
            if not options:
                continue
            rule, stats, mask = min(options, key=lambda option: (-option[1]["check_delta"], option[0]))
            if candidates:
                state_weights, conditional, _ = joint_target(candidates, rule, objective, stats["alpha"])
                yield {"context": context, "rule": asdict(rule), "click_items": click_items(objective),
                       "trajectory_index": trajectory_index, "step": event["step"],
                       "state_candidates": candidates, "target_state_weights": state_weights,
                       "target_conditional_clicks": conditional}
            else:
                yield {"context": context, "rule": asdict(rule), "click_items": click_items(objective),
                       "trajectory_index": trajectory_index, "step": event["step"],
                       "target_distribution": tilt(event["click_probabilities"], mask, stats["alpha"])}
