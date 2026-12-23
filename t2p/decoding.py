"""Decode the student's joint distribution without using an outcome or a future page."""
import math
import random
from collections import Counter

DECODERS = ("sample", "type_greedy", "flat")
DEFAULT_DECODER = "sample"


def choose_action(objective, probabilities, mode=DEFAULT_DECODER, seed=42):
    """Return one legal action and the model's marginal action-type probabilities.

    Page-local random streams let act and sharded evaluation replay the same draw.
    Sampling the type, then the action given its type, preserves the joint policy.
    """
    page = objective["page_context"]
    legal = page["legal_actions"]
    if mode not in DECODERS:
        raise ValueError(f"Unknown action decoder: {mode}")
    if not legal or len(legal) != len(probabilities):
        raise ValueError("Expected one probability per legal action")
    if any(not math.isfinite(x) or x < 0 for x in probabilities):
        raise ValueError("Invalid action probability")
    groups = {}
    for index, action in enumerate(legal):
        groups.setdefault(action["type"], []).append(index)
    total = math.fsum(probabilities)
    if total <= 0:
        raise ValueError("Empty action distribution")
    masses = {kind: math.fsum(probabilities[i] for i in indices) / total
              for kind, indices in groups.items()}
    if mode == "flat":
        index = max(range(len(legal)), key=probabilities.__getitem__)
    elif mode == "type_greedy":
        kind = max(groups, key=masses.__getitem__)
        index = max(groups[kind], key=probabilities.__getitem__)
    else:
        rng = random.Random(f"{seed}:{page['page_version']}")
        kinds = sorted(groups)
        kind = rng.choices(kinds, weights=[masses[k] for k in kinds])[0]
        indices = groups[kind]
        index = rng.choices(indices, weights=[probabilities[i] for i in indices])[0]
    return legal[index], masses


def browsing_metrics(episodes):
    """Report realized page visits separately from all-page probability metrics."""
    patterns = Counter()
    reachable = hits = clicked = on_page = actions = legal = 0
    for row in episodes:
        trace = row["trajectory"]
        patterns[" -> ".join(e["action"]["type"] for e in trace) or "EMPTY"] += 1
        reachable += bool(row["reachable"])
        hits += bool(row["reachable"] and row["success"])
        for event in trace:
            actions += 1
            page = event["context"]["objective"]["page_context"]
            legal += event["action"] in page["legal_actions"]
            if event["action"]["type"] == "CLICK_ITEM":
                clicked += 1
                on_page += any(c["item_id"] == row["target_item"] for c in page["visible_items"])
    return {"action_sequences": dict(patterns), "executed_actions": actions,
            "executed_legal_rate": legal / actions if actions else None,
            "clicks": clicked, "click_page_contains_target": on_page,
            "reachable_success_rate": hits / reachable if reachable else None}
