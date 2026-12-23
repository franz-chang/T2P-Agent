"""Action-specific, scene-weighted lookup over frozen replay trajectories."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from heapq import nsmallest

from .protocol import (UNKNOWN_STATE, page_groups, primary_group, safe_case,
                       state_groups, trajectory_id, window_objective)

MODES = ("legacy", "dual-v1", "click-v1", "scene-v1")


def resolve_mode(requested=None, adapter=None):
    """New SFT defaults to dual retrieval. Never silently change an old adapter."""
    trained = adapter.get("memory_mode", "legacy") if adapter is not None else None
    mode = requested or trained or "dual-v1"
    if mode not in MODES or (adapter is not None and trained != mode):
        raise ValueError("Memory mode must match training. Old adapters use legacy.")
    return mode


def jaccard(a, b):
    overlap = len(a & b)
    return overlap / (len(a) + len(b) - overlap) if overlap else 0.0


@dataclass(frozen=True)
class Features:
    history: frozenset
    page: frozenset
    anchors: frozenset
    groups: frozenset
    intent: str

    @classmethod
    def build(cls, obj, state):
        state = state or UNKNOWN_STATE
        h = obj["history_items"]
        recent = h[-5:]
        return cls(frozenset(h[-10:]),
                   frozenset(c["item_id"] for c in obj["page_context"]["visible_items"]),
                   frozenset((recent[0], recent[-1])) if recent else frozenset(),
                   frozenset(page_groups(obj) | state_groups(state)),
                   state["latent_intent"]["type"])

    def score(self, other, scene_only=False):
        scene = (jaccard(self.history, other.history) + jaccard(self.page, other.page)) / 2
        if "UNKNOWN" not in (self.intent, other.intent):
            scene = 0.9 * scene + 0.1 * (self.intent == other.intent)
        if scene_only:
            return scene
        return (0.7 * scene + 0.2 * jaccard(self.groups, other.groups)
                + 0.1 * jaccard(self.anchors, other.anchors))


def allocate(clicks, navigation, k):
    if k <= 0:
        return []
    if not navigation or (k == 1 and clicks):
        return clicks[:k]
    return clicks[:k-1] + navigation[:1]


def trim_windows(cases, k):
    if not cases or "memory_role" not in cases[0]:
        return cases[:k]
    return allocate([c for c in cases if c["memory_role"] == "click"],
                    [c for c in cases if c["memory_role"] == "navigation"], k)


def support(cases, objective):
    page = objective["page_context"]
    legal = {a["item_id"] for a in page["legal_actions"] if a["type"] == "CLICK_ITEM"}
    groups = {g for card in page["visible_items"] if card["item_id"] in legal for g in card["groups"]}
    items, categories = Counter(), Counter()
    navigation = 0.0
    for case in cases:
        score = case["similarity"]
        if case["memory_role"] == "navigation":
            navigation += score
            continue
        item = case["action"]["item_id"]
        if item in legal:
            items[item] += score
        if case["action_group"] in groups:
            categories[case["action_group"]] += score
    return {"exact_item_support": dict(items), "group_support": dict(categories),
            "navigation_support": navigation}


class ActionIndex:
    """Index references, never a second copy of trajectory records."""
    def __init__(self):
        self.by_history = defaultdict(list)
        self.by_page = defaultdict(list)
        self.entries = []

    def add(self, sequence, i):
        r = sequence[i]
        f = Features.build(r["objective_state"], r["subjective_state"])
        idx = len(self.entries)
        self.entries.append((sequence, i, f))
        for item in f.history:
            self.by_history[item].append(idx)
        for item in f.page:
            self.by_page[item].append(idx)

    def retrieve(self, query, eligible, k, scene_only):
        ids = set()
        for item in query.history:
            ids.update(self.by_history.get(item, ()))
        for item in query.page:
            ids.update(self.by_page.get(item, ()))

        def ranked():
            for idx in ids:
                seq, i, feat = self.entries[idx]
                if eligible(seq[i]):
                    yield (-query.score(feat, scene_only), seq[i]["case_id"], idx)
        return [(*self.entries[idx][:2], -score) for score, _, idx in nsmallest(k, ranked())]


class ActionMemory:
    def __init__(self, by_user, mode):
        self.mode = mode
        self.click = ActionIndex()
        self.navigation = ActionIndex()
        for seq in by_user.values():
            for i, r in enumerate(seq):
                a = r["action"]
                if not a:
                    continue
                page = r["objective_state"]["page_context"]
                if a not in page["legal_actions"]:
                    continue
                if a["type"] == "CLICK_ITEM" and any(
                        c["item_id"] == a["item_id"] and c.get("bbox_id") == a.get("bbox_id")
                        for c in page["visible_items"]):
                    self.click.add(seq, i)
                elif a["type"] == "NAVIGATE" and a.get("destination") == "next_page":
                    self.navigation.add(seq, i)

    def search(self, obj, state, k, exclude, exclude_user, window):
        if k <= 0:
            return []
        q = Features.build(obj, state)

        def eligible(r):
            return (r["case_id"] != exclude and r["user"] != exclude_user
                    and r["objective_state"]["history_items"] != obj["history_items"])

        clicks = self.click.retrieve(q, eligible, k, self.mode == "scene-v1")
        nav = []
        if self.mode == "dual-v1" and any(
                a["type"] == "NAVIGATE" and a.get("destination") == "next_page"
                for a in obj["page_context"]["legal_actions"]):
            nav = self.navigation.retrieve(q, eligible, 1, False)
        results = []
        for seq, i, score in allocate(clicks, nav, k):
            case = seq[i]
            a = case["action"]
            clicked = a["type"] == "CLICK_ITEM"
            card = next((c for c in case["objective_state"]["page_context"]["visible_items"]
                         if c["item_id"] == a.get("item_id")), None)
            history = [case]
            if window > 1 and i > 0:
                prev = seq[i-1]
                legal = prev["objective_state"]["page_context"]["legal_actions"]
                if (eligible(prev) and prev["prefix_length"] < case["prefix_length"]
                        and (not prev["action"] or prev["action"] in legal)):
                    history.insert(0, prev)
            results.append({
                **safe_case(case), "trajectory_id": trajectory_id(case["user"]),
                "position": case["prefix_length"], "memory_role": "click" if clicked else "navigation",
                "similarity": round(score, 8), "action_group": primary_group(card) if card else None,
                "trajectory_window": [
                    {**safe_case(step), "position": step["prefix_length"],
                     "objective_state": window_objective(step["objective_state"])}
                    for step in history]})
        return results
