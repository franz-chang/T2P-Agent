"""Train-only case store. Pending teacher cases cannot enter retrieval."""
import json
from collections import Counter


class CaseMemory:
    def __init__(self, path):
        self.cases = []
        with open(path) as source:
            for line in source:
                case = json.loads(line)
                if case["teacher_status"] == "complete":
                    self.cases.append(case)

    def search(self, objective, predicted_state, k=5):
        history = objective["history_items"]
        groups = set(predicted_state["latent_intent"]["target_groups"])
        def score(case):
            old = case["objective_state"]["history_items"]
            anchors = 3 * len(set(history[-5:]) & set(old[-5:]))
            group = 2 * len(groups & set(case["subjective_state"]["latent_intent"]["target_groups"]))
            page = len({c["item_id"] for c in objective["page_context"]["visible_items"]} &
                       {c["item_id"] for c in case["objective_state"]["page_context"]["visible_items"]})
            return anchors + group + page
        return sorted(self.cases, key=score, reverse=True)[:k]

    @staticmethod
    def action_support(cases):
        exact, group = Counter(), Counter()
        for case in cases:
            if case["action"]["type"] == "CLICK_ITEM":
                exact[case["action"]["item_id"]] += 1
            group[case["behavior_label"]["target_group"]] += 1
        return {"exact_item_support": dict(exact), "group_support": dict(group)}
