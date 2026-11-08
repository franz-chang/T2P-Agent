"""Causal replay: freeze objective page before reading the next-item label."""
import argparse
import hashlib
import json
from pathlib import Path

from .prior import PriorPredictor


INTENTS = {"REVISIT", "CONTINUE", "EXPLORE", "COMPARE", "UNKNOWN"}
CONFIDENCE = {"HIGH", "MEDIUM", "LOW"}


def page_from_prefix(history, prior, items, page_size=12):
    candidates = prior.topk(history, max(page_size, 20))
    visible = []
    for index, candidate in enumerate(candidates[:page_size]):
        item = candidate["item_id"]
        visible.append({"item_id": item, "bbox_id": index,
                        "bbox_xyxy": [20 + (index % 4) * 220, 20 + (index // 4) * 150,
                                      220 + (index % 4) * 220, 150 + (index // 4) * 150],
                        "title": items[item]["title"], "groups": items[item]["groups"]})
    page = {"page_type": "feed", "visible_items": visible,
            "legal_actions": ([{"type": "CLICK_ITEM", "item_id": c["item_id"], "bbox_id": c["bbox_id"]}
                              for c in visible] + [{"type": "NAVIGATE", "destination": "next_page"}]),
            "scroll_position": 0, "load_state": "complete",
            "screenshot_path": None, "environment_origin": "simulated",
            "renderer": "fixed_4_column_v1"}
    serialized = json.dumps(page, sort_keys=True, ensure_ascii=False)
    page["page_version"] = hashlib.sha256(serialized.encode()).hexdigest()[:16]
    return page, candidates


def validate_teacher_state(state, objective):
    if state is None:
        return False
    if any(len(pair) != 2 or pair[1] not in CONFIDENCE for pair in state["preference_profile"]):
        return False
    if state["latent_intent"]["type"] not in INTENTS or state["latent_intent"]["confidence"] not in CONFIDENCE:
        return False
    if len(state["preference_profile"]) > 3 or len(state["latent_intent"]["target_groups"]) > 3:
        return False
    known_groups = {g for card in objective["history_context"] for g in card["groups"]}
    known_groups.update(g for card in objective["page_context"]["visible_items"] for g in card["groups"])
    if any(pair[0] not in known_groups for pair in state["preference_profile"]):
        return False
    if any(g not in known_groups for g in state["latent_intent"]["target_groups"]):
        return False
    valid = {"history_item_%d" % i for i in range(len(objective["history_items"]))}
    valid |= {"page_card_%d" % i for i in range(len(objective["page_context"]["visible_items"]))}
    valid |= {"prior_item_%d" % i for i in range(len(objective["sequence_prior"]))}
    valid.add("page_version_" + objective["page_context"]["page_version"])
    evidence = state.get("evidence_ids", [])
    if (state["preference_profile"] or state["latent_intent"]["type"] != "UNKNOWN") and not evidence:
        return False
    return set(evidence).issubset(valid)


class TeacherPlaceholder:
    def infer_state(self, objective):
        # Replace with a teacher API. This method must receive only objective state.
        return None


def label_after_freeze(next_item, history, page, items):
    visible = {card["item_id"]: card for card in page["visible_items"]}
    mode = "CLICK_VISIBLE" if next_item in visible else "NAVIGATE"
    group = items[next_item]["groups"][0] if items[next_item]["groups"] else "UNKNOWN"
    previous_groups = {g for item in history[-10:] for g in items[item]["groups"]}
    transition = "CONTINUE" if group in previous_groups else "EXPLORE"
    action = ({"type": "CLICK_ITEM", "item_id": next_item, "bbox_id": visible[next_item]["bbox_id"]}
              if mode == "CLICK_VISIBLE" else {"type": "NAVIGATE", "destination": "next_page"})
    return {"target_group": group, "transition_type": transition,
            "execution_mode": mode, "next_item": next_item}, action


def make_case(history, next_item, prior, items, teacher=None):
    # This function orders access deliberately: no label is passed to the page or teacher.
    page, candidates = page_from_prefix(history, prior, items)
    objective = {"history_items": history,
                 "history_context": [{"item_id": i, "title": items[i]["title"], "groups": items[i]["groups"]}
                                     for i in history[-50:]],
                 "page_context": page, "sequence_prior": candidates}
    state = (teacher or TeacherPlaceholder()).infer_state(objective)
    if state is not None and not validate_teacher_state(state, objective):
        raise ValueError("Teacher state violates schema or evidence binding")
    label, action = label_after_freeze(next_item, history, page, items)
    return {"objective_state": objective, "subjective_state": state,
            "behavior_label": label, "action": action,
            "evidence_ids": [] if state is None else state["evidence_ids"],
            "origin": "simulated", "teacher_status": "pending_api" if state is None else "complete"}


def run(data, checkpoint, output, split="train", limit=1000, teacher_mode="placeholder", teacher_config=None):
    if split != "train":
        raise ValueError("Only train users may be written into replay/RAG storage")
    data, output = Path(data), Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    sequences = json.loads((data / "train_sequences.json").read_text())
    items = json.loads((data / "items.json").read_text())
    prior = PriorPredictor(checkpoint)
    if teacher_mode == "zhipu":
        from .teacher import ZhipuTeacher
        teacher = ZhipuTeacher(teacher_config) if teacher_config else ZhipuTeacher()
    elif teacher_mode == "placeholder":
        teacher = TeacherPlaceholder()
    else:
        raise ValueError("Unknown teacher mode: " + teacher_mode)
    count = 0
    with output.open("w") as writer:
        for user, seq in sequences.items():
            for t in range(1, len(seq)):
                if count >= limit:
                    return count
                case = make_case(seq[:t], seq[t], prior, items, teacher)
                case["case_id"] = hashlib.sha256((user + ":" + str(t)).encode()).hexdigest()[:16]
                writer.write(json.dumps(case, ensure_ascii=False) + "\n")
                count += 1
    return count


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/processed")
    p.add_argument("--checkpoint", default="artifacts/m1_gru.pt")
    p.add_argument("--output", default="data/replay/train_objective.jsonl")
    p.add_argument("--limit", type=int, default=1000)
    p.add_argument("--teacher", choices=["placeholder", "zhipu"], default="placeholder")
    p.add_argument("--teacher-config", default=None)
    a = p.parse_args()
    print("cases", run(a.data, a.checkpoint, a.output, limit=a.limit,
                       teacher_mode=a.teacher, teacher_config=a.teacher_config))
