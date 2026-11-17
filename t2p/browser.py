import json
import math
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .student import _parse_first_json, render_prompt, tokenizer_from_processor, validate_output


def _page_version(page: Dict[str, Any]) -> str:
    import hashlib
    payload = json.dumps(page, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


@dataclass
class SimulatedBrowserEnv:
    history: List[str]
    target_item: str
    prior: Any
    items: Dict[str, Dict[str, Any]]
    page_size: int = 12
    max_steps: int = 3
    page_index: int = 0
    steps: int = 0
    done: bool = False
    success: bool = False
    trajectory: List[Dict[str, Any]] = field(default_factory=list)

    def _candidates(self) -> List[Dict[str, Any]]:
        return self.prior.topk(self.history, max(20, self.page_size * self.max_steps))

    def objective(self) -> Dict[str, Any]:
        candidates = self._candidates()
        start = self.page_index * self.page_size
        selected = candidates[start:start + self.page_size]
        visible = [{"item_id": row["item_id"], "bbox_id": offset,
                    "bbox_xyxy": [20 + (offset % 4) * 220, 20 + (offset // 4) * 150,
                                  220 + (offset % 4) * 220, 150 + (offset // 4) * 150],
                    "title": self.items[row["item_id"]]["title"],
                    "groups": self.items[row["item_id"]]["groups"]} for offset, row in enumerate(selected)]
        legal = [{"type": "CLICK_ITEM", "item_id": x["item_id"], "bbox_id": x["bbox_id"]} for x in visible]
        if start + self.page_size < len(candidates):
            legal.append({"type": "NAVIGATE", "destination": "next_page"})
        page = {"page_type": "feed", "visible_items": visible, "legal_actions": legal,
                "scroll_position": self.page_index, "load_state": "complete", "screenshot_path": None,
                "environment_origin": "simulated", "renderer": "fixed_4_column_v1"}
        page["page_version"] = _page_version(page)
        return {"history_items": self.history,
                "history_context": [{"item_id": item, "title": self.items[item]["title"],
                                     "groups": self.items[item]["groups"]} for item in self.history[-50:]],
                "page_context": page, "sequence_prior": candidates}

    def oracle_action(self) -> Dict[str, Any]:
        for action in self.objective()["page_context"]["legal_actions"]:
            if action.get("type") == "CLICK_ITEM" and action.get("item_id") == self.target_item:
                return action
        return {"type": "NAVIGATE", "destination": "next_page"}

    def step(self, output: Dict[str, Any]) -> Dict[str, Any]:
        if self.done:
            raise RuntimeError("Episode is already complete")
        objective = self.objective()
        valid = False
        try:
            valid = validate_output(output, objective)
        except (KeyError, TypeError):
            valid = False
        action = output.get("action") if isinstance(output, dict) else None
        self.steps += 1
        reason = "invalid_action"
        if valid and action["type"] == "CLICK_ITEM":
            self.done = True
            self.success = action["item_id"] == self.target_item
            reason = "target_clicked" if self.success else "wrong_item_clicked"
        elif valid and action["type"] == "NAVIGATE":
            if action.get("destination") == "next_page" and any(
                    x.get("type") == "NAVIGATE" for x in objective["page_context"]["legal_actions"]):
                self.page_index += 1
                reason = "navigated"
            else:
                self.done = True
                reason = "illegal_navigation"
        if self.steps >= self.max_steps and not self.done:
            self.done = True
            reason = "step_budget_exhausted"
        event = {"step": self.steps, "page_index": self.page_index, "page_version": objective["page_context"]["page_version"],
                 "valid": valid, "action": action, "result": reason}
        self.trajectory.append(event)
        return event


class LoadedQwenPolicy:
    def __init__(self, model_path: str, adapter_path: Optional[str] = None):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path, local_files_only=True, device_map={"": 0}, quantization_config=quant)
        if adapter_path:
            self.model = PeftModel.from_pretrained(self.model, adapter_path)
        self.model.eval()
        self.last_generation_text = ""
        self.last_generation_error = None
        self.last_generation_hit_limit = False

    def act(self, objective: Dict[str, Any], max_new_tokens: int = 512) -> Dict[str, Any]:
        tokenizer = tokenizer_from_processor(self.processor)
        tokens = tokenizer(render_prompt(objective), return_tensors="pt").to(self.model.device)
        self.last_generation_text, self.last_generation_error, self.last_generation_hit_limit = "", None, False
        with self.torch.inference_mode():
            generated = self.model.generate(**tokens, max_new_tokens=max_new_tokens, do_sample=False)
        count = int(generated[0].shape[0] - tokens["input_ids"].shape[1])
        self.last_generation_hit_limit = count >= max_new_tokens
        text = tokenizer.decode(generated[0][tokens["input_ids"].shape[1]:], skip_special_tokens=True)
        self.last_generation_text = text[:2000]
        try:
            return _parse_first_json(text)
        except Exception as exc:
            self.last_generation_error = str(exc)[:300]
            raise
        self.last_generation_error = None


def _empty_state_action(action):
    return {"subjective_state": {"preference_profile": [], "latent_intent": {"type": "UNKNOWN", "confidence": "LOW", "target_groups": []}, "evidence_ids": []},
            "action": action, "retrieval_evidence_ids": []}


class RandomPolicy:
    def __init__(self, seed=42): self.rng = random.Random(seed)
    def act(self, objective, max_new_tokens=512):
        return _empty_state_action(self.rng.choice(objective["page_context"]["legal_actions"]))


class M1Policy:
    def act(self, objective, max_new_tokens=512):
        legal = objective["page_context"]["legal_actions"]
        prior_ids = [x["item_id"] for x in objective.get("sequence_prior", [])]
        action = next((x for x in legal if x.get("item_id") in prior_ids), legal[-1])
        return _empty_state_action(action)


def _episode_manifest(sequences, max_episodes, seed):
    candidates = [{"user": user, "prefix_length": index} for user in sorted(sequences) for index in range(1, len(sequences[user]))]
    random.Random(seed).shuffle(candidates)
    return candidates[:max_episodes]


def _wilson(successes, total):
    if not total: return {"lower": None, "upper": None}
    z, p = 1.96, successes / total
    den = 1 + z * z / total
    center = (p + z * z / (2 * total)) / den
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / den
    return {"lower": max(0.0, center - margin), "upper": min(1.0, center + margin)}


def evaluate_policy(policy, sequences, prior, items, max_episodes=200, page_size=12, max_steps=3,
                    max_new_tokens=512, episode_manifest=None, policy_name="student"):
    manifest = episode_manifest if episode_manifest is not None else _episode_manifest(sequences, max_episodes, 42)
    episodes = []
    for case in manifest:
        user, index = case["user"], int(case["prefix_length"])
        sequence = sequences[user]
        env = SimulatedBrowserEnv(sequence[:index], sequence[index], prior, items, page_size, max_steps)
        objective0 = env.objective()
        candidates = [x["item_id"] for x in objective0["sequence_prior"]]
        expected = env.oracle_action()
        parse_error, texts, errors, hit_limits = None, [], [], 0
        while not env.done:
            objective = env.objective()
            try:
                output = policy.act(objective, max_new_tokens=max_new_tokens)
                if getattr(policy, "last_generation_text", None): texts.append(policy.last_generation_text)
                if getattr(policy, "last_generation_error", None): errors.append(policy.last_generation_error)
                hit_limits += int(getattr(policy, "last_generation_hit_limit", False))
            except Exception as exc:
                output, parse_error = {}, str(exc)[:300]
                texts.append(getattr(policy, "last_generation_text", ""))
                errors.append(getattr(policy, "last_generation_error", None) or parse_error)
                hit_limits += int(getattr(policy, "last_generation_hit_limit", False))
            env.step(output)
        first = env.trajectory[0]["action"] if env.trajectory else None
        first_clicked = _first_clicked_item(env.trajectory)
        first_clicked_rank = candidates.index(first_clicked) + 1 if first_clicked in candidates else None
        if parse_error is None and errors:
            parse_error = errors[0]
        episodes.append({"policy": policy_name, "user": user, "prefix_length": index, "target_item": env.target_item,
                         "target_visible_initial": env.target_item in candidates[:page_size],
                         "target_in_candidate_prior": env.target_item in candidates,
                         "target_candidate_rank": candidates.index(env.target_item) + 1 if env.target_item in candidates else None,
                         "success": env.success, "steps": env.steps, "first_action_expected": expected,
                         "first_action": first, "first_action_category": _action_category(first),
                         "first_action_correct": first == expected, "first_clicked_item": first_clicked,
                         "first_clicked_prior_rank": first_clicked_rank,
                         "valid_actions": sum(int(x["valid"]) for x in env.trajectory), "total_actions": len(env.trajectory),
                         "grounding_valid_actions": sum(int(x["valid"]) for x in env.trajectory),
                         "json_parseable": parse_error is None, "generation_hit_limit_count": hit_limits,
                         "generation_texts": texts, "generation_errors": errors, "parse_error": parse_error,
                         "trajectory": env.trajectory})
    return episodes



def _action_category(action):
    if not isinstance(action, dict):
        return "invalid_or_unparsed"
    if action.get("type") == "CLICK_ITEM":
        return "click_item"
    if action.get("type") == "NAVIGATE":
        return "navigate"
    return "other_action"


def _gini(counts, support=None):
    values = [float(counts.get(key, 0)) for key in (support or counts.keys())]
    total = sum(values)
    if not values or total <= 0:
        return 0.0
    values.sort()
    n = len(values)
    return sum((2 * index - n - 1) * value for index, value in enumerate(values, start=1)) / (n * total)


def _js_divergence(left, right, support, alpha=1e-6):
    if not support:
        return 0.0
    p_values = [float(left.get(key, 0)) + alpha for key in support]
    q_values = [float(right.get(key, 0)) + alpha for key in support]
    p_total, q_total = sum(p_values), sum(q_values)
    p_values = [value / p_total for value in p_values]
    q_values = [value / q_total for value in q_values]
    midpoint = [(p + q) / 2.0 for p, q in zip(p_values, q_values)]

    def kl_divergence(values, reference):
        return sum(value * math.log(value / ref, 2) for value, ref in zip(values, reference))

    return 0.5 * (kl_divergence(p_values, midpoint) + kl_divergence(q_values, midpoint))


def _first_clicked_item(trajectory):
    for event in trajectory:
        action = event.get("action")
        if isinstance(action, dict) and action.get("type") == "CLICK_ITEM":
            return action.get("item_id")
    return None


def _rank_bucket(rank):
    if rank is None:
        return "not_in_prior"
    if rank == 1:
        return "1"
    if rank <= 3:
        return "2-3"
    if rank <= 6:
        return "4-6"
    if rank <= 12:
        return "7-12"
    return "13+"


def _bootstrap_user_interval(episodes, metric, seed=42, repeats=500):
    clusters = {}
    for episode in episodes:
        clusters.setdefault(episode.get("user", "__unknown__"), []).append(episode)
    groups = list(clusters.values())
    if not groups:
        return {"lower": None, "upper": None, "unit": "user", "repeats": repeats}
    rng = random.Random(seed)
    values = []
    for _ in range(repeats):
        sampled = []
        for _ in groups:
            sampled.extend(rng.choice(groups))
        values.append(metric(sampled))
    values.sort()
    return {"lower": values[int(0.025 * (len(values) - 1))],
            "upper": values[int(0.975 * (len(values) - 1))],
            "unit": "user", "repeats": repeats}

def _behavior_item_counts_for_bootstrap(episodes):
    human_counts, model_counts = {}, {}
    for episode in episodes:
        target = episode.get("target_item")
        if target is not None:
            human_counts[target] = human_counts.get(target, 0) + 1
        choice = episode.get("first_clicked_item") or "__no_item_choice__"
        model_counts[choice] = model_counts.get(choice, 0) + 1
    return human_counts, model_counts, sorted(set(human_counts) | set(model_counts))


def _behavior_metrics(episodes):
    human_counts, model_counts = {}, {}
    model_rank_counts, human_rank_counts = {}, {}
    for episode in episodes:
        target = episode.get("target_item")
        if target is not None:
            human_counts[target] = human_counts.get(target, 0) + 1
        choice = episode.get("first_clicked_item") or "__no_item_choice__"
        model_counts[choice] = model_counts.get(choice, 0) + 1
        model_rank = _rank_bucket(episode.get("first_clicked_prior_rank"))
        human_rank = _rank_bucket(episode.get("target_candidate_rank"))
        model_rank_counts[model_rank] = model_rank_counts.get(model_rank, 0) + 1
        human_rank_counts[human_rank] = human_rank_counts.get(human_rank, 0) + 1
    support = sorted(set(human_counts) | set(model_counts))
    rank_support = sorted(set(model_rank_counts) | set(human_rank_counts))
    return {
        "reference_type": "ground_truth_next_item_proxy",
        "human_trajectory_match_available": False,
        "human_trajectory_match_note": "No aligned human UI action trajectory is present; target-item data is used only as a proxy reference.",
        "human_proxy_target_match_rate": sum(int(x["success"]) for x in episodes) / len(episodes) if episodes else 0.0,
        "human_proxy_target_match_user_bootstrap_95": _bootstrap_user_interval(
            episodes, lambda rows: sum(int(x["success"]) for x in rows) / len(rows) if rows else 0.0),
        "human_proxy_item_jsd": _js_divergence(model_counts, human_counts, support),
        "human_proxy_item_jsd_user_bootstrap_95": _bootstrap_user_interval(
            episodes, lambda rows: _js_divergence(*((lambda counts: (counts[1], counts[0], counts[2]))(_behavior_item_counts_for_bootstrap(rows))))),
        "model_selected_item_gini": _gini(model_counts, support),
        "model_selected_item_gini_user_bootstrap_95": _bootstrap_user_interval(
            episodes, lambda rows: _gini(_behavior_item_counts_for_bootstrap(rows)[1], support)),
        "human_target_item_gini": _gini(human_counts, support),
        "human_target_item_gini_user_bootstrap_95": _bootstrap_user_interval(
            episodes, lambda rows: _gini(_behavior_item_counts_for_bootstrap(rows)[0], support)),
        "model_first_action_category_counts": {category: sum(int(_action_category(x.get("first_action")) == category) for x in episodes) for category in sorted({_action_category(x.get("first_action")) for x in episodes})},
        "model_first_click_rank_counts": model_rank_counts,
        "human_target_prior_rank_counts": human_rank_counts,
        "rank_jsd": _js_divergence(model_rank_counts, human_rank_counts, rank_support),
        "rank_bucket_definition": "1, 2-3, 4-6, 7-12, 13+, not_in_prior",
        "item_distribution_support_size": len(support),
        "distribution_unit": "one decision per episode; model is first clicked item or __no_item_choice__",
        "gini_definition": "concentration of item-count frequencies, not a distance or human-likeness score",
        "jsd_definition": "base-2 Jensen-Shannon divergence after symmetric additive smoothing",
        "jsd_smoothing_alpha": 1e-6,
    }

def summarize_episodes(episodes):
    n = len(episodes); actions = sum(x["total_actions"] for x in episodes)
    success = sum(int(x["success"]) for x in episodes); first = sum(int(x["first_action_correct"]) for x in episodes)
    valid = sum(x["valid_actions"] for x in episodes)
    summary = {"episodes": n, "task_success_rate": success / n if n else 0.0,
               "task_success_rate_wilson_95": _wilson(success, n),
               "action_validity_rate": valid / actions if actions else 0.0,
               "first_action_accuracy": first / n if n else 0.0,
               "first_action_accuracy_wilson_95": _wilson(first, n),
               "mean_steps_success": sum(x["steps"] for x in episodes if x["success"]) / success if success else None,
               "parse_or_generation_failures": sum(x["parse_error"] is not None for x in episodes),
               "json_parseable_rate": sum(int(x["json_parseable"]) for x in episodes) / n if n else 0.0,
               "generation_hit_limit_rate": sum(int(x["generation_hit_limit_count"] > 0) for x in episodes) / n if n else 0.0,
               "target_visible_initial_rate": sum(int(x["target_visible_initial"]) for x in episodes) / n if n else 0.0,
               "target_in_candidate_prior_rate": sum(int(x["target_in_candidate_prior"]) for x in episodes) / n if n else 0.0,
               "metric_scope": "deterministic simulated feed only; next-item target; not a real-web benchmark"}
    summary["behavioral_similarity"] = _behavior_metrics(episodes)
    return summary
