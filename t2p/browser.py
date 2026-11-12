"""Executable simulated browsing environment and evaluation utilities.

This evaluates a policy on held-out next-item tasks in the project's frozen,
reconstructed feed. It is not presented as a real-web benchmark: pages,
actions, and validators are local and deterministic.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .student import _parse_first_json, render_prompt, tokenizer_from_processor, validate_output


def _page_version(page: Dict[str, Any]) -> str:
    import hashlib
    payload = json.dumps(page, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


@dataclass
class SimulatedBrowserEnv:
    """A deterministic multi-page feed with a hidden next-item target."""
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
        visible = [
            {"item_id": row["item_id"], "bbox_id": offset,
             "bbox_xyxy": [20 + (offset % 4) * 220, 20 + (offset // 4) * 150,
                           220 + (offset % 4) * 220, 150 + (offset // 4) * 150],
             "title": self.items[row["item_id"]]["title"],
             "groups": self.items[row["item_id"]]["groups"]}
            for offset, row in enumerate(selected)
        ]
        legal = [{"type": "CLICK_ITEM", "item_id": x["item_id"], "bbox_id": x["bbox_id"]} for x in visible]
        if start + self.page_size < len(candidates):
            legal.append({"type": "NAVIGATE", "destination": "next_page"})
        page = {"page_type": "feed", "visible_items": visible, "legal_actions": legal,
                "scroll_position": self.page_index, "load_state": "complete",
                "screenshot_path": None, "environment_origin": "simulated",
                "renderer": "fixed_4_column_v1"}
        page["page_version"] = _page_version(page)
        return {
            "history_items": self.history,
            "history_context": [{"item_id": item, "title": self.items[item]["title"],
                                 "groups": self.items[item]["groups"]} for item in self.history[-50:]],
            "page_context": page, "sequence_prior": candidates}

    def oracle_action(self) -> Dict[str, Any]:
        """Diagnostic upper bound for deterministic page construction."""
        objective = self.objective()
        for action in objective["page_context"]["legal_actions"]:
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
                x.get("type") == "NAVIGATE" for x in objective["page_context"]["legal_actions"]
            ):
                self.page_index += 1
                reason = "navigated"
            else:
                self.done = True
                reason = "illegal_navigation"
        if self.steps >= self.max_steps and not self.done:
            self.done = True
            reason = "step_budget_exhausted"
        event = {"step": self.steps, "page_index": self.page_index, "valid": valid,
                 "action": action, "result": reason}
        self.trajectory.append(event)
        return event


class LoadedQwenPolicy:
    """A Qwen+LoRA policy loaded once for many browser episodes."""
    def __init__(self, model_path: str, adapter_path: Optional[str] = None):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                  bnb_4bit_compute_dtype=torch.bfloat16)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path, local_files_only=True, device_map={"": 0}, quantization_config=quant)
        if adapter_path:
            self.model = PeftModel.from_pretrained(self.model, adapter_path)
        self.model.eval()

    def act(self, objective: Dict[str, Any], max_new_tokens: int = 384) -> Dict[str, Any]:
        tokenizer = tokenizer_from_processor(self.processor)
        tokens = tokenizer(render_prompt(objective), return_tensors="pt").to(self.model.device)
        with self.torch.inference_mode():
            generated = self.model.generate(**tokens, max_new_tokens=max_new_tokens, do_sample=False)
        text = tokenizer.decode(
            generated[0][tokens["input_ids"].shape[1]:], skip_special_tokens=True)
        return _parse_first_json(text)


def evaluate_policy(policy: Any, sequences: Dict[str, List[str]], prior: Any, items: Dict[str, Any],
                    max_episodes: int = 200, page_size: int = 12, max_steps: int = 3,
                    max_new_tokens: int = 128) -> List[Dict[str, Any]]:
    """Evaluate held-out prefixes; policy must expose an act method."""
    episodes: List[Dict[str, Any]] = []
    for user, sequence in sequences.items():
        for index in range(1, len(sequence)):
            if len(episodes) >= max_episodes:
                return episodes
            env = SimulatedBrowserEnv(sequence[:index], sequence[index], prior, items, page_size, max_steps)
            first_expected = env.oracle_action()
            parse_error: Optional[str] = None
            while not env.done:
                try:
                    output = policy.act(env.objective(), max_new_tokens=max_new_tokens)
                except Exception as exc:
                    output = {}
                    parse_error = str(exc)[:300]
                env.step(output)
            episodes.append({
                "user": user, "prefix_length": index, "target_item": env.target_item,
                "success": env.success, "steps": env.steps, "first_action_expected": first_expected,
                "first_action": env.trajectory[0]["action"] if env.trajectory else None,
                "first_action_correct": bool(env.trajectory and env.trajectory[0]["action"] == first_expected),
                "valid_actions": sum(int(x["valid"]) for x in env.trajectory),
                "total_actions": len(env.trajectory), "parse_error": parse_error,
                "trajectory": env.trajectory})
            print("browser_episode %d/%d success=%s steps=%d" %
                  (len(episodes), max_episodes, env.success, env.steps), flush=True)
    return episodes


def summarize_episodes(episodes: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(episodes)
    actions = sum(x["total_actions"] for x in episodes)
    successes = [x for x in episodes if x["success"]]
    return {
        "episodes": n,
        "task_success_rate": (len(successes) / n if n else 0.0),
        "action_validity_rate": (sum(x["valid_actions"] for x in episodes) / actions if actions else 0.0),
        "first_action_accuracy": (sum(x["first_action_correct"] for x in episodes) / n if n else 0.0),
        "mean_steps_success": (sum(x["steps"] for x in successes) / len(successes) if successes else None),
        "parse_or_generation_failures": sum(x["parse_error"] is not None for x in episodes),
        "metric_scope": "deterministic simulated feed only; not a real-web benchmark"}
