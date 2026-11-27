"""Shared prompts, constrained action scoring, and QLoRA updates for v2."""
import json
from pathlib import Path

from .v2 import UNKNOWN_STATE, action_support, click_items, valid_state


def compact_objective(objective):
    page = objective["page_context"]
    history = objective["history_context"]
    return {
        "history": [{"evidence": f"history_item_{i}", "item_id": card["item_id"],
                     "title": card["title"], "groups": card["groups"]}
                    for i, card in enumerate(history)],
        "sequence_prior": [{"item_id": c["item_id"], "score": c["score"]} for c in objective["sequence_prior"]],
        "page_context": {
            **{key: page[key] for key in ("page_version", "page_type", "scroll_position",
                                        "load_state", "environment_origin", "renderer")},
            "visible_items": [
                {"evidence": f"page_card_{i}", **{key: card[key] for key in (
                    "item_id", "title", "groups", "bbox_id", "bbox_xyxy")}}
                for i, card in enumerate(page["visible_items"])
            ],
        },
    }


STATE_INSTRUCTION = (
    "Predict the current choice state from the objective. Return one JSON object with "
    "preference_profile (at most three [group, HIGH|MEDIUM|LOW] pairs), latent_intent "
    "(type REVISIT|CONTINUE|EXPLORE|COMPARE|UNKNOWN, target_groups of length at most three, "
    "confidence HIGH|MEDIUM|LOW), and evidence_ids. Cite a displayed history or page card "
    "for each preference group. Use only groups shown in the objective."
)
REFLECTION_INSTRUCTION = (
    "Review the completed simulated trajectory. Return at most one JSON tendency with "
    "direction (CONTINUE to favor the latest history item's primary group, SWITCH to favor "
    "other groups), window (3 or 5), min_count (integer from 2 to window), and evidence_steps "
    "(one-based step numbers). Primary group is each item's first group. The rule triggers "
    "when the latest history item's primary group appears at least min_count times in the "
    "window and both sides appear on the page. Cite a step where the rule applies. "
    "Return {} if there is no grounded rule."
)


def reflect_payload(trajectory):
    return [{"step": event["step"], "objective": compact_objective(event["context"]["objective"]),
             "subjective_state": event["context"]["state"], "action": event["action"],
             "environment_feedback": event["feedback"]} for event in trajectory]


def context_for(objective, state, memory, rag_k, exclude=None):
    retrieved = memory.search(objective, state, rag_k, exclude)
    return {"objective": objective, "state": state, "retrieved": retrieved}


def screenshot(page):
    from PIL import Image, ImageDraw

    cards = page["visible_items"]
    height = max((c["bbox_xyxy"][3] + 12 for c in cards), default=80)
    image = Image.new("RGB", (448, height), "#eef2ff")
    draw = ImageDraw.Draw(image)
    draw.text((12, 18), f"Recommendations / page {page['scroll_position'] + 1}", fill="#101827")
    for card in cards:
        x, y, right, bottom = card["bbox_xyxy"]
        draw.rounded_rectangle((x, y, right, bottom), radius=5, fill="white", outline="#b6c2de")
        draw.text((x + 5, y + 6), f"#{card['bbox_id']}  {card['item_id']}", fill="#253969")
        title = card["title"].encode("ascii", "replace").decode()[:28]
        draw.text((x + 5, y + 22), title[:14] + "\n" + title[14:], fill="#152136")
    return image


def dumps(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def valid_json(text):
    value = json.loads(text.strip())
    if not isinstance(value, dict):
        raise ValueError("Expected one JSON object")
    return value


class QwenV2Policy:
    def __init__(self, model_path, adapter=None, trainable=False, quantized=True, max_tokens=8192):
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

        self.torch = torch
        self.max_tokens = max_tokens
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        self.tokenizer = self.processor.tokenizer
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        kwargs = {"local_files_only": True, "device_map": {"": str(self.device)},
                  "dtype": torch.bfloat16 if self.device.type == "cuda" else torch.float32}
        if quantized and self.device.type == "cuda":
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                               bnb_4bit_compute_dtype=torch.bfloat16)
        self.model = AutoModelForImageTextToText.from_pretrained(model_path, **kwargs)
        if trainable and "quantization_config" in kwargs:
            self.model = prepare_model_for_kbit_training(self.model, use_gradient_checkpointing=False)
        if adapter:
            self.model = PeftModel.from_pretrained(self.model, adapter, is_trainable=trainable)
        elif trainable:
            self.model = get_peft_model(self.model, LoraConfig(
                r=16, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            ))
        if trainable:
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model.train(trainable)

    def _encode(self, instruction, payload, objective=None):
        content = [{"type": "text", "text": instruction + "\n" + dumps(payload)}]
        images = None
        if objective is not None:
            images = [screenshot(objective["page_context"])]
            content.insert(0, {"type": "image"})
        prompt = self.processor.apply_chat_template([{"role": "user", "content": content}],
                                                    tokenize=False, add_generation_prompt=True,
                                                    enable_thinking=False)
        encoded = self.processor(text=[prompt], images=images, return_tensors="pt", add_special_tokens=False)
        return self._check_length(encoded.to(self.device))

    def _check_length(self, encoded):
        if encoded["input_ids"].shape[-1] > self.max_tokens:
            raise ValueError(f"Prompt exceeds {self.max_tokens} tokens; use a larger --max-tokens or less context")
        return encoded

    def _action_inputs(self, context):
        objective = context["objective"]
        actions = objective["page_context"]["legal_actions"]
        if not 0 < len(actions) <= 26:
            raise ValueError("The v2 policy supports 1–26 legal actions")
        codes = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:len(actions)])
        ids = [self.tokenizer.encode(code, add_special_tokens=False) for code in codes]
        if any(len(tokens) != 1 for tokens in ids) or len({tokens[0] for tokens in ids}) != len(ids):
            raise ValueError("Legal action codes must be distinct single tokens")
        retrieved = context["retrieved"]
        payload = {"objective": compact_objective(objective), "subjective_state": context["state"],
                   "retrieved": retrieved, "support": action_support(retrieved),
                   "legal_action_codes": dict(zip(codes, actions))}
        encoded = self._encode("Choose exactly one legal action. Output its single letter code.",
                               payload, objective)
        return encoded, [tokens[0] for tokens in ids]

    def _next_action_logits(self, context):
        encoded, ids = self._action_inputs(context)
        result = self.model(**encoded, use_cache=False, logits_to_keep=1)
        return result.logits[0, -1].float(), ids

    def action_logits(self, context):
        logits, ids = self._next_action_logits(context)
        return logits[ids]

    def click_logits(self, context, logits=None):
        objective = context["objective"]
        if logits is None:
            logits = self.action_logits(context)
        actions = objective["page_context"]["legal_actions"]
        return self.torch.stack([self.torch.logsumexp(logits[[j for j, action in enumerate(actions)
                                                            if action.get("item_id") == item]], dim=0)
                                 for item in click_items(objective)])

    def _generate(self, encoded, max_new_tokens):
        with self.torch.inference_mode():
            out = self.model.generate(**encoded, do_sample=False, max_new_tokens=max_new_tokens)
        start = encoded["input_ids"].shape[1]
        return valid_json(self.tokenizer.decode(out[0, start:], skip_special_tokens=True))

    def state(self, objective):
        encoded = self._encode(STATE_INSTRUCTION, compact_objective(objective), objective)
        try:
            state = self._generate(encoded, 320)
        except ValueError:
            return UNKNOWN_STATE
        return state if valid_state(state, objective) else UNKNOWN_STATE

    def analyze(self, trajectory):
        return self._generate(self._encode(REFLECTION_INSTRUCTION, reflect_payload(trajectory)), 128)

    def distributions(self, context):
        with self.torch.inference_mode():
            logits = self.action_logits(context)
            return (logits.softmax(0).tolist(), self.click_logits(context, logits).softmax(0).tolist())

    def supervised_loss(self, example):
        torch = self.torch
        mode = example["mode"]
        if mode == "action":
            context = example["context"]
            logits, ids = self._next_action_logits(context)
            i = context["objective"]["page_context"]["legal_actions"].index(example["target"])
            return -logits.log_softmax(0)[ids[i]]
        if mode == "state":
            objective = example["objective"]
            encoded = self._encode(STATE_INSTRUCTION, compact_objective(objective), objective)
        elif mode == "reflection":
            encoded = self._encode(REFLECTION_INSTRUCTION, reflect_payload(example["trajectory"]))
        else:
            raise ValueError(f"Unknown SFT mode: {mode}")
        answer = self.tokenizer.encode(dumps(example["target"]), add_special_tokens=False)
        answer.append(self.tokenizer.eos_token_id)
        prompt_length = encoded["input_ids"].shape[1]
        suffix = torch.tensor([answer], device=self.device)
        encoded["input_ids"] = torch.cat((encoded["input_ids"], suffix), dim=1)
        encoded["attention_mask"] = torch.cat((encoded["attention_mask"], torch.ones_like(suffix)), dim=1)
        if "mm_token_type_ids" in encoded:
            encoded["mm_token_type_ids"] = torch.cat((encoded["mm_token_type_ids"], torch.zeros_like(suffix)), dim=1)
        labels = encoded["input_ids"].clone()
        labels[:, :prompt_length] = -100
        return self.model(**self._check_length(encoded), labels=labels, use_cache=False).loss

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=False)
        self.model.save_pretrained(path)
        self.processor.save_pretrained(path)
