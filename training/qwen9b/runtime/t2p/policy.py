"""Shared prompts, constrained action scoring, and QLoRA updates for v2."""
import json
import os
from pathlib import Path

from .retrieval import support, trim_windows
from .protocol import UNKNOWN_STATE, action_support, click_items, merge_states, valid_state


def compact_objective(objective, evidence_ids=(), history_limit=20, prior_limit=12):
    page = objective["page_context"]
    history = objective["history_context"]
    prior = objective["sequence_prior"]
    # Bound prompt length for 11 GB GPUs while retaining recent context and any
    # explicitly cited evidence. Indices stay anchored to the full objective.
    history_keep = set(range(max(0, len(history) - history_limit), len(history)))
    prior_keep = set(range(min(prior_limit, len(prior))))
    for evidence_id in evidence_ids or ():
        try:
            prefix, raw_index = evidence_id.rsplit("_", 1)
            index = int(raw_index)
        except (AttributeError, ValueError):
            continue
        if prefix == "history_item" and 0 <= index < len(history):
            history_keep.add(index)
        elif prefix == "prior_item" and 0 <= index < len(prior):
            prior_keep.add(index)
    return {
        "history": [{"evidence": f"history_item_{i}", "item_id": history[i]["item_id"],
                     **({"title": history[i]["title"]}
                        if i >= len(history) - history_limit else {}),
                     "groups": history[i]["groups"]}
                    for i in sorted(history_keep)],
        "sequence_prior": [{"evidence": f"prior_item_{i}", "item_id": prior[i]["item_id"],
                            "score": prior[i]["score"]} for i in sorted(prior_keep)],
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
    "window. CONTINUE also requires CONTINUE intent; SWITCH requires EXPLORE intent. "
    "Read recent_history in oldest-to-newest order to count the group in the selected window. "
    "Cite a visited step with an item in the favored direction. "
    "Return {} if there is no grounded rule."
)


def reflect_payload(trajectory):
    # Reflection reasons over the sequence, not a repeated copy of each page's
    # entire history. Keep the per-step evidence needed for the tendency rule.
    result = []
    for event in trajectory:
        objective = event["context"]["objective"]
        page = objective["page_context"]
        history = objective["history_context"]
        latest = history[-1] if history else None
        result.append({
            "step": event["step"],
            "latest_history_item": None if latest is None else {
                "item_id": latest["item_id"], "groups": latest["groups"]},
            "recent_history": [{"item_id": card["item_id"], "groups": card["groups"]}
                               for card in history[-5:]],
            "visible_items": [{"item_id": card["item_id"], "groups": card["groups"]}
                              for card in page["visible_items"]],
            "subjective_state": event["context"]["state"],
            "action": event["action"],
            "environment_feedback": event["feedback"],
        })
    return result


def context_for(objective, state, memory, rag_k, exclude=None, exclude_user=None):
    retrieved = memory.search(objective, state, rag_k, exclude, exclude_user=exclude_user)
    context = {"objective": objective, "state": state, "retrieved": retrieved}
    if getattr(memory, "mode", "legacy") != "legacy":
        context["memory_mode"] = memory.mode
    return context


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


class PromptBudgetExceeded(ValueError):
    """A complete multimodal prompt cannot fit the configured token budget."""


def action_code_mode(adapter, trainable):
    """Keep old snapshots compatible, including when resuming or starting OPD."""
    if adapter is None:
        return "per_page_v1" if trainable else "fixed"
    metadata = Path(adapter) / "action_codes.json"
    if not metadata.exists():
        return "fixed"
    mode = json.loads(metadata.read_text())["mode"]
    if mode not in ("fixed", "per_page_v1"):
        raise ValueError(f"Unknown adapter action code layout: {mode}")
    return mode


def action_code_indices(objective, mode):
    """Map each legal action index to a letter index, independent of labels."""
    page = objective["page_context"]
    indices = list(range(len(page["legal_actions"])))
    if mode == "fixed":
        return indices
    if mode != "per_page_v1":
        raise ValueError(f"Unknown action code layout: {mode}")
    # Ignore volatile presentation fields such as heat and page render times.
    key = dumps([objective["history_items"], page["scroll_position"],
                 [card["item_id"] for card in page["visible_items"]]]).encode()
    return sorted(indices, key=lambda i: hashlib.sha256(key + bytes([i])).digest())


from functools import lru_cache
from io import BytesIO
from zipfile import ZipFile


@lru_cache(maxsize=1)
def replay_archive(root):
    path = Path(root) / 'images.zip'
    return ZipFile(BytesIO(path.read_bytes())) if path.is_file() else None


def replay_image(root, relative):
    archive = replay_archive(root)
    if archive is None:
        return Path(root) / relative
    return BytesIO(archive.read(str(relative)))


class QwenPolicy:
    def __init__(self, model_path, adapter=None, trainable=False, quantized=True, max_tokens=8192):
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

        self.torch = torch
        self.code_mode = action_code_mode(adapter, trainable)
        self.max_tokens = max_tokens
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        self.tokenizer = self.processor.tokenizer
        self.device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
        compute_dtype = (torch.bfloat16 if self.device.type == "cuda" and torch.cuda.get_device_capability()[0] >= 8 and torch.cuda.is_bf16_supported()
                         else torch.float16 if self.device.type == "cuda" else torch.float32)
        kwargs = {"local_files_only": True, "device_map": {"": str(self.device)},
                  "dtype": compute_dtype}
        if os.environ.get("T2P_MODEL_PARALLEL") == "1" and not trainable:
            device_count = torch.cuda.device_count()
            if device_count < 2 or device_count > 4:
                raise ValueError("Model-parallel inference requires two to four visible GPUs")
            last = device_count - 1
            with open(os.path.join(model_path, "config.json"), encoding="utf-8") as handle:
                model_config = json.load(handle)
            tied = model_config.get("tie_word_embeddings", True)
            embed_device = last if tied else 0
            head_device = last if tied else max(0, last - 1)
            if device_count == 4 and not tied:
                layer_device = {i: (0 if i < 6 else 1 if i < 16 else 2 if i < 26 else 3)
                                for i in range(32)}
            else:
                layer_device = {i: min(i * device_count // 32, last) for i in range(32)}
            kwargs["device_map"] = {
                "model.visual": 0, "model.language_model.embed_tokens": embed_device,
                "model.language_model.rotary_emb": 0,
                **{f"model.language_model.layers.{i}": layer_device[i] for i in range(32)},
                "model.language_model.norm": head_device, "lm_head": head_device,
            }
        if os.environ.get("T2P_TRAIN_MODEL_PARALLEL") == "1":
            device_count = torch.cuda.device_count()
            if device_count < 2 or device_count > 4:
                raise ValueError("Sharded training requires two to four visible GPUs")
            last = device_count - 1
            with open(os.path.join(model_path, "config.json"), encoding="utf-8") as handle:
                model_config = json.load(handle)
            # Preserve tied embeddings when present. Untied 9B embeddings live on
            # GPU 0 to avoid casting the 3.8 GiB table onto the output-head GPU.
            tied = model_config.get("tie_word_embeddings", True)
            embed_device = last if tied else 0
            head_device = last if tied else max(0, last - 1)
            if device_count == 4 and not tied:
                layer_device = {i: (0 if i < 6 else 1 if i < 16 else 2 if i < 26 else 3)
                                for i in range(32)}
            else:
                layer_device = {i: min(i * device_count // 32, last) for i in range(32)}
            kwargs["device_map"] = {
                "model.visual": 0, "model.language_model.embed_tokens": embed_device,
                "model.language_model.rotary_emb": 0,
                **{f"model.language_model.layers.{i}": layer_device[i] for i in range(32)},
                "model.language_model.norm": head_device, "lm_head": head_device,
            }
        if quantized and self.device.type == "cuda":
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                               bnb_4bit_compute_dtype=compute_dtype)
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
        # Qwen3.5-4B ties input embeddings and lm_head; use their resolved
        # device for token IDs and labels after Accelerate applies the device map.
        self.device = self.model.get_input_embeddings().weight.device
        if trainable:
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model.train(trainable)

    def _encode(self, instruction, payload, objective=None, reserve_tokens=0):
        content = [{"type": "text", "text": instruction + "\n" + dumps(payload)}]
        images = None
        if objective is not None:
            page = objective["page_context"]
            frozen_path = page.get("screenshot", {}).get("path")
            frozen_root = os.environ.get("T2P_REPLAY_IMAGE_ROOT")
            if frozen_path and frozen_root:
                from PIL import Image
                with Image.open(replay_image(frozen_root, frozen_path)) as image:
                    images = [image.convert("RGB")]
            else:
                images = [screenshot(page)]
            content.insert(0, {"type": "image"})
        prompt = self.processor.apply_chat_template([{"role": "user", "content": content}],
                                                    tokenize=False, add_generation_prompt=True,
                                                    enable_thinking=False)
        encoded = self.processor(text=[prompt], images=images, return_tensors="pt", add_special_tokens=False)
        return self._check_length(encoded.to(self.device), reserve_tokens)

    def _check_length(self, encoded, reserve_tokens=0):
        length = encoded["input_ids"].shape[-1]
        if length + reserve_tokens > self.max_tokens:
            raise PromptBudgetExceeded(
                f"Complete multimodal input needs {length} + {reserve_tokens} tokens; "
                f"budget is {self.max_tokens}")
        return encoded

    def _encode_objective(self, instruction, objective, evidence_ids=(), reserve_tokens=0,
                          extra_payload=None):
        last_error = None
        for history_limit, prior_limit in ((20, 12), (12, 8), (6, 4), (3, 2), (1, 0)):
            payload = compact_objective(objective, evidence_ids, history_limit, prior_limit)
            if extra_payload is not None:
                payload = extra_payload(payload)
            try:
                return self._encode(instruction, payload, objective, reserve_tokens)
            except PromptBudgetExceeded as error:
                last_error = error
        raise last_error

    def _action_inputs(self, context):
        objective = context["objective"]
        actions = objective["page_context"]["legal_actions"]
        if not 0 < len(actions) <= 26:
            raise ValueError("The v2 policy supports 1–26 legal actions")
        codes = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:len(actions)])
        ids = [self.tokenizer.encode(code, add_special_tokens=False) for code in codes]
        if any(len(tokens) != 1 for tokens in ids) or len({tokens[0] for tokens in ids}) != len(ids):
            raise ValueError("Legal action codes must be distinct single tokens")
        code_indices = action_code_indices(objective, self.code_mode)
        # Serialize in letter order so list position cannot reveal the answer.
        by_code = [actions[i] for i in sorted(range(len(actions)), key=code_indices.__getitem__)]
        retrieved = context["retrieved"]
        indexed = context.get("memory_mode", "legacy") != "legacy" or (
            bool(retrieved) and "memory_role" in retrieved[0])
        last_error = None
        for count in (len(retrieved), min(3, len(retrieved)), min(1, len(retrieved)), 0):
            cases = trim_windows(retrieved, count)
            def payload_for(compact):
                # Evidence IDs already appear on the compact objective cards.
                # Repeating a long citation list wastes the same budget twice.
                state = {key: value for key, value in context["state"].items()
                         if key != "evidence_ids"}
                return {"objective": compact, "subjective_state": state,
                        "retrieved": cases, "support": support(cases, objective) if indexed else action_support(cases),
                        "legal_action_codes": dict(zip(codes, by_code))}
            try:
                encoded = self._encode_objective(
                    "Choose exactly one legal action. Output its single letter code.",
                    objective, context["state"].get("evidence_ids", []),
                    extra_payload=payload_for)
                # Freeze only evidence that fits, including an empty retrieval.
                if indexed:
                    context["retrieved"] = cases
                break
            except PromptBudgetExceeded as error:
                last_error = error
        else:
            raise last_error
        # Both SFT targets and inference logits use the original legal-action order.
        return encoded, [ids[j][0] for j in code_indices]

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
        encoded = self._encode_objective(STATE_INSTRUCTION, objective, reserve_tokens=320)
        try:
            state = self._generate(encoded, 320)
        except ValueError:
            return UNKNOWN_STATE
        return state if valid_state(state, objective) else UNKNOWN_STATE

    def sample_states(self, objective, count=3):
        """Sample grounded states from one frozen policy snapshot."""
        if count < 1:
            raise ValueError("State sample count must be positive")
        encoded = self._encode_objective(STATE_INSTRUCTION, objective, reserve_tokens=320)
        samples = []
        for _ in range(count):
            with self.torch.inference_mode():
                output = self.model.generate(**encoded, do_sample=True, temperature=0.8,
                                             top_p=0.95, max_new_tokens=320)
            start = encoded["input_ids"].shape[1]
            try:
                candidate = valid_json(self.tokenizer.decode(output[0, start:], skip_special_tokens=True))
            except ValueError:
                continue
            samples.append(candidate)
        return merge_states(samples, objective)

    def analyze(self, trajectory):
        return self._generate(self._encode(REFLECTION_INSTRUCTION, reflect_payload(trajectory),
                                           reserve_tokens=128), 128)

    def distributions(self, context):
        with self.torch.inference_mode():
            logits = self.action_logits(context)
            return (logits.softmax(0).tolist(), self.click_logits(context, logits).softmax(0).tolist())

    def supervised_loss(self, example, reduction="mean"):
        torch = self.torch
        mode = example["mode"]
        if mode == "action":
            context = example["context"]
            logits, ids = self._next_action_logits(context)
            i = context["objective"]["page_context"]["legal_actions"].index(example["target"])
            return -logits.log_softmax(0)[ids[i]]
        answer = self.tokenizer.encode(dumps(example["target"]), add_special_tokens=False)
        answer.append(self.tokenizer.eos_token_id)
        if mode == "state":
            objective = example["objective"]
            encoded = self._encode_objective(
                STATE_INSTRUCTION, objective, example["target"].get("evidence_ids", []),
                reserve_tokens=len(answer))
        elif mode == "reflection":
            encoded = self._encode(REFLECTION_INSTRUCTION, reflect_payload(example["trajectory"]),
                                   reserve_tokens=len(answer))
        else:
            raise ValueError(f"Unknown SFT mode: {mode}")
        prompt_length = encoded["input_ids"].shape[1]
        suffix = torch.tensor([answer], device=self.device)
        encoded["input_ids"] = torch.cat((encoded["input_ids"], suffix), dim=1)
        encoded["attention_mask"] = torch.cat((encoded["attention_mask"], torch.ones_like(suffix)), dim=1)
        if "mm_token_type_ids" in encoded:
            encoded["mm_token_type_ids"] = torch.cat((encoded["mm_token_type_ids"], torch.zeros_like(suffix)), dim=1)
        # Only answer tokens need logits; projecting the entire multimodal
        # prompt to the large Qwen vocabulary can exhaust a 24 GB GPU.
        output = self.model(**self._check_length(encoded), use_cache=False,
                            logits_to_keep=len(answer) + 1)
        logits = output.logits[:, :-1, :].float()
        return torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                                 suffix.to(logits.device).reshape(-1), reduction=reduction)

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=False)
        self.model.save_pretrained(path)
        self.processor.save_pretrained(path)
        (path / "action_codes.json").write_text(dumps({"mode": self.code_mode}) + "\n")
