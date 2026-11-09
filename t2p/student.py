"""Executable Qwen student stage for T2P-Agent.

SFT uses only completed teacher replay records. The next-item label is never
rendered into the student prompt, preserving the causal boundary.
"""
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

from .replay import validate_teacher_state

DEFAULT_MODEL_PATH = "/home/staff_xiaobo_jin/xbjin_data/models/modelscope-cache/Qwen/Qwen3___5-2B"


def validate_output(output, objective):
    state = dict(output["subjective_state"])
    state["evidence_ids"] = output.get("retrieval_evidence_ids", [])
    return (validate_teacher_state(state, objective)
            and output["action"] in objective["page_context"]["legal_actions"])


def _compact_objective(objective: Dict[str, Any]) -> Dict[str, Any]:
    page = objective["page_context"]
    return {
        "history": [{"id": x["item_id"], "title": x["title"], "groups": x["groups"]}
                    for x in objective.get("history_context", [])[-20:]],
        "page_version": page["page_version"],
        "visible_items": [{"card": x["bbox_id"], "id": x["item_id"], "title": x["title"], "groups": x["groups"]}
                          for x in page["visible_items"]],
        "sequence_prior": [{"id": x["item_id"], "score": round(float(x["score"]), 4)}
                           for x in objective.get("sequence_prior", [])[:12]],
        "legal_actions": page["legal_actions"],
    }


def render_prompt(objective: Dict[str, Any]) -> str:
    frozen = json.dumps(_compact_objective(objective), ensure_ascii=False, separators=(",", ":"))
    return ("You are a recommender interaction agent. Infer user state only from the frozen objective "
            "below, then select exactly one legal action. Return one JSON object and no markdown with keys "
            "subjective_state, action, retrieval_evidence_ids. subjective_state must contain preference_profile, "
            "latent_intent, evidence_ids. Evidence IDs must use history_item_N, page_card_N, prior_item_N, or "
            "page_version_<version>.\nOBJECTIVE=" + frozen + "\nOUTPUT=")


def target_from_case(case: Dict[str, Any]) -> Dict[str, Any]:
    return {"subjective_state": case["subjective_state"], "action": case["action"],
            "retrieval_evidence_ids": case.get("evidence_ids", [])}


def _parse_first_json(text: str) -> Dict[str, Any]:
    """Accept a single JSON object even if generation appends an EOS explanation."""
    start = text.find("{")
    if start < 0:
        raise ValueError("Student generation did not contain a JSON object")
    try:
        value, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError as exc:
        raise ValueError("Student generation contained malformed JSON") from exc
    return value


def completed_cases(source: Union[str, Path, Iterable[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    if isinstance(source, (str, Path)):
        with Path(source).open() as handle:
            cases = [json.loads(line) for line in handle if line.strip()]
    else:
        cases = list(source)
    valid = [x for x in cases if x.get("teacher_status") == "complete" and x.get("subjective_state")]
    if not valid:
        raise ValueError("No completed teacher replay cases were supplied for SFT")
    return valid


def export_sft_jsonl(source, output) -> int:
    """Materialize auditable SFT pairs without leaking behavior labels."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    cases = completed_cases(source)
    with output.open("w") as writer:
        for case in cases:
            writer.write(json.dumps({"case_id": case.get("case_id"),
                "prompt": render_prompt(case["objective_state"]), "target": target_from_case(case)},
                ensure_ascii=False) + "\n")
    return len(cases)


@dataclass
class SFTConfig:
    model_path: str = DEFAULT_MODEL_PATH
    adapter_path: Optional[str] = None
    output_dir: str = "artifacts/student_qwen35_sft"
    max_length: int = 2048
    learning_rate: float = 2e-4
    epochs: int = 1
    max_steps: int = -1
    batch_size: int = 1
    gradient_accumulation_steps: int = 8
    lora_rank: int = 16
    load_in_4bit: bool = True


class _TokenDataset:
    def __init__(self, examples, tokenizer, max_length):
        self.rows = []
        eos = tokenizer.eos_token_id
        for example in examples:
            prompt_ids = tokenizer(example["prompt"], add_special_tokens=True)["input_ids"]
            answer = json.dumps(example["target"], ensure_ascii=False, separators=(",", ":"))
            answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"] + ([] if eos is None else [eos])
            if len(answer_ids) >= max_length:
                raise ValueError("max_length is too small for a teacher target")
            prompt_ids = prompt_ids[-(max_length - len(answer_ids)):]
            self.rows.append({"input_ids": prompt_ids + answer_ids,
                              "attention_mask": [1] * (len(prompt_ids) + len(answer_ids)),
                              "labels": [-100] * len(prompt_ids) + answer_ids})

    def __len__(self): return len(self.rows)
    def __getitem__(self, index): return self.rows[index]


def _collator(tokenizer):
    import torch
    def collate(rows):
        width = max(len(x["input_ids"]) for x in rows)
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        result = {"input_ids": [], "attention_mask": [], "labels": []}
        for row in rows:
            amount = width - len(row["input_ids"])
            result["input_ids"].append(row["input_ids"] + [pad] * amount)
            result["attention_mask"].append(row["attention_mask"] + [0] * amount)
            result["labels"].append(row["labels"] + [-100] * amount)
        return {k: torch.tensor(v, dtype=torch.long) for k, v in result.items()}
    return collate


class QwenStudent:
    """Qwen3.5-2B QLoRA SFT; OPD/GRPO remain separately budgeted stages."""
    def __init__(self, config: Optional[SFTConfig] = None): self.config = config or SFTConfig()

    def generate(self, objective, retrieved_cases=None, max_new_tokens=384):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
        kwargs = {"local_files_only": True, "device_map": "auto"}
        if self.config.load_in_4bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16)
        processor = AutoProcessor.from_pretrained(self.config.model_path, local_files_only=True)
        model = AutoModelForImageTextToText.from_pretrained(self.config.model_path, **kwargs).eval()
        if self.config.adapter_path:
            model = PeftModel.from_pretrained(model, self.config.adapter_path).eval()
        tokens = processor.tokenizer(render_prompt(objective), return_tensors="pt").to(model.device)
        with torch.inference_mode(): generated = model.generate(**tokens, max_new_tokens=max_new_tokens, do_sample=False)
        text = processor.tokenizer.decode(generated[0][tokens["input_ids"].shape[1]:], skip_special_tokens=True)
        output = _parse_first_json(text)
        if not validate_output(output, objective): raise ValueError("Student emitted invalid or illegal output")
        return output

    def sft(self, completed_train_cases, config: Optional[SFTConfig] = None):
        import torch
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig, Trainer, TrainingArguments
        cfg = config or self.config
        cases = completed_cases(completed_train_cases)
        examples = [{"prompt": render_prompt(x["objective_state"]), "target": target_from_case(x)} for x in cases]
        processor = AutoProcessor.from_pretrained(cfg.model_path, local_files_only=True)
        tokenizer = processor.tokenizer
        if tokenizer.pad_token_id is None: tokenizer.pad_token = tokenizer.eos_token
        kwargs = {"local_files_only": True, "device_map": "auto", "torch_dtype": torch.bfloat16}
        if cfg.load_in_4bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForImageTextToText.from_pretrained(cfg.model_path, **kwargs)
        model.config.use_cache = False
        if cfg.load_in_4bit: model = prepare_model_for_kbit_training(model)
        # Do not use PEFT's ``all-linear`` shortcut: Qwen3.5 also has a Conv3d
        # vision patch encoder, which older PEFT releases try to wrap by mistake.
        model = get_peft_model(model, LoraConfig(r=cfg.lora_rank, lora_alpha=cfg.lora_rank * 2,
            lora_dropout=0.05, bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM"))
        args = TrainingArguments(output_dir=cfg.output_dir, per_device_train_batch_size=cfg.batch_size,
            gradient_accumulation_steps=cfg.gradient_accumulation_steps, learning_rate=cfg.learning_rate,
            num_train_epochs=cfg.epochs, max_steps=cfg.max_steps, logging_steps=1, save_strategy="no",
            report_to="none", bf16=True, remove_unused_columns=False)
        trainer = Trainer(model=model, args=args, train_dataset=_TokenDataset(examples, tokenizer, cfg.max_length),
                          data_collator=_collator(tokenizer))
        result = trainer.train()
        Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
        model.save_pretrained(cfg.output_dir)
        processor.save_pretrained(cfg.output_dir)
        (Path(cfg.output_dir) / "training_manifest.json").write_text(json.dumps({"stage": "sft",
            "teacher_cases": len(cases), "model_path": cfg.model_path, "max_steps": cfg.max_steps,
            "epochs": cfg.epochs, "train_loss": getattr(result, "training_loss", None)}, indent=2))
        return result

    def opd(self, student_rollouts, teacher_action_api):
        raise NotImplementedError("OPD requires a separately budgeted on-policy teacher-feedback run")
    def grpo(self, rollout_groups, frozen_opd_policy, validation_weights):
        raise NotImplementedError("GRPO requires an OPD checkpoint and fixed validation reward weights")


StudentPlaceholder = QwenStudent
