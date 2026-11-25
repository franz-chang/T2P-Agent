"""Real GRPO rollout and policy-update stages for T2P-Agent.

Rollouts are sampled from the frozen OPD policy.  Each group shares a frozen
objective, receives four sampled completions, and uses the teacher's action
distribution plus the sequence prior as a scalar reward.  Training applies
the clipped group-relative policy objective to completion log-probabilities.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from t2p.student import (DEFAULT_MODEL_PATH, _parse_first_json, render_prompt,
                         tokenizer_from_processor, validate_output)


def _paths(base, shard, prefix):
    """Keep experiments isolated rather than overwriting a prior model's rollouts."""
    return (base / f"{prefix}_shard{shard}.jsonl",
            base / f"{prefix}_shard{shard}.errors.jsonl")


def _read_jsonl(paths):
    rows, seen = [], set()
    for path in paths:
        with Path(path).open() as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    if row.get("case_id") not in seen:
                        seen.add(row.get("case_id")); rows.append(row)
    return rows


def _reward(output, teacher_action, teacher_distribution, objective):
    """Use only teacher feedback and frozen prefix information."""
    prob = 0.0
    for item in teacher_distribution or []:
        if item.get("action") == output["action"]:
            prob = max(prob, float(item.get("probability", 0.0)))
    if output["action"] == teacher_action:
        prob = max(prob, 1.0)
    action = output["action"]
    clicked = action.get("item_id") if action.get("type") == "CLICK_ITEM" else None
    prior = {x["item_id"]: float(x["score"]) for x in objective.get("sequence_prior", [])}
    return prob + 0.1 * prior.get(clicked, 0.0)


def rollout(args):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
    base = Path(args.artifact_dir); output, errors = _paths(base, args.shard, args.output_prefix)
    success_ids, error_ids = set(), set()
    for path, target in ((output, success_ids), (errors, error_ids)):
        if path.exists():
            for line in path.open():
                if line.strip(): target.add(json.loads(line)["case_id"])
    feedback = _read_jsonl(args.feedback)
    if args.retry_errors:
        # Retry only previously rejected groups.  A completed group always wins
        # over an older error record and is never regenerated.
        retry_ids = error_ids - success_ids
        rows = [x for x in feedback if x["case_id"] in retry_ids and
                int(hashlib.sha256(x["case_id"].encode()).hexdigest(), 16) % args.shards == args.shard]
        resumed = len(success_ids)
    else:
        done = success_ids | error_ids
        rows = [x for x in feedback if x["case_id"] not in done and
                int(hashlib.sha256(x["case_id"].encode()).hexdigest(), 16) % args.shards == args.shard]
        resumed = len(done)
    processor = AutoProcessor.from_pretrained(args.model_path, local_files_only=True)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForImageTextToText.from_pretrained(args.model_path, local_files_only=True,
        device_map={"": 0}, quantization_config=quant)
    model = PeftModel.from_pretrained(model, args.adapter).eval()
    print(f"grpo_rollout_ready shard={args.shard}/{args.shards} pending={len(rows)} resumed={resumed} retry_errors={args.retry_errors}", flush=True)
    with output.open("a") as good, errors.open("a") as bad:
        for index, row in enumerate(rows, 1):
            cid, objective = row["case_id"], row["objective_state"]
            try:
                prompt = render_prompt(objective)
                tokenizer = tokenizer_from_processor(processor)
                tokens = tokenizer(prompt, return_tensors="pt").to(model.device)
                torch.manual_seed(int(cid[:12], 16))
                with torch.inference_mode():
                    sequences = model.generate(**tokens, max_new_tokens=args.max_new_tokens,
                        do_sample=True, temperature=args.temperature, top_p=args.top_p,
                        num_return_sequences=args.group_size)
                candidates = []
                prompt_len = tokens["input_ids"].shape[1]
                for sequence in sequences:
                    text = tokenizer.decode(sequence[prompt_len:], skip_special_tokens=True)
                    try:
                        parsed = _parse_first_json(text)
                        if not validate_output(parsed, objective):
                            continue
                        candidates.append({"completion": text, "output": parsed,
                            "reward": _reward(parsed, row["action"], row.get("action_distribution", []), objective)})
                    except Exception:
                        continue
                if len(candidates) < 2:
                    raise ValueError(f"only_{len(candidates)}_valid_candidates")
                mean = sum(x["reward"] for x in candidates) / len(candidates)
                variance = sum((x["reward"] - mean) ** 2 for x in candidates) / len(candidates)
                std = variance ** 0.5
                if std == 0:
                    raise ValueError("zero_group_reward_variance")
                for candidate in candidates:
                    candidate["advantage"] = (candidate["reward"] - mean) / std
                good.write(json.dumps({"case_id": cid, "objective_state": objective,
                    "teacher_action": row["action"], "candidates": candidates}, ensure_ascii=False) + "\n")
                good.flush(); status = f"ok candidates={len(candidates)}"
            except Exception as exc:
                bad.write(json.dumps({"case_id": cid, "error": str(exc)[:500]}, ensure_ascii=False) + "\n")
                bad.flush(); status = "failed"
            print(f"grpo_rollout {index}/{len(rows)} {status} case={cid}", flush=True)


class _Dataset:
    def __init__(self, rows, tokenizer, max_length):
        self.rows = []
        eos = tokenizer.eos_token_id
        for row in rows:
            prompt_ids = tokenizer(row["prompt"], add_special_tokens=True)["input_ids"]
            answer_ids = tokenizer(row["completion"], add_special_tokens=False)["input_ids"]
            if eos is not None: answer_ids.append(eos)
            if not answer_ids or len(answer_ids) >= max_length: continue
            prompt_ids = prompt_ids[-(max_length - len(answer_ids)):]
            self.rows.append({"input_ids": prompt_ids + answer_ids,
                "attention_mask": [1] * (len(prompt_ids) + len(answer_ids)),
                "labels": [-100] * len(prompt_ids) + answer_ids,
                "advantage": float(row["advantage"])})
    def __len__(self): return len(self.rows)
    def __getitem__(self, i): return self.rows[i]


def _collator(tokenizer):
    import torch
    def collate(rows):
        width = max(len(x["input_ids"]) for x in rows)
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        out = {"input_ids": [], "attention_mask": [], "labels": [], "advantage": []}
        for row in rows:
            amount = width - len(row["input_ids"])
            out["input_ids"].append(row["input_ids"] + [pad] * amount)
            out["attention_mask"].append(row["attention_mask"] + [0] * amount)
            out["labels"].append(row["labels"] + [-100] * amount)
            out["advantage"].append(row["advantage"])
        return {k: torch.tensor(v, dtype=torch.float32 if k == "advantage" else torch.long) for k, v in out.items()}
    return collate


def train(args):
    import torch
    import torch.nn.functional as F
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig, Trainer, TrainingArguments
    groups = _read_jsonl(args.rollouts)
    examples = []
    for group in groups:
        prompt = render_prompt(group["objective_state"])
        for candidate in group["candidates"]:
            examples.append({"prompt": prompt, "completion": candidate["completion"], "advantage": candidate["advantage"]})
    if not examples: raise ValueError("No valid non-degenerate GRPO candidates")
    processor = AutoProcessor.from_pretrained(args.model_path, local_files_only=True)
    tokenizer = tokenizer_from_processor(processor)
    if tokenizer.pad_token_id is None: tokenizer.pad_token = tokenizer.eos_token
    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForImageTextToText.from_pretrained(args.model_path, local_files_only=True,
        torch_dtype=torch.bfloat16, device_map={"": local_rank} if local_rank >= 0 else "auto", quantization_config=quant)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)
    model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    class GRPOTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            advantages = inputs.pop("advantage")
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logits, shifted_labels = outputs.logits[:, :-1, :], labels[:, 1:]
            mask = shifted_labels.ne(-100)
            safe_labels = shifted_labels.masked_fill(~mask, 0)
            token_logps = F.log_softmax(logits.float(), dim=-1).gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
            sequence_logps = (token_logps * mask).sum(-1) / mask.sum(-1).clamp_min(1)
            # Reference equals the frozen rollout policy at update start, so its
            # initial log-ratio is zero; PPO clipping bounds subsequent drift.
            ratio = torch.exp(sequence_logps - sequence_logps.detach())
            clipped = ratio.clamp(1 - args.clip_epsilon, 1 + args.clip_epsilon)
            pg = -torch.minimum(ratio * advantages, clipped * advantages).mean()
            return (pg, outputs) if return_outputs else pg
    train_set = _Dataset(examples, tokenizer, args.max_length)
    ta = TrainingArguments(output_dir=args.output, per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps, learning_rate=args.learning_rate,
        num_train_epochs=args.epochs, logging_steps=1, save_strategy="no", report_to="none", bf16=True,
        remove_unused_columns=False)
    trainer = GRPOTrainer(model=model, args=ta, train_dataset=train_set, data_collator=_collator(tokenizer))
    result = trainer.train()
    if int(os.environ.get("RANK", "0")) == 0:
        Path(args.output).mkdir(parents=True, exist_ok=True)
        model.save_pretrained(args.output); processor.save_pretrained(args.output)
        Path(args.output, "grpo_manifest.json").write_text(json.dumps({"stage": "grpo_policy_update",
            "groups": len(groups), "candidates": len(train_set), "epochs": args.epochs,
            "train_loss": result.training_loss, "init_adapter": args.init_adapter}, indent=2))
    print(json.dumps({"stage":"grpo_policy_update","groups":len(groups),"candidates":len(train_set),"train_loss":result.training_loss}))


def main():
    parser = argparse.ArgumentParser(); sub = parser.add_subparsers(dest="stage", required=True)
    r = sub.add_parser("rollout"); r.add_argument("--feedback", nargs="+", required=True); r.add_argument("--adapter", required=True); r.add_argument("--artifact-dir", required=True); r.add_argument("--output-prefix", default="grpo_rollouts_v2"); r.add_argument("--model-path", default=DEFAULT_MODEL_PATH); r.add_argument("--shard", type=int, required=True); r.add_argument("--shards", type=int, default=6); r.add_argument("--group-size", type=int, default=4); r.add_argument("--max-new-tokens", type=int, default=384); r.add_argument("--temperature", type=float, default=0.8); r.add_argument("--top-p", type=float, default=0.9); r.add_argument("--retry-errors", action="store_true")
    t = sub.add_parser("train"); t.add_argument("--rollouts", nargs="+", required=True); t.add_argument("--init-adapter", required=True); t.add_argument("--output", required=True); t.add_argument("--model-path", default=DEFAULT_MODEL_PATH); t.add_argument("--epochs", type=int, default=1); t.add_argument("--learning-rate", type=float, default=1e-5); t.add_argument("--batch-size", type=int, default=1); t.add_argument("--gradient-accumulation-steps", type=int, default=4); t.add_argument("--max-length", type=int, default=2048); t.add_argument("--clip-epsilon", type=float, default=0.2)
    args = parser.parse_args(); rollout(args) if args.stage == "rollout" else train(args)

if __name__ == "__main__": main()
