"""Resumable sharded student rollouts for OPD.

Each process owns one CUDA-visible device and writes a non-overlapping
deterministic shard.  It can therefore be used with any local Qwen checkpoint
and SFT adapter without overwriting a prior experiment.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from t2p.student import _parse_first_json, render_prompt, tokenizer_from_processor, validate_output


def read_done(*paths):
    done = set()
    for path in paths:
        if path.exists():
            for line in path.open():
                if line.strip():
                    try:
                        done.add(json.loads(line)["case_id"])
                    except (KeyError, json.JSONDecodeError):
                        pass
    return done


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--output-prefix", required=True,
                        help="Absolute or relative prefix; shard suffixes are appended.")
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    args = parser.parse_args()
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    prefix = Path(args.output_prefix)
    output = Path(str(prefix) + "_shard%d.jsonl" % args.shard)
    errors = Path(str(prefix) + "_shard%d.errors.jsonl" % args.shard)
    output.parent.mkdir(parents=True, exist_ok=True)
    done = read_done(output, errors)
    rows = []
    for line in Path(args.replay).open():
        if not line.strip():
            continue
        case = json.loads(line)
        cid = case["case_id"]
        if cid not in done and int(hashlib.sha256(cid.encode()).hexdigest(), 16) % args.shards == args.shard:
            rows.append(case)
    processor = AutoProcessor.from_pretrained(args.model_path, local_files_only=True)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path, local_files_only=True, device_map={"": 0}, quantization_config=quant)
    model = PeftModel.from_pretrained(model, args.adapter).eval()
    print("student_rollout_ready shard=%d/%d pending=%d resumed=%d" %
          (args.shard, args.shards, len(rows), len(done)), flush=True)
    with output.open("a") as good, errors.open("a") as bad:
        for index, case in enumerate(rows, 1):
            started = time.time()
            cid, objective = case["case_id"], case["objective_state"]
            try:
                tokenizer = tokenizer_from_processor(processor)
                tokens = tokenizer(render_prompt(objective), return_tensors="pt").to(model.device)
                with torch.inference_mode():
                    sequence = model.generate(**tokens, max_new_tokens=args.max_new_tokens, do_sample=False)
                text = tokenizer.decode(sequence[0][tokens["input_ids"].shape[1]:],
                                                skip_special_tokens=True)
                student_output = _parse_first_json(text)
                if not validate_output(student_output, objective):
                    raise ValueError("invalid_student_output")
                good.write(json.dumps({"case_id": cid, "objective_state": objective,
                                       "student_output": student_output}, ensure_ascii=False) + "\n")
                good.flush()
                status = "ok"
            except Exception as exc:
                bad.write(json.dumps({"case_id": cid, "error": str(exc)[:500]}, ensure_ascii=False) + "\n")
                bad.flush()
                status = "failed"
            print("student_rollout %d/%d %s case=%s seconds=%.1f" %
                  (index, len(rows), status, cid, time.time() - started), flush=True)


if __name__ == "__main__":
    main()
