"""Optimize a new LoRA policy from on-policy teacher feedback."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from t2p.student import QwenStudent, SFTConfig, export_sft_jsonl

def main():
    p = argparse.ArgumentParser(); p.add_argument("--feedback", nargs="+", required=True); p.add_argument("--init-adapter", required=True); p.add_argument("--output", required=True)
    p.add_argument("--model-path", default=SFTConfig.model_path); p.add_argument("--epochs", type=int, default=1); p.add_argument("--max-steps", type=int, default=-1); p.add_argument("--batch-size", type=int, default=1); p.add_argument("--gradient-accumulation-steps", type=int, default=8); args = p.parse_args()
    merged = Path(args.output).parent / "opd_feedback_merged.jsonl"; seen = set(); count = 0
    with merged.open("w") as w:
        for source in args.feedback:
            with Path(source).open() as f:
                for line in f:
                    if not line.strip(): continue
                    row = json.loads(line)
                    if row.get("case_id") in seen: continue
                    seen.add(row.get("case_id")); w.write(line); count += 1
    pairs = Path(args.output).parent / "opd_pairs.jsonl"; export_sft_jsonl(merged, pairs)
    cfg = SFTConfig(model_path=args.model_path, init_adapter_path=args.init_adapter, output_dir=args.output, epochs=args.epochs, max_steps=args.max_steps, batch_size=args.batch_size, gradient_accumulation_steps=args.gradient_accumulation_steps, learning_rate=5e-5)
    result = QwenStudent(cfg).sft(merged); Path(args.output).mkdir(parents=True, exist_ok=True)
    (Path(args.output) / "opd_manifest.json").write_text(json.dumps({"stage":"opd_policy_update", "feedback_cases":count, "init_adapter":args.init_adapter, "train_loss":getattr(result,"training_loss",None), "epochs":args.epochs, "max_steps":args.max_steps}, indent=2))
    print(json.dumps({"stage":"opd_policy_update", "feedback_cases":count, "train_loss":getattr(result,"training_loss",None)}))

if __name__ == "__main__": main()
