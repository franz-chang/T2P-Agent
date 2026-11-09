"""Run Qwen3.5-2B QLoRA SFT from completed T2P teacher replay cases."""
import argparse
import sys
from pathlib import Path

# Permit direct execution from the repository root or through an absolute path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from t2p.student import QwenStudent, SFTConfig, export_sft_jsonl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", default="data/replay/train_zhipu_batch10.jsonl")
    parser.add_argument("--output", default="artifacts/student_qwen35_sft")
    parser.add_argument("--model-path", default=SFTConfig.model_path)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    args = parser.parse_args()
    pairs = Path(args.output).parent / "sft_pairs.jsonl"
    count = export_sft_jsonl(args.replay, pairs)
    print("prepared_teacher_cases", count, "pairs", pairs)
    cfg = SFTConfig(model_path=args.model_path, output_dir=args.output, epochs=args.epochs,
        max_steps=args.max_steps, max_length=args.max_length, batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps)
    result = QwenStudent(cfg).sft(args.replay)
    print("train_loss", result.training_loss)


if __name__ == "__main__":
    main()
