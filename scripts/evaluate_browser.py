"""Evaluate a student adapter on held-out simulated browsing tasks."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from t2p.browser import LoadedQwenPolicy, M1Policy, RandomPolicy, evaluate_policy, summarize_episodes
from t2p.prior import PriorPredictor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--checkpoint", default="artifacts/m1_gru.pt")
    parser.add_argument("--model-path", default="")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--policy", choices=["student", "m1", "random"], default="student")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--episode-manifest", default=None)
    parser.add_argument("--max-episodes", type=int, default=200)
    parser.add_argument("--page-size", type=int, default=12)
    parser.add_argument("--max-steps", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    data, output_dir = Path(args.data), Path(args.output_dir)
    sequences = json.loads((data / (args.split + "_sequences.json")).read_text())
    items = json.loads((data / "items.json").read_text())
    output_dir.mkdir(parents=True, exist_ok=True)
    prior = PriorPredictor(args.checkpoint)
    if args.episode_manifest:
        manifest = json.loads(Path(args.episode_manifest).read_text())
    else:
        from t2p.browser import _episode_manifest
        manifest = _episode_manifest(sequences, args.max_episodes, args.seed)
        (output_dir / "episode_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    if args.policy == "student":
        if not args.model_path:
            parser.error("--model-path is required for --policy student")
        policy = LoadedQwenPolicy(args.model_path, args.adapter)
    elif args.policy == "m1":
        policy = M1Policy()
    else:
        policy = RandomPolicy(args.seed)
    episodes = evaluate_policy(policy, sequences, prior, items, len(manifest), args.page_size, args.max_steps,
                               args.max_new_tokens, episode_manifest=manifest, policy_name=args.policy)
    with (output_dir / "browser_eval.jsonl").open("w") as handle:
        for episode in episodes:
            handle.write(json.dumps(episode, ensure_ascii=False) + "\n")
    metrics = summarize_episodes(episodes)
    metrics.update({"split": args.split, "page_size": args.page_size, "max_steps": args.max_steps,
                    "model_path": args.model_path, "adapter": args.adapter, "policy": args.policy,
                    "seed": args.seed, "episode_manifest": str(args.episode_manifest) if args.episode_manifest else str(output_dir / "episode_manifest.json"),
                    "max_new_tokens": args.max_new_tokens})
    (output_dir / "browser_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(json.dumps(metrics, ensure_ascii=False))


if __name__ == "__main__":
    main()
