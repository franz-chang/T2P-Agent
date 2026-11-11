"""Execute the OPD feedback and GRPO advantage-building stages.

Inputs are JSONL artifacts so expensive student rollouts can be resumed and
audited independently from teacher calls. No held-out next-item label is read.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from t2p.student import QwenStudent
from t2p.teacher import ZhipuTeacher


def read_jsonl(path):
    with Path(path).open() as source:
        return [json.loads(line) for line in source if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as target:
        for row in rows:
            target.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_opd(rollout_path, output_path, teacher_config):
    rollouts = read_jsonl(rollout_path)
    teacher = ZhipuTeacher(teacher_config)
    result = QwenStudent().opd(rollouts, teacher.infer_action)
    write_jsonl(output_path, result["cases"])
    Path(str(output_path) + ".manifest.json").write_text(json.dumps({
        "stage": "opd", "input_rollouts": len(rollouts), "completed": result["completed"],
        "failed": result["failed"], "teacher_model": teacher.config["model"]}, indent=2))
    return result


def run_grpo(group_path, output_path, reference_policy, w_seq, w_state, beta):
    groups = read_jsonl(group_path)
    result = QwenStudent.grpo(groups, reference_policy,
                              {"w_seq": w_seq, "w_state": w_state, "beta": beta})
    write_jsonl(output_path, result["groups"])
    Path(str(output_path) + ".manifest.json").write_text(json.dumps({
        "stage": "grpo", "input_groups": len(groups), "groups_kept": result["groups_kept"],
        "candidates_kept": result["candidates_kept"], "reference_policy": reference_policy,
        "weights": result["weights"]}, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="stage", required=True)
    opd = sub.add_parser("opd")
    opd.add_argument("--rollouts", required=True)
    opd.add_argument("--output", required=True)
    opd.add_argument("--teacher-config", default="configs/teacher.json")
    grpo = sub.add_parser("grpo")
    grpo.add_argument("--groups", required=True)
    grpo.add_argument("--output", required=True)
    grpo.add_argument("--reference-policy", required=True)
    grpo.add_argument("--w-seq", type=float, required=True)
    grpo.add_argument("--w-state", type=float, required=True)
    grpo.add_argument("--beta", type=float, default=0.01)
    args = parser.parse_args()
    if args.stage == "opd":
        result = run_opd(args.rollouts, args.output, args.teacher_config)
    else:
        result = run_grpo(args.groups, args.output, args.reference_policy, args.w_seq, args.w_state, args.beta)
    print(json.dumps({k: v for k, v in result.items() if k not in ("cases", "failures", "groups")}, ensure_ascii=False))
