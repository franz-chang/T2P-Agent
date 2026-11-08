"""Student output contract and training stage interfaces."""
from .replay import validate_teacher_state


def validate_output(output, objective):
    state = dict(output["subjective_state"])
    state["evidence_ids"] = output.get("retrieval_evidence_ids", [])
    if not validate_teacher_state(state, objective):
        return False
    return output["action"] in objective["page_context"]["legal_actions"]


class StudentPlaceholder:
    def generate(self, objective, retrieved_cases):
        raise NotImplementedError("Configure Qwen-4B-VL checkpoint and inference backend")

    def sft(self, completed_train_cases):
        raise NotImplementedError("Replay SFT backend and model weights required")

    def opd(self, student_rollouts, teacher_action_api):
        raise NotImplementedError("On-policy teacher action feedback API required")

    def grpo(self, rollout_groups, frozen_opd_policy, validation_weights):
        raise NotImplementedError("Run only after SFT and OPD checkpoints exist")
