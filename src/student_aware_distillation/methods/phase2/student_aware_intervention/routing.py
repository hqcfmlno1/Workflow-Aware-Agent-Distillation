"""Training-objective routing for reviewed student proposals."""

from __future__ import annotations

from .types import InterventionResult, StudentProposal


def make_training_record(
    *,
    history_id: str,
    student_proposal: StudentProposal,
    result: InterventionResult,
) -> dict[str, object]:
    """Create a compact routed training record for one intervention result."""

    if result.training_route == "dpo":
        assert result.decision is not None and result.decision.replacement is not None
        return {
            "history_id": history_id,
            "route": "dpo",
            "chosen": result.decision.replacement,
            "rejected": student_proposal,
            "trigger": result.trigger,
        }
    if result.training_route == "keep_kl":
        return {
            "history_id": history_id,
            "route": "keep_kl",
            "completion": student_proposal,
            "trigger": result.trigger,
        }
    return {"history_id": history_id, "route": "skip"}
