"""Pre-execution intervention controller."""

from __future__ import annotations

from collections.abc import Iterable

from .policy import ReviewPolicy
from .types import (
    Executor,
    InterventionResult,
    ReviewConfig,
    ReviewRequest,
    StudentProposal,
    Teacher,
)


class InterventionController:
    """Apply review routing around a student proposal."""

    def __init__(self, config: ReviewConfig | None = None, *, seed: int = 42) -> None:
        self.policy = ReviewPolicy(config, seed=seed)

    def intervene(
        self,
        *,
        history: Iterable[object],
        latest_observation: object | None,
        proposal: StudentProposal,
        teacher: Teacher,
        executor: Executor,
        trigger_names: Iterable[str] = (),
    ) -> InterventionResult:
        """Review when selected, execute once, and return the next observation.

        A Rewrite is executed before the caller asks the student for its next
        turn, preserving the intervention-produced observation.
        """

        trigger = self.policy.select_trigger(
            trigger_names=trigger_names,
            is_submission=proposal.is_submission,
        )
        if trigger is None:
            decision = None
            selected = proposal
            reviewed = False
        else:
            request = ReviewRequest(
                history=tuple(history),
                latest_observation=latest_observation,
                proposal=proposal,
                trigger=trigger,
            )
            decision = teacher.review(request)
            selected = decision.replacement if decision.kind == "rewrite" else proposal
            reviewed = True

        observation = executor(selected)
        return InterventionResult(
            reviewed=reviewed,
            trigger=trigger,
            decision=decision,
            executed_proposal=selected,
            observation=observation,
        )
