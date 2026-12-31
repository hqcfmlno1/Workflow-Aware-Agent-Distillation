"""Reference implementation of the Phase 2 Keep/Rewrite protocol.

This module is deliberately independent of a model server, Docker runner and
teacher API. It defines the decision boundary that a rollout runner can call
before executing a student action. A Rewrite is executed immediately, so the
next student state must be built from the returned observation.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from random import Random
from typing import Literal, Protocol

DecisionKind = Literal["keep", "rewrite"]
TrainingRoute = Literal["dpo", "keep_kl", "skip"]


@dataclass(frozen=True)
class StudentProposal:
    """Reasoning and action proposed for the current state."""

    reasoning: str
    action: str
    is_submission: bool = False


@dataclass(frozen=True)
class ReviewRequest:
    """The pre-execution context sent to the teacher."""

    history: tuple[object, ...]
    latest_observation: object | None
    proposal: StudentProposal
    trigger: str


@dataclass(frozen=True)
class TeacherDecision:
    """Teacher decision for one reviewed student proposal."""

    kind: DecisionKind
    replacement: StudentProposal | None = None

    def __post_init__(self) -> None:
        if self.kind == "rewrite" and self.replacement is None:
            raise ValueError("a rewrite decision requires a replacement proposal")
        if self.kind == "keep" and self.replacement is not None:
            raise ValueError("a keep decision cannot carry a replacement proposal")


@dataclass(frozen=True)
class InterventionResult:
    """Result after the selected proposal has been executed."""

    reviewed: bool
    trigger: str | None
    decision: TeacherDecision | None
    executed_proposal: StudentProposal
    observation: object

    @property
    def training_route(self) -> TrainingRoute:
        if not self.reviewed or self.decision is None:
            return "skip"
        return "dpo" if self.decision.kind == "rewrite" else "keep_kl"


@dataclass(frozen=True)
class ReviewConfig:
    """Review policy used by a rollout campaign."""

    random_review_rate: float = 0.4
    review_submissions: bool = True
    hard_trigger_priority: tuple[str, ...] = (
        "loop",
        "malformed_output",
        "empty_command",
        "tool_failure",
        "unchanged_observation",
        "observation_conflict",
    )

    def __post_init__(self) -> None:
        if not 0.0 <= self.random_review_rate <= 1.0:
            raise ValueError("random_review_rate must be between 0 and 1")


class Teacher(Protocol):
    def review(self, request: ReviewRequest) -> TeacherDecision:
        """Review a proposal before its action is executed."""


Executor = Callable[[StudentProposal], object]


class InterventionController:
    """Apply deterministic review routing around a student proposal."""

    def __init__(self, config: ReviewConfig | None = None, *, seed: int = 42) -> None:
        self.config = config or ReviewConfig()
        self._rng = Random(seed)

    def select_trigger(
        self,
        *,
        trigger_names: Iterable[str] = (),
        is_submission: bool = False,
    ) -> str | None:
        """Return the hard trigger or random-review marker for this proposal."""

        supplied = set(trigger_names)
        for trigger in self.config.hard_trigger_priority:
            if trigger in supplied:
                return trigger
        if is_submission and self.config.review_submissions:
            return "submission"
        if self._rng.random() < self.config.random_review_rate:
            return "random_review"
        return None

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
        """Review when selected, execute the chosen proposal, and return its state.

        The executor is called exactly once. A rewrite is executed before the
        caller asks the student for its next turn, preserving the real
        intervention-produced observation.
        """

        trigger = self.select_trigger(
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
