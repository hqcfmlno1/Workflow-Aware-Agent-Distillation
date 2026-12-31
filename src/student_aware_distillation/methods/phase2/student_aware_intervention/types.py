"""Data contracts for pre-execution student-aware intervention."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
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
