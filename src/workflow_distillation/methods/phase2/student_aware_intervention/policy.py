"""Review-trigger selection for the student-aware intervention method."""

from __future__ import annotations

from collections.abc import Iterable
from random import Random

from .types import ReviewConfig


class ReviewPolicy:
    """Select hard-trigger or seeded random review for a proposal."""

    def __init__(self, config: ReviewConfig | None = None, *, seed: int = 42) -> None:
        self.config = config or ReviewConfig()
        self._rng = Random(seed)

    def select_trigger(
        self,
        *,
        trigger_names: Iterable[str] = (),
        is_submission: bool = False,
    ) -> str | None:
        supplied = set(trigger_names)
        for trigger in self.config.hard_trigger_priority:
            if trigger in supplied:
                return trigger
        if is_submission and self.config.review_submissions:
            return "submission"
        if self._rng.random() < self.config.random_review_rate:
            return "random_review"
        return None
