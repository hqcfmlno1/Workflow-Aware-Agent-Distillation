from dataclasses import dataclass

import pytest

from student_aware_distillation.methods.phase2.student_aware_intervention import (
    InterventionController,
    ReviewConfig,
    ReviewRequest,
    StudentProposal,
    TeacherDecision,
    make_training_record,
)


@dataclass
class StubTeacher:
    decision: TeacherDecision
    requests: list[ReviewRequest]

    def review(self, request: ReviewRequest) -> TeacherDecision:
        self.requests.append(request)
        return self.decision


def proposal(action: str = "pytest -q") -> StudentProposal:
    return StudentProposal(reasoning="inspect the failure", action=action)


def test_hard_loop_trigger_rewrites_before_execution() -> None:
    student = proposal()
    replacement = proposal("python -m pytest tests/test_fix.py")
    teacher = StubTeacher(TeacherDecision("rewrite", replacement), [])
    executed: list[StudentProposal] = []

    result = InterventionController(seed=7).intervene(
        history=["user request", "previous observation"],
        latest_observation="test failed",
        proposal=student,
        teacher=teacher,
        executor=lambda selected: executed.append(selected) or "new observation",
        trigger_names=["loop"],
    )

    assert result.training_route == "dpo"
    assert result.trigger == "loop"
    assert executed == [replacement]
    assert teacher.requests[0].proposal == student
    assert result.observation == "new observation"


def test_keep_routes_only_reviewed_turn_to_keep_kl() -> None:
    student = proposal()
    teacher = StubTeacher(TeacherDecision("keep"), [])
    result = InterventionController(seed=7).intervene(
        history=[],
        latest_observation=None,
        proposal=student,
        teacher=teacher,
        executor=lambda _: "observation",
        trigger_names=["malformed_output"],
    )

    record = make_training_record(
        history_id="task-1:turn-4",
        student_proposal=student,
        result=result,
    )
    assert result.training_route == "keep_kl"
    assert record["route"] == "keep_kl"
    assert record["completion"] == student


def test_unreviewed_turn_executes_student_and_is_skipped() -> None:
    student = proposal()
    teacher = StubTeacher(TeacherDecision("keep"), [])
    controller = InterventionController(ReviewConfig(random_review_rate=0.0), seed=7)

    result = controller.intervene(
        history=[],
        latest_observation=None,
        proposal=student,
        teacher=teacher,
        executor=lambda selected: selected.action,
    )

    assert result.reviewed is False
    assert result.training_route == "skip"
    assert result.executed_proposal == student
    assert teacher.requests == []


def test_submission_is_reviewed_even_when_random_review_is_zero() -> None:
    student = StudentProposal("submit now", "submit", is_submission=True)
    teacher = StubTeacher(TeacherDecision("keep"), [])

    result = InterventionController(ReviewConfig(random_review_rate=0.0)).intervene(
        history=[],
        latest_observation="tests pass",
        proposal=student,
        teacher=teacher,
        executor=lambda _: "submitted",
    )

    assert result.reviewed is True
    assert result.trigger == "submission"
    assert len(teacher.requests) == 1


def test_decision_validation() -> None:
    with pytest.raises(ValueError):
        TeacherDecision("rewrite")
    with pytest.raises(ValueError):
        TeacherDecision("keep", proposal())
