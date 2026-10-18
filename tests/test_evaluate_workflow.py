"""Tests for failure-safe held-out workflow evaluation records."""

from app.llm.fake import FakeLLM
from app.schemas import (
    AcceptanceCriterion,
    Phase,
    StopReason,
    VerificationScenario,
    create_session,
)
from app.stages.finalise import FinalSpecProposal
from scripts.evaluate_workflow import (
    _completed_run_ids,
    _finalise_safely,
    _record,
)


def test_numeric_finalisation_failure_is_recorded_without_losing_session_or_output():
    session = create_session(
        "Build a pet grooming booking app. Owners can book visits and cancel appointments."
    ).with_changes(phase=Phase.FINALISING, stop_reason=StopReason.NO_UNRESOLVED)
    proposal = FinalSpecProposal(
        requirement_statement=session.requirement.text,
        acceptance_criteria=[
            AcceptanceCriterion(id="AC-1", text="Owners can book grooming visits.")
        ],
        scenarios=[
            VerificationScenario(
                id="SC-1",
                title="Book a grooming visit",
                given="The owner has a dog.",
                when="The owner books a visit 24 hours in advance.",
                then="The visit is booked.",
            )
        ],
    )

    retained_session, error = _finalise_safely(FakeLLM([proposal]), session)

    assert retained_session is session
    assert retained_session.phase is Phase.FINALISING
    assert retained_session.final_spec is None
    assert error["type"] == "ValueError"
    assert "unsupported numeric/cardinality" in error["message"]
    assert "24" in error["message"]
    assert "24" in error["raw_model_output"]

    case = {
        "id": "pet-grooming-answer-partial-resolution",
        "expected_behavior": {"clarification_expected": True},
        "prompt": session.requirement.text,
        "question_budget": 4,
    }
    record = _record(case, retained_session, error)
    assert record["status"] == "failed"
    assert record["phase"] == "finalising"
    assert record["session"]["final_spec"] is None
    assert record["error"]["raw_model_output"]


def test_resume_recognizes_completed_legacy_runs_but_not_failed_cases():
    runs = [
        {"case_id": "old-complete", "phase": "complete", "error": None},
        {"case_id": "new-complete", "status": "completed"},
        {"case_id": "failed", "status": "failed", "phase": "finalising"},
        {"case_id": "incomplete", "status": "incomplete", "phase": "awaiting_answer"},
    ]

    assert _completed_run_ids(runs) == {"old-complete", "new-complete"}
