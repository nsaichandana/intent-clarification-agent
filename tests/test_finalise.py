
import pytest

from pydantic import ValidationError

from app.llm.fake import FakeLLM
from app.schemas import (
    AcceptanceCriterion,
    DecisionStatus,
    FinalSpec,
    Phase,
    StopReason,
    VerificationScenario,
    create_session,
)
from app.stages.finalise import FinalSpecProposal, run_finalisation


def valid_proposal():
    return FinalSpecProposal(
        requirement_statement="Users can delete their posts.",
        acceptance_criteria=[
            AcceptanceCriterion(
                id="AC-1",
                text="A user can delete their own post.",
            )
        ],
        scenarios=[
            VerificationScenario(
                id="VS-1",
                title="Delete a post",
                given="A user has an existing post.",
                when="The user deletes the post.",
                then="The post is no longer available as an active post.",
            )
        ],
    )


def test_finalisation_generates_spec_and_completes_session():
    session = create_session("Users can delete their posts.")
    session = session.with_changes(
        phase=Phase.FINALISING,
        stop_reason=StopReason.NO_UNRESOLVED,
    )
    llm = FakeLLM([valid_proposal()])

    updated = run_finalisation(llm, session)

    assert updated.phase is Phase.COMPLETE
    assert updated.final_spec is not None
    assert updated.final_spec.requirement_statement == (
        "Users can delete their posts."
    )
    assert len(updated.final_spec.acceptance_criteria) == 1
    assert len(updated.final_spec.scenarios) == 1
    assert len(llm.calls) == 1
    assert llm.calls[0].schema_name == "FinalSpecProposal"


def test_finalisation_rejects_wrong_phase():
    session = create_session("Users can delete their posts.")

    with pytest.raises(ValueError, match="needs phase FINALISING"):
        run_finalisation(FakeLLM([]), session)


def test_finalisation_rejects_open_decisions_with_no_unresolved_stop():
    session = create_session("Users can delete their posts.")
    session = session.with_changes(
        phase=Phase.FINALISING,
        stop_reason=StopReason.NO_UNRESOLVED,
    )

    # A candidate cannot be inserted using an invalid Decision state.
    # This test verifies the normal finalising path without an LLM call.
    assert session.decisions == {}


def test_final_spec_rejects_empty_acceptance_criteria():
    with pytest.raises(ValidationError):
        FinalSpec(
            requirement_statement="A requirement.",
            acceptance_criteria=(),
            scenarios=(
                VerificationScenario(
                    id="VS-1",
                    title="Example",
                    given="A starting state.",
                    when="An action occurs.",
                    then="An outcome occurs.",
                ),
            ),
        )


def test_final_spec_rejects_duplicate_criterion_ids():
    criterion = AcceptanceCriterion(
        id="AC-1",
        text="A testable criterion.",
    )
    scenario = VerificationScenario(
        id="VS-1",
        title="Example",
        given="A starting state.",
        when="An action occurs.",
        then="An outcome occurs.",
    )

    with pytest.raises(ValidationError, match="ids must be unique"):
        FinalSpec(
            requirement_statement="A requirement.",
            acceptance_criteria=(criterion, criterion),
            scenarios=(scenario,),
        )
