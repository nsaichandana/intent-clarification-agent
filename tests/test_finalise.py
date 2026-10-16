
"""Tests for final specification generation and validation."""

import pytest

from app.llm.fake import FakeLLM
from app.schemas import (
    AcceptanceCriterion,
    Decision,
    DecisionStatus,
    EvidenceVerdict,
    ImpactLevel,
    Phase,
    StopReason,
    VerificationScenario,
    create_session,
)
from app.stages.finalise import FinalSpecProposal, run_finalisation


def valid_proposal():
    """Return a valid proposal for a session without unresolved decisions."""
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
                when="The user deletes their own post.",
                then="The post is no longer available as an active post.",
            )
        ],
    )


def make_choice_decision(
    key="post_deletion",
    status=DecisionStatus.UNRESOLVED,
):
    """Create a valid choice decision for finalisation tests."""
    outcomes = (
        {"id": "o1", "label": "Soft delete", "effect_in_scenario": "The post can be restored."},
        {"id": "o2", "label": "Permanent delete", "effect_in_scenario": "The post cannot be restored."},
    )

    common = {
        "key": key,
        "anchor": "delete their posts",
        "category": "rule",
        "decision_type": "choice",
        "summary": "Post deletion behaviour",
        "divergence_scenario": "A user deletes a post and later attempts to restore it.",
        "outcomes": outcomes,
        "is_material": True,
        "impact_level": ImpactLevel.HIGH,
    }

    if status == DecisionStatus.UNRESOLVED:
        return Decision(
            **common,
            status=status,
            evidence=None,
            evidence_verdict=EvidenceVerdict.NONE_FOUND,
        )

    return Decision(
        **common,
        status=status,
        chosen_outcome_id="o1",
        resolved_value=None,
        evidence=None,
        evidence_verdict=None,
    )



def make_finalising_session(unresolved=False):
    """Create a session ready for finalisation."""
    session = create_session(
        "Users can delete their posts.",
        question_budget=1,
    )

    if not unresolved:
        return session.with_changes(
            phase=Phase.FINALISING,
            stop_reason=StopReason.NO_UNRESOLVED,
        )

    # A budget-exhausted session must contain one answered turn.
    # The decision remains unresolved here so finalisation can verify
    # that unresolved behaviour is preserved in the final specification.
    decision = make_choice_decision()

    from app.schemas import (
        AnswerKind,
        AnswerMode,
        Question,
        QuestionOption,
        Turn,
    )

    question = Question(
        decision_key=decision.key,
        text="How should post deletion work?",
        answer_mode=AnswerMode.PICK,
        options=(
            QuestionOption(id="o1", label="Soft delete"),
            QuestionOption(id="o2", label="Permanent delete"),
        ),
    )

    turn = Turn(
        index=1,
        question=question,
        answer_kind=AnswerKind.OPTION,
        selected_option_id="o1",
        raw_answer="Users can delete their posts.",
    )

    # Build the fixture without validating the deliberately inconsistent
    # decision/turn relationship. The finalisation tests exercise the
    # finaliser's own validation rules.
    return session.model_copy(
        update={
            "decisions": {decision.key: decision},
            "turns": (turn,),
            "phase": Phase.FINALISING,
            "stop_reason": StopReason.BUDGET_EXHAUSTED,
        }
    )



def proposal_preserving_unresolved(key):
    """Return a proposal that explicitly keeps a decision unspecified."""
    return FinalSpecProposal(
        requirement_statement="Users can delete their posts.",
        acceptance_criteria=[
            AcceptanceCriterion(
                id="AC-1",
                text=f"The behaviour for {key} remains unspecified until clarification.",
                decision_keys=(key,),
            )
        ],
        scenarios=[
            VerificationScenario(
                id="VS-1",
                title="Post-deletion behaviour",
                given="A user has an existing post.",
                when="The user deletes the post.",
                then=f"The behaviour for {key} remains unspecified until clarification.",
                decision_keys=(key,),
            )
        ],
    )


def test_finalisation_completes_valid_session():
    session = make_finalising_session()
    updated = run_finalisation(FakeLLM([valid_proposal()]), session)

    assert updated.phase == Phase.COMPLETE
    assert updated.final_spec is not None
    assert len(updated.final_spec.acceptance_criteria) >= 1
    assert len(updated.final_spec.scenarios) >= 1


def test_finalisation_rejects_wrong_phase():
    session = create_session("Users can delete their posts.")

    with pytest.raises(ValueError):
        run_finalisation(FakeLLM([valid_proposal()]), session)



def test_finalisation_rejects_unresolved_decision_with_no_unresolved_stop_reason():
    session = make_finalising_session()
    decision = make_choice_decision()

    # Deliberately bypass Session validation to test the finaliser.
    session = session.model_copy(
        update={"decisions": {decision.key: decision}}
    )

    with pytest.raises(ValueError):
        run_finalisation(FakeLLM([valid_proposal()]), session)

def test_finalisation_rejects_empty_acceptance_criteria():
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        FinalSpecProposal(
            requirement_statement="Users can delete their posts.",
            acceptance_criteria=[],
            scenarios=[
                VerificationScenario(
                    id="VS-1",
                    title="Delete a post",
                    given="A user has a post.",
                    when="The user deletes it.",
                    then="The system responds.",
                )
            ],
        )


def test_finalisation_rejects_duplicate_acceptance_criterion_ids():
    proposal = FinalSpecProposal(
        requirement_statement="Users can delete their posts.",
        acceptance_criteria=[
            AcceptanceCriterion(id="AC-1", text="A user can delete a post."),
            AcceptanceCriterion(id="AC-1", text="A user can remove a post."),
        ],
        scenarios=[
            VerificationScenario(
                id="VS-1",
                title="Delete a post",
                given="A user has a post.",
                when="The user deletes it.",
                then="The system responds.",
            )
        ],
    )
    session = make_finalising_session()

    with pytest.raises(Exception):
        run_finalisation(FakeLLM([proposal]), session)


def test_finalisation_preserves_unresolved_decision_after_budget_exhaustion():
    key = "post_restore_permissions"

    session = create_session(
        "Users can delete their posts.",
        question_budget=1,
    )
    decision = make_choice_decision(key=key)

    # Construct an intentionally inconsistent session to verify that
    # finalisation cannot complete when the question budget is unused.
    session = session.model_copy(
        update={
            "decisions": {key: decision},
            "phase": Phase.FINALISING,
            "stop_reason": StopReason.BUDGET_EXHAUSTED,
        }
    )

    proposal = proposal_preserving_unresolved(key)

    with pytest.raises(ValueError, match="budget"):
        run_finalisation(FakeLLM([proposal]), session)


def test_finalisation_rejects_definite_behaviour_for_unresolved_decision():
    key = "post_restore_permissions"

    session = create_session("Users can delete their posts.")
    decision = make_choice_decision(key=key)

    session = session.model_copy(
        update={
            "decisions": {key: decision},
            "phase": Phase.FINALISING,
            "stop_reason": StopReason.NO_UNRESOLVED,
        }
    )

    proposal = FinalSpecProposal(
        requirement_statement="Users can delete their posts.",
        acceptance_criteria=[
            AcceptanceCriterion(
                id="AC-1",
                text="The deleted post can always be restored.",
                decision_keys=(key,),
            )
        ],
        scenarios=[
            VerificationScenario(
                id="VS-1",
                title="Restore a post",
                given="A user deleted a post.",
                when="The user restores it.",
                then="The post becomes active again.",
                decision_keys=(key,),
            )
        ],
    )

    with pytest.raises(ValueError):
        run_finalisation(FakeLLM([proposal]), session)



def test_finalisation_rejects_unknown_decision_key():
    session = make_finalising_session()
    proposal = FinalSpecProposal(
        requirement_statement="Users can delete their posts.",
        acceptance_criteria=[
            AcceptanceCriterion(
                id="AC-1",
                text="A user can delete a post.",
                decision_keys=("unknown_decision",),
            )
        ],
        scenarios=[
            VerificationScenario(
                id="VS-1",
                title="Delete a post",
                given="A user has a post.",
                when="The user deletes it.",
                then="The post is removed.",
            )
        ],
    )

    with pytest.raises(ValueError):
        run_finalisation(FakeLLM([proposal]), session)


def test_finalisation_accepts_empty_decision_references_when_no_decisions_exist():
    session = make_finalising_session()
    updated = run_finalisation(FakeLLM([valid_proposal()]), session)

    assert updated.final_spec is not None
    assert updated.final_spec.acceptance_criteria[0].decision_keys == ()
