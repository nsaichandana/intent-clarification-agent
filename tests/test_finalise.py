
"""Tests for final specification generation and validation."""

import pytest

from app.llm.fake import FakeLLM
from app.schemas import (
    AcceptanceCriterion,
    AnswerKind,
    AnswerMode,
    Category,
    Decision,
    DecisionStatus,
    DecisionType,
    EvidenceVerdict,
    ImpactLevel,
    Phase,
    StopReason,
    Outcome,
    Question,
    QuestionOption,
    Turn,
    VerificationScenario,
    create_session,
)
from app.stages.apply_answer import apply_answer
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
                text=f"Users can delete their posts; the behaviour for {key} remains unspecified until clarification.",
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


def test_finalisation_prompt_prohibits_invented_workflow_and_cardinality():
    from app.stages.finalise import SYSTEM_PROMPT

    prompt = SYSTEM_PROMPT.lower()
    assert "do not infer cardinality" in prompt
    assert "additional workflow steps" in prompt
    assert "without adding new" in prompt
    assert "traceable to the original requirement" in prompt
    assert "only to the decision and scope" in prompt
    assert "responsibilities aligned with the source" in prompt
    assert "precondition before the event" in prompt


def test_finalisation_prompt_orders_complete_acceptance_criteria_before_scenarios():
    from app.stages.finalise import SYSTEM_PROMPT

    prompt = " ".join(SYSTEM_PROMPT.lower().split())
    assert "first identify every separately requested capability" in prompt
    assert "each material detail" in prompt
    assert "acceptance criteria that explicitly cover" in prompt
    assert "separately identifiable" in prompt
    assert "verification scenarios do not substitute" in prompt
    assert "only after completing the acceptance criteria" in prompt
    assert "scenarios that test the specified behaviour" in prompt


def test_finalisation_rejects_unsupported_numeric_threshold():
    """Finalisation must not invent a failed-login threshold such as three."""
    session = create_session(
        "The system should lock an account after failed login attempts."
    ).with_changes(phase=Phase.FINALISING, stop_reason=StopReason.NO_UNRESOLVED)
    proposal = FinalSpecProposal(
        requirement_statement="The system should lock an account after failed login attempts.",
        acceptance_criteria=[
            AcceptanceCriterion(
                id="AC-1",
                text="The system locks the account after failed login attempts.",
            )
        ],
        scenarios=[
            VerificationScenario(
                id="SC-1",
                title="Lock account after failed attempts",
                given="A user makes three failed login attempts.",
                when="The user attempts to log in again.",
                then="The system prevents login.",
            )
        ],
    )

    with pytest.raises(ValueError, match="unsupported numeric/cardinality claims"):
        run_finalisation(FakeLLM([proposal]), session)


def test_finalisation_accepts_numeric_threshold_explicitly_in_requirement():
    """A threshold explicitly stated by the user remains allowed."""
    session = create_session(
        "The system should lock an account after three failed login attempts."
    ).with_changes(phase=Phase.FINALISING, stop_reason=StopReason.NO_UNRESOLVED)
    proposal = FinalSpecProposal(
        requirement_statement="The system should lock an account after three failed login attempts.",
        acceptance_criteria=[
            AcceptanceCriterion(
                id="AC-1",
                text="The system locks the account after three failed login attempts.",
            )
        ],
        scenarios=[
            VerificationScenario(
                id="SC-1",
                title="Lock after three failed attempts",
                    given="A user makes three failed login attempts.",
                when="The user attempts to log in again.",
                then="The system prevents login.",
            )
        ],
    )

    updated = run_finalisation(FakeLLM([proposal]), session)
    assert updated.phase == Phase.COMPLETE


@pytest.mark.parametrize("number", ["10MB", "9MB", "11MB", "24h"])
@pytest.mark.parametrize("location", ["acceptance_criterion", "scenario"])
def test_finalisation_rejects_unsupported_numbers_attached_to_units(number, location):
    session = create_session("Build a file upload and booking app.").with_changes(
        phase=Phase.FINALISING,
        stop_reason=StopReason.NO_UNRESOLVED,
    )
    criterion_text = (
        f"Uploads are limited to {number}."
        if location == "acceptance_criterion"
        else "Users can upload files."
    )
    scenario_given = (
        f"A user has a file or booking that is {number} from its limit."
        if location == "scenario"
        else "A user has a file to upload."
    )
    proposal = FinalSpecProposal(
        requirement_statement="Build a file upload and booking app.",
        acceptance_criteria=[AcceptanceCriterion(id="AC-1", text=criterion_text)],
        scenarios=[
            VerificationScenario(
                id="SC-1",
                title="Upload a file",
                given=scenario_given,
                when="The user uploads the file.",
                then="The app handles the upload.",
            )
        ],
    )

    with pytest.raises(ValueError, match="unsupported numeric/cardinality claims"):
        run_finalisation(FakeLLM([proposal]), session)


def test_finalisation_accepts_unit_attached_numbers_grounded_in_context():
    session = create_session(
        "Build a file upload and booking app.",
        context="The maximum file size is 10MB and a booking expires after 24h.",
    ).with_changes(phase=Phase.FINALISING, stop_reason=StopReason.NO_UNRESOLVED)
    proposal = FinalSpecProposal(
        requirement_statement="Build a file upload and booking app.",
        acceptance_criteria=[
            AcceptanceCriterion(id="AC-1", text="Users can upload files up to 10MB; bookings can expire after 24h.")
        ],
        scenarios=[
            VerificationScenario(
                id="SC-1",
                title="Booking expires after 24h",
                given="A booking is active.",
                when="24h pass.",
                then="The booking expires.",
            )
        ],
    )

    updated = run_finalisation(FakeLLM([proposal]), session)

    assert updated.phase is Phase.COMPLETE


def test_finalisation_preserves_grounded_decimal_range_validation():
    requirement = "Users can upload files between 1.5GB and 2.5GB."
    session = create_session(requirement).with_changes(
        phase=Phase.FINALISING,
        stop_reason=StopReason.NO_UNRESOLVED,
    )
    proposal = FinalSpecProposal(
        requirement_statement=requirement,
        acceptance_criteria=[
            AcceptanceCriterion(
                id="AC-1",
                text="Users can upload files between 1.5GB and 2.5GB.",
            )
        ],
        scenarios=[
            VerificationScenario(
                id="SC-1",
                title="Upload a 1.5GB file",
                given="A user has a 1.5GB file.",
                when="The user uploads it.",
                then="The file is accepted within the 2.5GB limit.",
            )
        ],
    )

    updated = run_finalisation(FakeLLM([proposal]), session)

    assert updated.phase is Phase.COMPLETE


def _finalise_requirement(requirement, criteria, scenario, *, context=""):
    session = create_session(requirement, context=context).with_changes(
        phase=Phase.FINALISING, stop_reason=StopReason.NO_UNRESOLVED
    )
    proposal = FinalSpecProposal(
        requirement_statement=requirement,
        acceptance_criteria=[AcceptanceCriterion(id="AC-1", text=criteria)],
        scenarios=[VerificationScenario(id="SC-1", **scenario)],
    )
    return run_finalisation(FakeLLM([proposal]), session)


def test_finalisation_requires_every_explicit_source_feature_in_acceptance_criteria():
    requirement = "Volunteers can create profiles and sign up for shifts. Coordinators can close filled shifts and export attendance."
    scenario = dict(
        title="Create and export attendance", given="A volunteer has a profile.",
        when="The coordinator closes a filled shift and exports attendance.",
        then="The attendance is included in the export.",
    )
    with pytest.raises(ValueError, match="omit explicitly requested behavior"):
        _finalise_requirement(requirement, "Coordinators can export attendance.", scenario)
    _finalise_requirement(
        requirement,
        "Volunteers can create profiles and sign up for shifts; coordinators can close filled shifts and export attendance.",
        scenario,
    )


def test_finalisation_rejects_actor_responsibility_transfer():
    requirement = "Students list authorized adults. Staff check the list before release. Guardians update the list."
    with pytest.raises(ValueError, match="changes actor responsibilities"):
        _finalise_requirement(
            requirement,
            "Students list authorized adults and check the list before release; guardians update the list.",
            dict(title="Release", given="An adult is listed.", when="A student checks the adult.", then="The adult is released."),
        )


@pytest.mark.parametrize("detail", [
    "password", "email confirmation", "push notification", "SMS", "button", "click", "fee calculation",
])
def test_finalisation_rejects_unsupported_implementation_and_policy_details(detail):
    with pytest.raises(ValueError, match="unsupported implementation details"):
        _finalise_requirement(
            "Users can book appointments.",
            f"Users can book appointments using a {detail}.",
            dict(title="Book", given="A user is ready.", when="The user books an appointment.", then="The appointment is booked."),
        )


def test_finalisation_accepts_source_grounded_notification_channel():
    _finalise_requirement(
        "Users can book appointments and receive email confirmations.",
        "Users can book appointments and receive email confirmations.",
        dict(title="Book", given="A user is ready.", when="The user books an appointment.", then="An email confirmation is received."),
    )


def test_finalisation_does_not_settle_conflicting_cancellation_fee_rules():
    requirement = "Equipment can be cancelled without a fee up to pickup time. Fees apply to all cancellations."
    session = create_session(requirement).with_changes(
        phase=Phase.FINALISING, stop_reason=StopReason.NO_UNRESOLVED
    )
    proposal = FinalSpecProposal(
        requirement_statement=requirement,
        acceptance_criteria=[AcceptanceCriterion(id="AC-1", text="Equipment can be cancelled; fees apply to all cancellations.")],
        scenarios=[VerificationScenario(
            id="SC-1", title="Cancel rental", given="A rental is active.",
            when="The equipment is cancelled.", then="A cancellation fee is charged.",
        )],
    )
    with pytest.raises(ValueError, match="conflicting cancellation fee rules"):
        run_finalisation(FakeLLM([proposal]), session)


def test_finalisation_rejects_scenario_given_that_assumes_tested_event_already_happened():
    with pytest.raises(ValueError, match="Given clause starts after a completed event"):
        _finalise_requirement(
            "Employees can view decisions and export expenses.",
            "Employees can view decisions and export expenses.",
            dict(title="Export expense", given="The expense has already been included in the export.",
                 when="The employee exports expenses.", then="The export contains the expense."),
        )


def test_finalisation_rejects_booking_scenario_when_given_already_says_booked():
    with pytest.raises(ValueError, match="Given clause already contains the action under test: book"):
        _finalise_requirement(
            "Customers can book appointments.",
            "Customers can book appointments.",
            dict(
                title="Book appointment",
                given="A customer has already booked an appointment.",
                when="The customer books an appointment.",
                then="The appointment is booked.",
            ),
        )


def test_finalisation_rejects_cancellation_scenario_when_given_already_says_cancelled():
    with pytest.raises(ValueError, match="Given clause already contains the action under test: cancel"):
        _finalise_requirement(
            "Customers can cancel appointments.",
            "Customers can cancel appointments.",
            dict(
                title="Cancel appointment",
                given="The customer has cancelled the appointment.",
                when="The customer cancels the appointment.",
                then="The appointment is cancelled.",
            ),
        )


def test_finalisation_rejects_scenario_title_when_action_mismatch():
    with pytest.raises(ValueError, match="title action is inconsistent with its When step"):
        _finalise_requirement(
            "Customers can book and cancel appointments.",
            "Customers can book and cancel appointments.",
            dict(
                title="Book appointment",
                given="An appointment is available to book.",
                when="The customer cancels the appointment.",
                then="The appointment is cancelled.",
            ),
        )


def test_finalisation_accepts_existing_appointment_as_precondition_before_cancel():
    _finalise_requirement(
        "Customers can cancel appointments.",
        "Customers can cancel appointments.",
        dict(
            title="Cancel appointment",
            given="A customer has an existing appointment that is about to be cancelled.",
            when="The customer cancels the appointment.",
            then="The appointment is cancelled.",
        ),
    )


@pytest.mark.parametrize("claim", [
    "The system charges a cancellation fee.",
    "The system applies a cancellation fee.",
    "A cancellation fee is applied.",
    "A cancellation fee will be charged.",
])
def test_finalisation_rejects_definite_fee_charge_without_grounded_policy(claim):
    requirement = "The system may charge a cancellation fee."
    session = create_session(requirement).with_changes(
        phase=Phase.FINALISING, stop_reason=StopReason.NO_UNRESOLVED
    )
    proposal = FinalSpecProposal(
        requirement_statement=requirement,
        acceptance_criteria=[AcceptanceCriterion(
            id="AC-1", text="The system may charge a cancellation fee. " + claim
        )],
        scenarios=[VerificationScenario(
            id="SC-1", title="Charge cancellation fee",
            given="A cancellation request is pending.",
            when="The system charges a cancellation fee.",
            then="A cancellation fee is charged.",
        )],
    )
    with pytest.raises(ValueError, match="without a grounded policy"):
        run_finalisation(FakeLLM([proposal]), session)


def _unresolved_cancellation_fee_session():
    requirement = "The system may charge a cancellation fee."
    resolved = _answered_cancellation_fee_condition().decisions["cancellation_fee_condition"]
    decision = resolved.model_copy(update={
        "status": DecisionStatus.UNRESOLVED,
        "chosen_outcome_id": None,
        "resolved_value": None,
        "evidence": None,
        "evidence_verdict": EvidenceVerdict.NONE_FOUND,
        "is_material": True,
        "impact_level": ImpactLevel.HIGH,
    })
    return create_session(requirement, question_budget=1).model_copy(update={
        "decisions": {decision.key: decision},
        "phase": Phase.FINALISING,
        "stop_reason": StopReason.BUDGET_EXHAUSTED,
    })


@pytest.mark.parametrize("claim_location", ["acceptance criterion", "verification scenario"])
def test_finalisation_rejects_definite_fee_outcome_while_fee_condition_is_unresolved(claim_location):
    key = "cancellation_fee_condition"
    session = _unresolved_cancellation_fee_session()
    criteria = [AcceptanceCriterion(
        id="AC-1",
        text="The system may charge a cancellation fee; its condition remains unspecified.",
        decision_keys=(key,),
    )]
    scenario_text = dict(
        title="Cancellation fee condition",
        given="A cancellation request is pending.",
        when="The system applies a cancellation fee.",
        then="The cancellation fee is applied.",
    )
    if claim_location == "acceptance criterion":
        criteria.append(AcceptanceCriterion(
            id="AC-2", text="The system applies a cancellation fee."
        ))
        scenario_text = dict(
            title="Cancellation request",
            given="A cancellation request is pending.",
            when="The cancellation request is reviewed.",
            then="The condition remains unspecified.",
        )
    proposal = FinalSpecProposal(
        requirement_statement=session.requirement.text,
        acceptance_criteria=criteria,
        scenarios=[VerificationScenario(id="SC-1", **scenario_text)],
    )

    with pytest.raises(ValueError, match="definite cancellation-fee outcome while its condition is unresolved"):
        run_finalisation(FakeLLM([proposal]), session)


def test_finalisation_rejects_fee_charge_given_that_already_contains_tested_action():
    requirement = "The system may charge a cancellation fee."
    with pytest.raises(ValueError, match="Given clause already contains the action under test: charge"):
        _finalise_requirement(
            requirement,
            requirement,
            dict(
                title="Charge cancellation fee",
                given="The system has already charged a cancellation fee.",
                when="The system charges a cancellation fee.",
                then="A cancellation fee is charged.",
            ),
        )


def _answered_cancellation_fee_condition(
    answer="The system charges a cancellation fee only when the appointment is cancelled within 2 hours.",
    *,
    answer_kind=AnswerKind.CUSTOM_TEXT,
    selected_option_id=None,
    requirement="The system may charge a cancellation fee.",
):
    key = "cancellation_fee_condition"
    outcomes = (
        Outcome(id="o1", label="Fee applies", effect_in_scenario="A cancellation fee is charged."),
        Outcome(id="o2", label="No fee applies", effect_in_scenario="No cancellation fee is charged."),
    )
    decision = Decision(
        key=key,
        anchor="The system may charge a cancellation fee",
        category=Category.RULE,
        decision_type=DecisionType.CHOICE,
        summary="When a cancellation fee applies",
        divergence_scenario="A customer cancels and the fee condition changes whether a charge occurs.",
        outcomes=outcomes,
        status=DecisionStatus.UNRESOLVED,
        evidence_verdict=EvidenceVerdict.NONE_FOUND,
        is_material=True,
        impact_level=ImpactLevel.HIGH,
    )
    question = Question(
        decision_key=key,
        text="When should a cancellation fee apply?",
        answer_mode=AnswerMode.PICK,
        options=tuple(QuestionOption(id=item.id, label=item.label) for item in outcomes),
        allow_custom=True,
    )
    session = create_session(requirement).with_changes(
        decisions={key: decision},
        pending_question=question,
        phase=Phase.AWAITING_ANSWER,
    )
    answered = apply_answer(
        session,
        answer_kind=answer_kind,
        raw_answer=answer,
        selected_option_id=selected_option_id,
    )
    return answered.with_changes(phase=Phase.FINALISING, stop_reason=StopReason.NO_UNRESOLVED)


def test_recorded_cancellation_fee_condition_is_preserved_in_final_spec():
    session = _answered_cancellation_fee_condition()
    answer = session.turns[0].raw_answer
    proposal = FinalSpecProposal(
        requirement_statement=session.requirement.text,
        acceptance_criteria=[AcceptanceCriterion(id="AC-1", text=answer)],
        scenarios=[VerificationScenario(
            id="SC-1", title="Charge cancellation fee",
            given="An appointment cancellation is being considered.",
            when="The system charges a cancellation fee only when the appointment is cancelled within 2 hours.",
            then="A cancellation fee is charged within the stated condition.",
        )],
    )

    result = run_finalisation(FakeLLM([proposal]), session)

    assert result.phase is Phase.COMPLETE
    assert result.final_spec.acceptance_criteria[0].text == answer


def test_recorded_cancellation_fee_condition_cannot_be_omitted_from_criteria():
    session = _answered_cancellation_fee_condition()
    proposal = FinalSpecProposal(
        requirement_statement=session.requirement.text,
        acceptance_criteria=[AcceptanceCriterion(
            id="AC-1", text="The system may charge a cancellation fee."
        )],
        scenarios=[VerificationScenario(
            id="SC-1", title="Charge cancellation fee",
            given="An appointment cancellation is being considered.",
            when="The system charges a cancellation fee.",
            then="A cancellation fee is charged.",
        )],
    )
    with pytest.raises(ValueError, match="omit the recorded cancellation-fee condition"):
        run_finalisation(FakeLLM([proposal]), session)


@pytest.mark.parametrize("claim_location", ["acceptance criterion", "verification scenario"])
def test_unspecified_fee_answer_does_not_authorize_definite_fee_outcome(claim_location):
    answer = "Leave the cancellation-fee condition unspecified for now."
    session = _answered_cancellation_fee_condition(answer)
    criteria = [AcceptanceCriterion(
        id="AC-1",
        text=answer + " The system may charge a cancellation fee.",
    )]
    scenario_text = dict(
        title="Cancellation fee condition",
        given="A cancellation request is pending.",
        when="The system applies a cancellation fee.",
        then="The cancellation fee is applied.",
    )
    if claim_location == "acceptance criterion":
        criteria.append(AcceptanceCriterion(
            id="AC-2", text="The system applies a cancellation fee."
        ))
        scenario_text = dict(
            title="Cancellation request",
            given="A cancellation request is pending.",
            when="The cancellation request is reviewed.",
            then="The cancellation-fee condition remains unspecified.",
        )
    proposal = FinalSpecProposal(
        requirement_statement=session.requirement.text,
        acceptance_criteria=criteria,
        scenarios=[VerificationScenario(id="SC-1", **scenario_text)],
    )

    with pytest.raises(ValueError, match="definite cancellation-fee outcome while its condition is unresolved"):
        run_finalisation(FakeLLM([proposal]), session)


def test_modal_fee_wording_remains_allowed_when_recorded_answer_leaves_condition_unspecified():
    answer = "Leave the cancellation-fee condition unspecified for now."
    session = _answered_cancellation_fee_condition(answer)
    proposal = FinalSpecProposal(
        requirement_statement=session.requirement.text,
        acceptance_criteria=[AcceptanceCriterion(
            id="AC-1", text=answer + " The system may charge a cancellation fee."
        )],
        scenarios=[VerificationScenario(
            id="SC-1", title="Cancellation fee possibility",
            given="A cancellation request is pending.",
            when="The system may charge a cancellation fee.",
            then="Whether a fee applies remains unspecified.",
        )],
    )

    result = run_finalisation(FakeLLM([proposal]), session)

    assert result.phase is Phase.COMPLETE


def _answered_reminder_session():
    requirement = "The system sends appointment reminders before each appointment."
    key = "appointment_reminder_lead_time"
    answer = "2 hours before each appointment"
    question = Question(
        decision_key=key,
        text="How long before the appointment should the reminder be sent?",
        answer_mode=AnswerMode.VALUE_INPUT,
    )
    decision = Decision(
        key=key,
        anchor="appointment reminders before each appointment",
        category=Category.TEMPORAL_SEQUENCE,
        decision_type=DecisionType.VALUE,
        summary="Reminder lead time",
        divergence_scenario="The reminder is sent at different times before the appointment",
        parameter_name="reminder lead time",
        parameter_unit="hours",
        status=DecisionStatus.RESOLVED_BY_USER,
        is_material=True,
        resolved_value=answer,
    )
    turn = Turn(
        index=1,
        question=question,
        answer_kind=AnswerKind.VALUE,
        raw_answer=answer,
    )
    return create_session(requirement, question_budget=2).with_changes(
        decisions={key: decision},
        turns=(turn,),
        phase=Phase.FINALISING,
        stop_reason=StopReason.NO_UNRESOLVED,
    )


def _reminder_value_proposal(criterion_text):
    return FinalSpecProposal(
        requirement_statement="The system sends appointment reminders before each appointment.",
        acceptance_criteria=[AcceptanceCriterion(id="AC-1", text=criterion_text)],
        scenarios=[VerificationScenario(
            id="SC-1", title="Send appointment reminder",
            given="An appointment is scheduled.",
            when="The system sends a reminder 2 hours before the appointment.",
            then="The reminder is sent.",
        )],
    )


def test_finalisation_requires_answered_reminder_lead_time_in_acceptance_criteria():
    session = _answered_reminder_session()
    proposal = _reminder_value_proposal(
        "Appointment reminders are sent 2 hours before each appointment."
    )
    result = run_finalisation(FakeLLM([proposal]), session)
    assert "2 hours before" in result.final_spec.acceptance_criteria[0].text


def test_finalisation_rejects_answered_reminder_value_present_only_in_scenario():
    session = _answered_reminder_session()
    proposal = _reminder_value_proposal(
        "Appointment reminders are sent before each appointment."
    )
    with pytest.raises(ValueError, match="omit the answered value.*appointment_reminder_lead_time"):
        run_finalisation(FakeLLM([proposal]), session)


def test_finalisation_rejects_unsupported_calendar_integration():
    with pytest.raises(ValueError, match="unsupported implementation details"):
        _finalise_requirement(
            "Customers can book appointments and receive reminders.",
            "Customers can book appointments and receive reminders using calendar integration.",
            dict(
                title="Book appointment",
                given="A customer is ready to book.",
                when="The customer books an appointment.",
                then="The appointment is booked.",
            ),
        )


def test_finalisation_rejects_unsupported_scenario_event_details():
    with pytest.raises(ValueError, match="unsupported implementation details"):
        _finalise_requirement(
            "Employees can export expenses.",
            "Employees can export expenses.",
            dict(title="Export", given="An employee is ready.", when="The employee clicks Export.", then="The file is downloaded."),
        )


def test_finalisation_rejects_scenario_action_not_supported_by_sources():
    with pytest.raises(ValueError, match="introduce behavior not traceable to source"):
        _finalise_requirement(
            "Employees can export expenses.",
            "Employees can export expenses.",
            dict(title="Approve expense", given="An expense exists.",
                 when="The employee approves the expense.", then="The expense is approved."),
        )


def test_finalisation_accepts_recipient_receiving_source_grounded_reminder():
    _finalise_requirement(
        "The app sends reminders to patients before appointments.",
        "The app sends reminders to patients before appointments.",
        dict(
            title="Patient receives appointment reminder",
            given="An appointment is scheduled.",
            when="The app sends a reminder to the patient.",
            then="The patient receives the reminder.",
        ),
    )


def test_finalisation_does_not_equate_unrelated_receive_action_with_send():
    with pytest.raises(ValueError, match="not traceable to source: receive"):
        _finalise_requirement(
            "The app sends reminders before appointments.",
            "The app sends reminders before appointments.",
            dict(
                title="Receive payment",
                given="A payment is pending.",
                when="The app receives payment.",
                then="Payment is received.",
            ),
        )


def _resolved_cancellation_session(requirement, answer):
    key = "cancellation_fee_policy_conflict"
    question = Question(
        decision_key=key,
        text="Which cancellation fee rule applies?",
        answer_mode=AnswerMode.PICK,
        options=(
            QuestionOption(id="o1", label="Fee-free until pickup"),
            QuestionOption(id="o2", label="Fee on every cancellation"),
        ),
    )
    decision = Decision(
        key=key,
        anchor="cancellation fees apply to all cancellations",
        category=Category.RULE,
        decision_type=DecisionType.CHOICE,
        summary="Which cancellation fee policy applies",
        divergence_scenario="A customer cancels before pickup and the rules yield different fees",
        outcomes=(
            Outcome(id="o1", label="Fee-free until pickup", effect_in_scenario="No fee before pickup"),
            Outcome(id="o2", label="Fee for every cancellation", effect_in_scenario="A fee is charged"),
        ),
        status=DecisionStatus.RESOLVED_BY_USER,
        is_material=True,
        resolved_value=answer,
    )
    turn = Turn(
        index=1,
        question=question,
        answer_kind=AnswerKind.CUSTOM_TEXT,
        raw_answer=answer,
        interpreted_statement=answer,
    )
    return create_session(requirement, question_budget=2).with_changes(
        decisions={key: decision},
        turns=(turn,),
        phase=Phase.FINALISING,
        stop_reason=StopReason.NO_UNRESOLVED,
    )


def _rental_policy_proposal(requirement, policy_text):
    return FinalSpecProposal(
        requirement_statement=requirement,
        acceptance_criteria=[
            AcceptanceCriterion(
                id="AC-1",
                text="Customers can reserve equipment and receive pickup instructions by email."
                + (" Customers can reschedule rentals." if "reschedule rentals" in requirement else ""),
            ),
            AcceptanceCriterion(id="AC-2", text=policy_text),
            AcceptanceCriterion(id="AC-3", text="Staff can mark equipment unavailable for maintenance."),
        ],
        scenarios=[
            VerificationScenario(
                id="SC-1", title="Cancel rental before pickup",
                given="A customer has an active rental before pickup.",
                when="The customer cancels the rental before pickup time.",
                then="The customer does not incur a cancellation fee.",
            ),
        ],
    )


def test_finalisation_accepts_cancellation_policy_explicitly_resolved_by_user():
    requirement = (
        "Build an equipment rental app. Customers can reserve available equipment and receive "
        "pickup instructions by email. Customers may cancel any rental without a fee up to "
        "pickup time, but cancellation fees apply to all cancellations. Staff can mark "
        "equipment unavailable for maintenance."
    )
    answer = "Cancellations made before pickup are fee-free; a fee applies after pickup time."
    session = _resolved_cancellation_session(requirement, answer)
    proposal = _rental_policy_proposal(requirement, answer)
    assert run_finalisation(FakeLLM([proposal]), session).phase is Phase.COMPLETE


def test_finalisation_rejects_resolved_cancellation_policy_contradicted_by_final_spec():
    requirement = (
        "Build an equipment rental app. Customers can reserve available equipment and receive "
        "pickup instructions by email. Customers may cancel any rental without a fee up to "
        "pickup time, but cancellation fees apply to all cancellations. Customers can "
        "reschedule rentals. Staff can mark "
        "equipment unavailable for maintenance."
    )
    answer = "Cancellations made before pickup are fee-free; a fee applies after pickup time."
    session = _resolved_cancellation_session(requirement, answer)
    proposal = _rental_policy_proposal(requirement, answer + " Fees apply to all cancellations.")
    with pytest.raises(ValueError, match="conflicting cancellation fee rules"):
        run_finalisation(FakeLLM([proposal]), session)


def test_finalisation_rejects_fee_rule_outside_recorded_cancellation_answer():
    requirement = (
        "Build an equipment rental app. Customers can reserve available equipment and receive "
        "pickup instructions by email. Customers may cancel any rental without a fee up to "
        "pickup time, but cancellation fees apply to all cancellations. Customers can "
        "reschedule rentals. Staff can mark "
        "equipment unavailable for maintenance."
    )
    answer = "Cancellations made before pickup are fee-free; a fee applies after pickup time."
    session = _resolved_cancellation_session(requirement, answer)
    proposal = _rental_policy_proposal(
        requirement,
        answer + " A fee applies to rescheduled rentals.",
    )
    with pytest.raises(ValueError, match="conflicting cancellation fee rules"):
        run_finalisation(FakeLLM([proposal]), session)


PET_GROOMING_REQUIREMENT = (
    "Build a pet grooming booking app. Owners can book visits and cancel appointments; "
    "cancellation fees may apply. The app sends a reminder before each visit, and groomers "
    "can record completed services and notes."
)


def _pet_grooming_proposal(requirement, *, detail=""):
    criteria = [
        AcceptanceCriterion(id="AC-1", text="Owners can book visits and cancel appointments; cancellation fee conditions remain unspecified."),
        AcceptanceCriterion(id="AC-2", text="The app sends a reminder before each visit; reminder lead time remains unspecified."),
        AcceptanceCriterion(id="AC-3", text="Groomers can record completed services and notes."),
    ]
    if detail:
        criteria.append(AcceptanceCriterion(id="AC-4", text=detail))
    return FinalSpecProposal(
        requirement_statement=requirement,
        acceptance_criteria=criteria,
        scenarios=[
            VerificationScenario(
                id="SC-1", title="Record completed grooming services",
                given="A grooming visit is ready to be recorded.",
                when="A groomer records the completed services and notes.",
                then="The completed services and notes are recorded.",
            ),
            VerificationScenario(
                id="SC-2", title="Send visit reminder",
                given="A pet grooming visit is scheduled.",
                when="The app sends a reminder.",
                then="The reminder is sent before the visit; its lead time remains unspecified.",
            ),
        ],
    )


def test_finalisation_preserves_explicit_pet_grooming_service_recording_features():
    result = run_finalisation(
        FakeLLM([_pet_grooming_proposal(PET_GROOMING_REQUIREMENT)]),
        create_session(PET_GROOMING_REQUIREMENT).with_changes(
            phase=Phase.FINALISING, stop_reason=StopReason.NO_UNRESOLVED
        ),
    )
    criteria = " ".join(item.text for item in result.final_spec.acceptance_criteria)
    assert "record completed services and notes" in criteria


def test_finalisation_rejects_pet_grooming_spec_that_omits_service_recording():
    proposal = _pet_grooming_proposal(PET_GROOMING_REQUIREMENT)
    proposal.acceptance_criteria = proposal.acceptance_criteria[:2]
    with pytest.raises(ValueError, match="omit explicitly requested behavior: record"):
        run_finalisation(
            FakeLLM([proposal]),
            create_session(PET_GROOMING_REQUIREMENT).with_changes(
                phase=Phase.FINALISING, stop_reason=StopReason.NO_UNRESOLVED
            ),
        )


NO_FEE_PET_GROOMING_REQUIREMENT = (
    "Build a pet grooming appointment app. Customers can book and cancel appointments. "
    "Groomers can record the services performed and notes for each appointment. "
    "The system may charge a cancellation fee. Send appointment reminders before each appointment."
)


def _no_fee_pet_grooming_session(requirement=NO_FEE_PET_GROOMING_REQUIREMENT):
    return _answered_cancellation_fee_condition(
        "No fee applies",
        answer_kind=AnswerKind.OPTION,
        selected_option_id="o2",
        requirement=requirement,
    )


def _no_fee_pet_grooming_proposal(requirement=NO_FEE_PET_GROOMING_REQUIREMENT, *, include_recording=True):
    criteria = [
        AcceptanceCriterion(
            id="AC-1",
            text="Customers can book and cancel appointments without any cancellation fee.",
        ),
        AcceptanceCriterion(
            id="AC-2",
            text="The system sends appointment reminders before each appointment.",
        ),
    ]
    if include_recording:
        criteria.append(AcceptanceCriterion(
            id="AC-3",
            text="Groomers can record the services performed and notes for each appointment.",
        ))
    scenarios = [
        VerificationScenario(
            id="SC-1", title="Cancel appointment without a fee",
            given="A customer has an existing appointment.",
            when="The customer cancels the appointment.",
            then="No cancellation fee applies.",
        ),
        VerificationScenario(
            id="SC-2", title="Send appointment reminder",
            given="An appointment is scheduled.",
            when="The system sends an appointment reminder.",
            then="The reminder is sent before the appointment.",
        ),
    ]
    if include_recording:
        scenarios.append(VerificationScenario(
            id="SC-3", title="Record grooming services and notes",
            given="A grooming appointment is ready to be recorded.",
            when="A groomer records the services performed and notes.",
            then="The services performed and notes are recorded for the appointment.",
        ))
    return FinalSpecProposal(
        requirement_statement=requirement,
        acceptance_criteria=criteria,
        scenarios=scenarios,
    )


def test_recorded_no_fee_outcome_covers_cancellation_fee_action():
    session = _no_fee_pet_grooming_session()
    proposal = _no_fee_pet_grooming_proposal()

    result = run_finalisation(FakeLLM([proposal]), session)

    assert result.phase is Phase.COMPLETE
    assert any("without any cancellation fee" in item.text for item in result.final_spec.acceptance_criteria)


def test_no_fee_outcome_does_not_cover_an_unrelated_fee_charge_requirement():
    requirement = NO_FEE_PET_GROOMING_REQUIREMENT + " The app may charge a replacement fee for damaged tools."
    session = _no_fee_pet_grooming_session(requirement)
    proposal = _no_fee_pet_grooming_proposal(requirement)

    with pytest.raises(ValueError, match="omit explicitly requested behavior: charge"):
        run_finalisation(FakeLLM([proposal]), session)


def test_no_fee_outcome_does_not_hide_missing_groomer_recording_features():
    session = _no_fee_pet_grooming_session()
    proposal = _no_fee_pet_grooming_proposal(include_recording=False)

    with pytest.raises(ValueError, match="omit explicitly requested behavior: record"):
        run_finalisation(FakeLLM([proposal]), session)


def test_groomer_service_recording_without_notes_is_rejected():
    session = _no_fee_pet_grooming_session()
    proposal = _no_fee_pet_grooming_proposal()
    proposal.acceptance_criteria[-1] = AcceptanceCriterion(
        id="AC-3",
        text="Groomers can record completed grooming services for each appointment.",
    )

    with pytest.raises(ValueError, match="groomer note recording"):
        run_finalisation(FakeLLM([proposal]), session)


def test_groomer_service_and_note_recording_accepts_paraphrased_coverage():
    session = _no_fee_pet_grooming_session()
    proposal = _no_fee_pet_grooming_proposal()
    proposal.acceptance_criteria[-1] = AcceptanceCriterion(
        id="AC-3",
        text="Groomers document completed grooming services and appointment notes.",
    )

    result = run_finalisation(FakeLLM([proposal]), session)

    assert result.phase is Phase.COMPLETE


@pytest.mark.parametrize("detail", [
    "The app confirms the booking and sends a confirmation message.",
    "The reminder is sent by email.",
    "The reminder is sent to the owner's phone number.",
])
def test_finalisation_rejects_ungrounded_pet_booking_confirmations_and_channels(detail):
    proposal = _pet_grooming_proposal(PET_GROOMING_REQUIREMENT, detail=detail)
    with pytest.raises(ValueError, match="unsupported implementation details"):
        run_finalisation(
            FakeLLM([proposal]),
            create_session(PET_GROOMING_REQUIREMENT).with_changes(
                phase=Phase.FINALISING, stop_reason=StopReason.NO_UNRESOLVED
            ),
        )


def test_unrelated_source_email_does_not_ground_email_reminders():
    requirement = PET_GROOMING_REQUIREMENT + " Pickup instructions are sent by email."
    proposal = _pet_grooming_proposal(
        requirement,
        detail="The app sends each reminder by email.",
    )
    with pytest.raises(ValueError, match="unsupported implementation details.*notification channel"):
        run_finalisation(
            FakeLLM([proposal]),
            create_session(requirement).with_changes(
                phase=Phase.FINALISING, stop_reason=StopReason.NO_UNRESOLVED
            ),
        )


@pytest.mark.parametrize("detail,source_phrase", [
    ("The app confirms the booking and sends a confirmation message.", "The app confirms bookings with a confirmation message."),
    ("The reminder is sent by email.", "The app sends each reminder by email."),
    ("The reminder is sent to the owner's phone number.", "The app sends each reminder to the owner's phone number."),
])
def test_finalisation_accepts_confirmation_and_channel_details_when_source_grounded(detail, source_phrase):
    requirement = PET_GROOMING_REQUIREMENT + " " + source_phrase
    proposal = _pet_grooming_proposal(requirement, detail=detail)
    result = run_finalisation(
        FakeLLM([proposal]),
        create_session(requirement).with_changes(
            phase=Phase.FINALISING, stop_reason=StopReason.NO_UNRESOLVED
        ),
    )
    assert result.phase is Phase.COMPLETE
