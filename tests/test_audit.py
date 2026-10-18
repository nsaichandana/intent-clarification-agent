
from app.llm.fake import FakeLLM
from app.schemas import (
    AnalysisProposal,
    CandidateProposal,
    Category,
    DecisionStatus,
    DecisionType,
    EvidenceClaim,
    EvidenceVerdict,
    ImpactClaim,
    ImpactLevel,
    Layer,
    OutcomeProposal,
    create_session,
)
from app.stages.analyse import analyse
from app.stages.audit import run_audit


def _audit_claims_as_not_material(session, *, resolving_key=None, quote=None):
    responses = []
    for key, decision in session.decisions.items():
        responses.append(
            EvidenceClaim(
                decision_key=key,
                supported_outcome_id=(decision.outcomes[-1].id if key == resolving_key else None),
                quote=quote if key == resolving_key else None,
                excludes_others=key == resolving_key,
                exclusion_reason="The quoted policy settles the choice." if key == resolving_key else "",
            )
        )
        responses.append(
            ImpactClaim(
                decision_key=key,
                material=False,
                level=ImpactLevel.LOW,
                reason="The model judged the decision not material.",
            )
        )
    return FakeLLM(responses)


def test_material_candidate_without_resolving_evidence_becomes_unresolved():
    requirement = "Users can delete their posts."

    candidate = CandidateProposal(
        anchor="delete their posts",
        key="post_deletion_semantics",
        category=Category.STATE,
        decision_type=DecisionType.CHOICE,
        layer=Layer.BEHAVIOUR,
        summary="Whether deletion can be undone",
        divergence_scenario="A user deletes a post and later wants it back",
        outcomes=[
            OutcomeProposal(
                label="Reversible",
                effect_in_scenario="The user can restore the post",
            ),
            OutcomeProposal(
                label="Permanent",
                effect_in_scenario="The post cannot be restored",
            ),
        ],
    )

    session = analyse(
        FakeLLM([AnalysisProposal.from_candidates([candidate])]),
        create_session(requirement),
    )

    llm = FakeLLM([
        EvidenceClaim(
            decision_key="post_deletion_semantics",
            quote=None,
            excludes_others=False,
        ),
        ImpactClaim(
            decision_key="post_deletion_semantics",
            material=True,
            level=ImpactLevel.HIGH,
            reason="Reversible and permanent deletion have different user-visible effects.",
        ),
    ])

    updated, report = run_audit(llm, session)

    decision = updated.decisions["post_deletion_semantics"]
    assert decision.status is DecisionStatus.UNRESOLVED
    assert decision.is_material is True
    assert decision.impact_level is ImpactLevel.HIGH
    assert report.unresolved == ("post_deletion_semantics",)
    assert session.decisions["post_deletion_semantics"].status is DecisionStatus.CANDIDATE

def test_immaterial_candidate_becomes_not_material():
    requirement = "Users can delete their posts."

    candidate = CandidateProposal(
        anchor="delete their posts",
        key="post_deletion_semantics",
        category=Category.STATE,
        decision_type=DecisionType.CHOICE,
        layer=Layer.BEHAVIOUR,
        summary="Whether deletion can be undone",
        divergence_scenario="A user deletes a post and later wants it back",
        outcomes=[
            OutcomeProposal(
                label="Reversible",
                effect_in_scenario="The user can restore the post",
            ),
            OutcomeProposal(
                label="Permanent",
                effect_in_scenario="The post cannot be restored",
            ),
        ],
    )

    session = analyse(
        FakeLLM([AnalysisProposal.from_candidates([candidate])]),
        create_session(requirement),
    )

    llm = FakeLLM([
        EvidenceClaim(
            decision_key="post_deletion_semantics",
            quote=None,
            excludes_others=False,
        ),
        ImpactClaim(
            decision_key="post_deletion_semantics",
            material=False,
            level=ImpactLevel.LOW,
            reason="The alternatives do not materially affect the required behaviour.",
        ),
    ])

    updated, report = run_audit(llm, session)

    decision = updated.decisions["post_deletion_semantics"]
    assert decision.status is DecisionStatus.NOT_MATERIAL
    assert decision.is_material is False
    assert report.not_material == ("post_deletion_semantics",)
    assert report.unresolved == ()

def test_explicit_requirement_resolves_choice_by_text():
    requirement = "Users can permanently delete their posts."

    candidate = CandidateProposal(
        anchor="permanently delete their posts",
        key="post_deletion_semantics",
        category=Category.STATE,
        decision_type=DecisionType.CHOICE,
        layer=Layer.BEHAVIOUR,
        summary="Whether deletion can be undone",
        divergence_scenario="A user deletes a post and later wants it back",
        outcomes=[
            OutcomeProposal(
                label="Reversible",
                effect_in_scenario="The user can restore the post",
            ),
            OutcomeProposal(
                label="Permanent",
                effect_in_scenario="The post cannot be restored",
            ),
        ],
    )

    session = analyse(
        FakeLLM([AnalysisProposal.from_candidates([candidate])]),
        create_session(requirement),
    )

    permanent_id = next(
        outcome.id
        for outcome in session.decisions["post_deletion_semantics"].outcomes
        if outcome.label == "Permanent"
    )

    llm = FakeLLM([
        EvidenceClaim(
            decision_key="post_deletion_semantics",
            supported_outcome_id=permanent_id,
            quote="permanently delete their posts",
            excludes_others=True,
            exclusion_reason="The requirement explicitly says deletion is permanent.",
        ),
    ])

    updated, report = run_audit(llm, session)

    decision = updated.decisions["post_deletion_semantics"]
    assert decision.status is DecisionStatus.RESOLVED_BY_TEXT
    assert decision.chosen_outcome_id == permanent_id
    assert decision.evidence_verdict.value == "resolving"
    assert report.resolved_by_text == ("post_deletion_semantics",)
    assert len(llm.calls) == 1


def test_conflicting_cancellation_rules_cannot_be_resolved_by_quoting_only_one_rule():
    requirement = (
        "Customers may cancel any rental without a fee up to pickup time, "
        "but cancellation fees apply to all cancellations."
    )
    session = analyse(FakeLLM([AnalysisProposal.from_candidates([])]), create_session(requirement))
    llm = _audit_claims_as_not_material(
        session,
        resolving_key="cancellation_fee_policy_conflict",
        quote="cancellation fees apply to all cancellations",
    )

    updated, report = run_audit(llm, session)
    decision = updated.decisions["cancellation_fee_policy_conflict"]

    assert decision.status is DecisionStatus.UNRESOLVED
    assert decision.evidence_verdict is EvidenceVerdict.NON_EXCLUDING
    assert decision.is_material is True
    assert report.unresolved == ("cancellation_fee_policy_conflict",)


def test_cancellation_fee_condition_remains_material_when_audit_claims_otherwise():
    session = analyse(
        FakeLLM([AnalysisProposal.from_candidates([])]),
        create_session("Build an app. Cancellation fees may apply."),
    )

    updated, report = run_audit(_audit_claims_as_not_material(session), session)

    decision = updated.decisions["cancellation_fee_condition"]
    assert decision.status is DecisionStatus.UNRESOLVED
    assert decision.is_material is True
    assert report.unresolved == ("cancellation_fee_condition",)


def test_may_charge_cancellation_fee_remains_unresolved_when_audit_claims_otherwise():
    session = analyse(
        FakeLLM([AnalysisProposal.from_candidates([])]),
        create_session("The system may charge a cancellation fee."),
    )

    updated, report = run_audit(_audit_claims_as_not_material(session), session)

    decision = updated.decisions["cancellation_fee_condition"]
    assert decision.status is DecisionStatus.UNRESOLVED
    assert decision.is_material is True
    assert report.unresolved == ("cancellation_fee_condition",)


def test_refund_destination_remains_material_when_unspecified():
    session = analyse(
        FakeLLM([AnalysisProposal.from_candidates([])]),
        create_session("The shop provides a refund for an approved return."),
    )

    updated, report = run_audit(_audit_claims_as_not_material(session), session)

    decision = updated.decisions["approved_return_refund_method"]
    assert decision.status is DecisionStatus.UNRESOLVED
    assert decision.is_material is True
    assert report.unresolved == ("approved_return_refund_method",)


def test_reminder_lead_time_is_material_because_it_changes_notification_timing():
    session = analyse(
        FakeLLM([AnalysisProposal.from_candidates([])]),
        create_session("The app sends booking reminders before the reservation."),
    )

    updated, report = run_audit(_audit_claims_as_not_material(session), session)

    decision = updated.decisions["appointment_reminder_lead_time"]
    assert decision.status is DecisionStatus.UNRESOLVED
    assert decision.is_material is True
    assert report.unresolved == ("appointment_reminder_lead_time",)


def test_missing_upload_size_limit_is_material_because_it_changes_accepted_files():
    requirement = "The portal restricts the size of uploaded files."
    candidate = CandidateProposal(
        anchor="restricts the size of uploaded files",
        key="maximum_upload_file_size",
        category=Category.BOUNDARY,
        decision_type=DecisionType.VALUE,
        layer=Layer.BEHAVIOUR,
        summary="Maximum uploaded file size",
        divergence_scenario="Files above or below the maximum are accepted or rejected",
        outcomes=[],
        parameter_name="maximum file size",
        parameter_unit="MB",
    )
    session = analyse(
        FakeLLM([AnalysisProposal.from_candidates([candidate])]),
        create_session(requirement),
    )

    updated, report = run_audit(_audit_claims_as_not_material(session), session)

    decision = updated.decisions["maximum_upload_file_size"]
    assert decision.status is DecisionStatus.UNRESOLVED
    assert decision.is_material is True
    assert report.unresolved == ("maximum_upload_file_size",)
