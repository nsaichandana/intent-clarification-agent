
from app.llm.fake import FakeLLM
from app.schemas import (
    AnalysisProposal,
    CandidateProposal,
    Category,
    DecisionStatus,
    DecisionType,
    EvidenceClaim,
    ImpactClaim,
    ImpactLevel,
    Layer,
    OutcomeProposal,
    create_session,
)
from app.stages.analyse import analyse
from app.stages.audit import run_audit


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
