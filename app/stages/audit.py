
"""Audit candidate decisions and assess their behavioural impact."""

from __future__ import annotations

from dataclasses import dataclass

from app import llm
from app.llm.base import BaseLLMClient
from app.prompts.audit import SYSTEM_PROMPT
from app.schemas import (
    Decision,
    DecisionStatus,
    EvidenceClaim,
    EvidenceSource,
    EvidenceVerdict,
    ImpactClaim,
    Phase,
    Session,
)
from app.validators import audit_claim, attach_audit


@dataclass(frozen=True)
class AuditReport:
    audited: tuple[str, ...]
    resolved_by_text: tuple[str, ...]
    not_material: tuple[str, ...]
    unresolved: tuple[str, ...]


def _sources(session: Session) -> dict[EvidenceSource, str]:
    answers = "\n".join(turn.raw_answer for turn in session.turns)
    return {
        EvidenceSource.REQUIREMENT: session.requirement.text,
        EvidenceSource.CONTEXT: session.requirement.context,
        EvidenceSource.USER_ANSWER: answers,
    }


def _decision_prompt(decision: Decision, session: Session) -> str:
    lines = [
        f"Requirement: {session.requirement.text}",
        f"Context: {session.requirement.context or '(none)'}",
        f"Decision key: {decision.key}",
        f"Summary: {decision.summary}",
        f"Anchor: {decision.anchor}",
        f"Scenario: {decision.divergence_scenario}",
    ]

    if decision.outcomes:
        lines.append("Possible outcomes:")
        for outcome in decision.outcomes:
            lines.append(
                f"- ID: {outcome.id}; label: {outcome.label}; "
                f"effect: {outcome.effect_in_scenario}"
            )

    if decision.parameter_name:
        lines.append(f"Quantity: {decision.parameter_name}")
        lines.append(f"Unit: {decision.parameter_unit or '(not specified)'}")

    if session.turns:
        lines.append("User answers:")
        lines.extend(f"- {turn.raw_answer}" for turn in session.turns)

    return "\n".join(lines)


def run_audit(
    llm: BaseLLMClient,
    session: Session,
) -> tuple[Session, AuditReport]:
    """Audit every candidate decision without mutating the original session."""
    if session.phase is not Phase.ANALYSING:
        raise ValueError(
            f"audit needs phase ANALYSING, session is {session.phase.value}"
        )

    sources = _sources(session)
    decisions = dict(session.decisions)
    resolved: list[str] = []
    not_material: list[str] = []
    unresolved: list[str] = []
    audited: list[str] = []

    
    for key, decision in decisions.items():
        if decision.status is not DecisionStatus.CANDIDATE:
            continue

        prompt = _decision_prompt(decision, session)

        claim = llm.generate_structured(
            system=SYSTEM_PROMPT
            + "\nReturn only an evidence claim matching the requested schema.",
            user=prompt,
            schema=EvidenceClaim,
        )

        audit = audit_claim(claim, decision, sources)
        decision = attach_audit(decision, audit)

        if audit.verdict is EvidenceVerdict.RESOLVING:
            changes: dict = {
                "status": DecisionStatus.RESOLVED_BY_TEXT,
            }

            if decision.decision_type.value == "choice":
                changes["chosen_outcome_id"] = (
                    audit.evidence.supported_outcome_id
                )
            else:
                # A VALUE decision needs an actual resolved value.
                decision = decision.with_changes(
                    evidence=None,
                    evidence_verdict=EvidenceVerdict.NONE_FOUND,
                )
                claim = None

            if claim is not None:
                decision = decision.with_changes(**changes)
                resolved.append(key)

        if decision.status is DecisionStatus.RESOLVED_BY_TEXT:
            pass
        else:
            impact = llm.generate_structured(
                system=SYSTEM_PROMPT
                + "\nReturn only an impact claim matching the requested schema.",
                user=prompt,
                schema=ImpactClaim,
            )

            if impact.decision_key != key:
                raise ValueError(
                    f"impact claim is for {impact.decision_key!r}, "
                    f"expected {key!r}"
                )

            if not impact.material:
                decision = decision.with_changes(
                    status=DecisionStatus.NOT_MATERIAL,
                    is_material=False,
                    impact_level=None,
                    impact_reason=impact.reason,
                )
                not_material.append(key)
            else:
                decision = decision.with_changes(
                    status=DecisionStatus.UNRESOLVED,
                    is_material=True,
                    impact_level=impact.level,
                    impact_reason=impact.reason,
                )
                unresolved.append(key)

        decisions[key] = decision
        audited.append(key)


    updated = session.with_changes(decisions=decisions)
    report = AuditReport(
        audited=tuple(audited),
        resolved_by_text=tuple(resolved),
        not_material=tuple(not_material),
        unresolved=tuple(unresolved),
    )
    return updated, report


def audit(llm: BaseLLMClient, session: Session) -> Session:
    """Convenience wrapper returning only the updated session."""
    return run_audit(llm, session)[0]
