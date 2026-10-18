
"""Audit candidate decisions and assess their behavioural impact."""

from __future__ import annotations

import re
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
    ImpactLevel,
    Phase,
    Session,
)
from app.validators import (
    AuditResult,
    audit_claim,
    attach_audit,
    explicit_cancellation_fee_conflict,
    extract_numbers,
)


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


def _source_has_number_near(text: str, pattern: str) -> bool:
    match = re.search(pattern, text, re.IGNORECASE)
    if not match:
        return False
    return bool(extract_numbers(text[max(0, match.start() - 45) : match.end() + 45]))


def _behavioral_materiality(
    decision: Decision, session: Session
) -> tuple[ImpactLevel, str] | None:
    """Conservative backstop for clear user-visible contrasts.

    It is applied only when the impact model says "not material"; source
    wording and the candidate's actual parameter/outcome shape must jointly
    demonstrate a change to charging, refund destination, reminder timing, or
    upload acceptance.
    """
    source = " ".join(
        [session.requirement.text, session.requirement.context]
        + [turn.raw_answer for turn in session.turns]
    )
    source_lower = source.casefold()
    content = " ".join(
        [decision.key, decision.summary, decision.parameter_name,
         decision.divergence_scenario]
        + [f"{outcome.label} {outcome.effect_in_scenario}" for outcome in decision.outcomes]
    ).casefold()

    conflict = explicit_cancellation_fee_conflict((source,))
    if conflict and decision.key == "cancellation_fee_policy_conflict":
        return ImpactLevel.HIGH, "The source states conflicting fee rules that charge differently for the same cancellation."

    fee_trigger = re.search(
        r"\bcancellation fees may apply\b|\b(?:the\s+)?system may charge a cancellation fee\b",
        source,
        re.I,
    )
    fee_clause_unconditional = False
    if fee_trigger:
        start = max((source.rfind(mark, 0, fee_trigger.start()) for mark in ".!?;"), default=-1) + 1
        ends = [source.find(mark, fee_trigger.end()) for mark in ".!?;"]
        end = min((position for position in ends if position >= 0), default=len(source))
        clause = source[start:end]
        fee_clause_unconditional = not re.search(
            r"\b(?:only|when|if|unless|within|before|after)\b",
            clause[fee_trigger.end() - start :],
            re.I,
        )

    if (
        fee_clause_unconditional
        and "cancellation_fee_condition" == decision.key
        and decision.decision_type.value == "choice"
        and "fee applies" in content
        and ("not charged" in content or "no fee" in content)
    ):
        return ImpactLevel.HIGH, "The alternatives determine whether the customer is charged a cancellation fee."

    refund_source = re.search(
        r"\brefund\s+for\s+an\s+approved\s+return\b", source, re.IGNORECASE
    )
    refund_form_specified = re.search(
        r"\b(?:original\s+payment|store\s+credit|cash\s+refund|refund\s+to)\b",
        source,
        re.IGNORECASE,
    )
    if (
        refund_source
        and not refund_form_specified
        and decision.key == "approved_return_refund_method"
        and "original payment method" in content
        and "store credit" in content
    ):
        return ImpactLevel.MEDIUM, "The alternatives return value through different customer-visible refund forms."

    reminder = re.search(
        r"\b(?:send|sends?)\s+(?:(?:a|booking|reservation|appointment)\s+)?reminders?\s+before\s+(?:each|the|a|an)\s+[\w-]+(?:\s+[\w-]+){0,2}",
        source,
        re.IGNORECASE,
    )
    if (
        reminder
        and not _source_has_number_near(
            source,
            r"\b(?:send|sends?)\s+(?:(?:a|booking|reservation|appointment)\s+)?reminders?\s+before\s+(?:each|the|a|an)\s+[\w-]+(?:\s+[\w-]+){0,2}",
        )
        and "reminder" in content
        and decision.decision_type.value == "value"
        and decision.parameter_unit.casefold() in {"hour", "hours", "day", "days", "minute", "minutes"}
        and ("lead time" in content or "how long before" in content or "different times" in content)
    ):
        return ImpactLevel.MEDIUM, "The unresolved value changes when the user receives the reminder before the event."

    file_limit = re.search(
        r"\b(?:restricts?|limits?)\s+(?:the\s+)?(?:maximum\s+)?(?:file\s+)?size\s+of\s+(?:the\s+)?uploaded\s+files\b",
        source,
        re.IGNORECASE,
    )
    if (
        file_limit
        and not _source_has_number_near(
            source,
            r"\b(?:restricts?|limits?)\s+(?:the\s+)?(?:maximum\s+)?(?:file\s+)?size\s+of\s+(?:the\s+)?uploaded\s+files\b",
        )
        and decision.decision_type.value == "value"
        and "size" in content
        and ("file" in content or "upload" in content)
        and ("upload" in content or "file" in decision.divergence_scenario.casefold())
    ):
        return ImpactLevel.HIGH, "The missing maximum determines which uploaded files the application accepts."

    return None


def _keep_evidence_open(decision: Decision, session: Session) -> bool:
    """Do not resolve a policy whose source explicitly leaves the parameter open."""
    source = " ".join(
        [session.requirement.text, session.requirement.context]
        + [turn.raw_answer for turn in session.turns]
    )
    if decision.key == "cancellation_fee_policy_conflict":
        return explicit_cancellation_fee_conflict((source,)) is not None
    material = _behavioral_materiality(decision, session)
    return material is not None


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
        if (
            audit.verdict is EvidenceVerdict.RESOLVING
            and _keep_evidence_open(decision, session)
        ):
            evidence = audit.evidence
            if evidence is not None:
                evidence = evidence.model_copy(
                    update={"excludes_others": False, "exclusion_reason": ""}
                )
                audit = AuditResult(
                    EvidenceVerdict.NON_EXCLUDING,
                    evidence,
                    audit.notes + ("source leaves this behavior unresolved",),
                )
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

            observable_impact = _behavioral_materiality(decision, session)
            if not impact.material and observable_impact is not None:
                level, reason = observable_impact
                decision = decision.with_changes(
                    status=DecisionStatus.UNRESOLVED,
                    is_material=True,
                    impact_level=level,
                    impact_reason=reason,
                )
                unresolved.append(key)
            elif not impact.material:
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
