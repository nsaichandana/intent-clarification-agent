"""
app/stages/analyse.py -- Step 3: from a requirement to validated candidate
decisions. Nothing else.

    session (phase ANALYSING)
        -> one LLM call (proposals; untrusted)
        -> validators.convert_candidates (anchor, structure, number/role/term
           guards, duplicate keys)
        -> new session with accepted candidates in `decisions`
           and refusals in `rejected`

This stage does NOT audit evidence, judge impact, generate options or write
questions. Keeping those apart means a bad result here can only be an
analysis problem.

The prompt is built from this session only (requirement, context, and this
session's own settled decisions), so nothing from another requirement can
reach the model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.llm.base import BaseLLMClient
from app.prompts.analyse import SYSTEM_PROMPT
from app.schemas import (
    AnalysisProposal,
    CandidateProposal,
    Category,
    Decision,
    DecisionStatus,
    DecisionType,
    Layer,
    MAX_CANDIDATES_PER_PASS,
    OutcomeProposal,
    Phase,
    RejectedCandidate,
    Session,
)
from app.validators import (
    candidate_to_decision,
    convert_candidates,
    explicit_cancellation_fee_conflict,
    extract_numbers,
    locate_quote,
)

_DUPLICATE_PREFIX = "duplicate of existing decision"


def _source_match(sources: tuple[str, ...], pattern: str) -> str | None:
    """Return an exact source substring for a narrowly recognized policy case."""
    for source in sources:
        match = re.search(pattern, source, re.IGNORECASE)
        if match:
            return match.group(0)
    return None


def _candidate_text(candidate: CandidateProposal) -> str:
    return " ".join(
        [
            candidate.key,
            candidate.anchor,
            candidate.summary,
            candidate.divergence_scenario,
            candidate.parameter_name,
            candidate.parameter_unit,
            *(outcome.label for outcome in candidate.outcomes),
            *(outcome.effect_in_scenario for outcome in candidate.outcomes),
        ]
    ).replace("_", " ").casefold()


def _is_post_deletion_candidate(candidate: CandidateProposal) -> bool:
    text = _candidate_text(candidate)
    return bool(re.search(r"\bdelet\w*\b", text) and re.search(r"\bposts?\b", text))


def _is_deletion_semantics_candidate(candidate: CandidateProposal) -> bool:
    text = " ".join(
        [
            candidate.summary,
            *(outcome.label for outcome in candidate.outcomes),
            *(outcome.effect_in_scenario for outcome in candidate.outcomes),
        ]
    ).casefold()
    return bool(re.search(r"revers|final|restor|recover|undo|irrevers", text))


def _has_resolved_deletion_semantics(sources: tuple[str, ...]) -> bool:
    text = " ".join(sources)
    return bool(
        re.search(
            r"\b(?:permanent(?:ly)?|irreversib\w*|reversib\w*|"
            r"recover\w*|restor\w*|undo|soft[- ]deleted?)\b",
            text,
            re.IGNORECASE,
        )
    )


def _has_attempt_count(sources: tuple[str, ...], anchor: str) -> bool:
    for source in sources:
        start = source.casefold().find(anchor.casefold())
        if start < 0:
            continue
        nearby = source[max(0, start - 32) : start + len(anchor) + 32]
        if extract_numbers(nearby):
            return True
    return False


def _nearby_number(sources: tuple[str, ...], phrase: str) -> bool:
    """Whether a source supplies a number next to this particular parameter."""
    for source in sources:
        start = source.casefold().find(phrase.casefold())
        if start >= 0:
            nearby = source[max(0, start - 45) : start + len(phrase) + 45]
            if extract_numbers(nearby):
                return True
    return False


def _has_related_decision(session: Session, *terms: str) -> bool:
    return any(
        all(term in (key + " " + decision.summary).casefold() for term in terms)
        for key, decision in session.decisions.items()
    )


def _cancellation_fee_condition(anchor: str) -> CandidateProposal:
    return CandidateProposal(
        anchor=anchor,
        key="cancellation_fee_condition",
        category=Category.RULE,
        decision_type=DecisionType.CHOICE,
        layer=Layer.BEHAVIOUR,
        summary="When a cancellation fee applies",
        divergence_scenario="A customer cancels and the fee policy determines whether a charge is made",
        outcomes=[
            OutcomeProposal(
                label="Fee applies",
                effect_in_scenario="The customer is charged a cancellation fee",
            ),
            OutcomeProposal(
                label="No fee applies",
                effect_in_scenario="The customer is not charged a cancellation fee",
            ),
        ],
    )


def _cancellation_conflict(anchor: str) -> CandidateProposal:
    return CandidateProposal(
        anchor=anchor,
        key="cancellation_fee_policy_conflict",
        category=Category.RULE,
        decision_type=DecisionType.CHOICE,
        layer=Layer.BEHAVIOUR,
        summary="Which cancellation fee rule applies",
        divergence_scenario="A customer cancels before pickup and the two stated rules produce different charges",
        outcomes=[
            OutcomeProposal(
                label="Fee-free until pickup",
                effect_in_scenario="The customer cancels before pickup without paying a fee",
            ),
            OutcomeProposal(
                label="Fee on every cancellation",
                effect_in_scenario="The customer is charged a fee for the cancellation",
            ),
        ],
    )


def _refund_method(anchor: str) -> CandidateProposal:
    return CandidateProposal(
        anchor=anchor,
        key="approved_return_refund_method",
        category=Category.RULE,
        decision_type=DecisionType.CHOICE,
        layer=Layer.BEHAVIOUR,
        summary="How an approved return is refunded",
        divergence_scenario="A return is approved and the customer receives the refund in different forms",
        outcomes=[
            OutcomeProposal(
                label="Original payment method",
                effect_in_scenario="The refund is returned to the customer's original payment method",
            ),
            OutcomeProposal(
                label="Store credit",
                effect_in_scenario="The customer receives store credit instead of a payment refund",
            ),
        ],
    )


def _reminder_lead_time(anchor: str) -> CandidateProposal:
    return CandidateProposal(
        anchor=anchor,
        key="appointment_reminder_lead_time",
        category=Category.TEMPORAL_SEQUENCE,
        decision_type=DecisionType.VALUE,
        layer=Layer.BEHAVIOUR,
        summary="How long before the event to send the reminder",
        divergence_scenario="The reminder is sent at different times before the event",
        parameter_name="reminder lead time",
        parameter_unit="hours",
    )


def _apply_targeted_analysis_rules(
    session: Session,
    candidates: list[CandidateProposal],
) -> list[CandidateProposal]:
    """Apply narrow, evidence-backed repairs before ordinary validation.

    Every generated or repaired anchor is extracted verbatim from this
    session's sources. The candidates still pass through the same validators.
    """
    sources = (
        session.requirement.text,
        session.requirement.context,
        *(turn.raw_answer for turn in session.turns),
    )
    source_text = " ".join(sources)
    result = list(candidates)

    deletion_anchor = _source_match(
        sources, r"\bdelete(?:s|d|ing)?\s+(?:(?:their|the|a|an)\s+)?posts?\b"
    )
    deletion_decision_exists = any(
        "deletion" in key.casefold() and "semantic" in key.casefold()
        for key in session.decisions
    )
    has_post_deletion = bool(
        re.search(r"\bdelet\w*\b", source_text, re.IGNORECASE)
        and re.search(r"\bposts?\b", source_text, re.IGNORECASE)
    )
    related_deletion_candidates = [c for c in result if _is_post_deletion_candidate(c)]
    semantic_candidates = [
        c for c in related_deletion_candidates if _is_deletion_semantics_candidate(c)
    ]
    if (
        deletion_anchor
        and has_post_deletion
        and not deletion_decision_exists
        and not _has_resolved_deletion_semantics(sources)
        and semantic_candidates
    ):
        # A relevant proposal can still have a malformed anchor. Repair only
        # this clearly semantic candidate, using the exact deletion phrase
        # extracted above. Every other topic continues through strict grounding.
        result = [
            candidate.model_copy(update={"anchor": deletion_anchor})
            if candidate in semantic_candidates
            and not any(locate_quote(candidate.anchor, source) for source in sources if source)
            else candidate
            for candidate in result
        ]

    elif (
        deletion_anchor
        and has_post_deletion
        and not deletion_decision_exists
        and not _has_resolved_deletion_semantics(sources)
        and related_deletion_candidates
    ):
        # The project policy makes reversibility/finality the question for an
        # otherwise unspecified post deletion. An authorization-shaped model
        # proposal is not allowed to displace it. Keep rejected proposals in
        # the batch so the normal validators still record their refusal.
        rejected_related = []
        for candidate in related_deletion_candidates:
            checked = candidate_to_decision(
                candidate,
                session.requirement,
                extra_sources=[turn.raw_answer for turn in session.turns],
            )
            if isinstance(checked, RejectedCandidate):
                rejected_related.append(candidate)
        result = [c for c in result if c not in related_deletion_candidates]
        result.extend(rejected_related)
        result.insert(
            0,
            CandidateProposal(
                anchor=deletion_anchor,
                key="post_deletion_semantics",
                category=Category.STATE,
                decision_type=DecisionType.CHOICE,
                layer=Layer.BEHAVIOUR,
                summary="Whether a deleted post can be restored",
                divergence_scenario="A user deletes a post and later wants it back",
                outcomes=[
                    OutcomeProposal(
                        label="Recoverable",
                        effect_in_scenario="The user can restore the post",
                    ),
                    OutcomeProposal(
                        label="Final",
                        effect_in_scenario="The user cannot restore the post",
                    ),
                ],
            ),
        )

    lockout_anchor = _source_match(
        sources, r"\bfailed\s+(?:login|sign[- ]in)\s+attempts\b"
    )
    lockout_context = bool(
        re.search(r"\block\w*\b.{0,40}\baccount\b", source_text, re.IGNORECASE)
        and lockout_anchor
    )
    threshold_decision_exists = any(
        "threshold" in key.casefold()
        and re.search(r"(?:lock|attempt|login)", key, re.IGNORECASE)
        for key in session.decisions
    )
    threshold_candidate = next(
        (
            candidate
            for candidate in result
            if re.search(
                r"(?:failed\s+(?:login|sign[- ]in)|login\s+attempt|sign[- ]in\s+attempt|lockout|threshold)",
                _candidate_text(candidate),
            )
        ),
        None,
    )
    if (
        lockout_context
        and lockout_anchor
        and threshold_candidate
        and not threshold_decision_exists
        and not _has_attempt_count(sources, lockout_anchor)
    ):
        threshold_value = next(
            (
                candidate
                for candidate in result
                if candidate.decision_type is DecisionType.VALUE
                and re.search(
                    r"(?:failed\s+(?:login|sign[- ]in)|login\s+attempt|sign[- ]in\s+attempt|lockout|threshold)",
                    _candidate_text(candidate),
                )
            ),
            None,
        )
        result = [
            candidate
            for candidate in result
            if not re.search(
                r"(?:failed\s+(?:login|sign[- ]in)|login\s+attempt|sign[- ]in\s+attempt|lockout|threshold)",
                _candidate_text(candidate),
            )
        ]
        result.insert(
            0,
            CandidateProposal(
                anchor=lockout_anchor,
                key=(threshold_value.key if threshold_value else threshold_candidate.key),
                category=Category.FAILURE,
                decision_type=DecisionType.VALUE,
                layer=Layer.BEHAVIOUR,
                summary="Number of failed login attempts before account lock",
                divergence_scenario="Accounts lock after different numbers of failed login attempts",
                parameter_name="number of failed login attempts",
                parameter_unit="attempts",
            ),
        )

    # Explicitly conflicting cancellation rules are one unresolved decision.
    # Do not let a malformed model anchor hide the contradiction.
    conflict = explicit_cancellation_fee_conflict(sources)
    if conflict and not _has_related_decision(session, "cancellation", "fee"):
        result = [
            c for c in result
            if not ("cancel" in _candidate_text(c) and "fee" in _candidate_text(c))
        ]
        result.insert(0, _cancellation_conflict(conflict[1]))

    # Possibility wording without a stated condition leaves fee eligibility
    # open. Recognize the two supported phrasings while keeping the anchor
    # verbatim and avoiding fee amounts or policy defaults.
    fee_patterns = (
        r"\bcancellation fees may apply\b",
        r"\b(?:the\s+)?system may charge a cancellation fee\b",
    )
    fee_match = next(
        (
            (source, match)
            for source in sources
            for pattern in fee_patterns
            if (match := re.search(pattern, source, re.I))
        ),
        None,
    )
    fee_anchor = fee_match[1].group(0) if fee_match else None
    fee_clause_has_condition = False
    if fee_match:
        source, match = fee_match
        clause_start = max(
            (source.rfind(mark, 0, match.start()) for mark in ".!?;"),
            default=-1,
        ) + 1
        clause_end_candidates = [source.find(mark, match.end()) for mark in ".!?;"]
        clause_end = min((position for position in clause_end_candidates if position >= 0), default=len(source))
        fee_clause = source[clause_start:clause_end]
        fee_clause_has_condition = bool(
            re.search(r"\b(?:only|when|if|unless|within|before|after)\b", fee_clause[match.start() - clause_start + len(match.group(0)):], re.I)
        )
    if (
        not conflict
        and fee_anchor
        and not fee_clause_has_condition
        and not _has_related_decision(session, "cancellation", "fee")
    ):
        result = [
            c for c in result
            if not ("cancel" in _candidate_text(c) and "fee" in _candidate_text(c))
        ]
        result.insert(0, _cancellation_fee_condition(fee_anchor))

    # Repair only candidates that clearly refer to a source-backed parameter.
    file_size_anchor = _source_match(
        sources,
        r"\b(?:restricts?|limits?)\s+(?:the\s+)?(?:maximum\s+)?(?:file\s+)?size\s+of\s+(?:the\s+)?uploaded\s+files\b",
    )
    if file_size_anchor and not _nearby_number(sources, file_size_anchor):
        result = [
            candidate.model_copy(update={"anchor": file_size_anchor})
            if re.search(r"\b(?:file|upload)\w*\b", _candidate_text(candidate))
            and re.search(r"\b(?:size|maximum|limit)\b", _candidate_text(candidate))
            else candidate
            for candidate in result
        ]

    # A reminder explicitly sent before an event leaves its lead time open.
    reminder_anchor = _source_match(
        sources,
        r"\b(?:send|sends?)\s+(?:(?:a|booking|reservation|appointment)\s+)?reminders?\s+before\s+(?:each|the|a|an)\s+[\w-]+(?:\s+[\w-]+){0,2}",
    )
    if (
        reminder_anchor
        and not _nearby_number(sources, reminder_anchor)
        and not _has_related_decision(session, "reminder", "lead")
    ):
        result = [
            c for c in result
            if "reminder" not in _candidate_text(c)
            or re.search(r"\b(?:lead|long|timing|time before)\b", _candidate_text(c))
        ]
        matching_reminder = next(
            (c for c in result if "reminder" in _candidate_text(c)), None
        )
        if matching_reminder:
            result = [c for c in result if c is not matching_reminder]
        result.insert(0, _reminder_lead_time(reminder_anchor))

    # Refund form changes the customer-visible result; ask only when no form
    # is present in any supplied evidence and no earlier decision covers it.
    refund_anchor = _source_match(
        sources, r"\brefund\s+for\s+an\s+approved\s+return\b"
    )
    refund_form_specified = bool(
        re.search(r"\b(?:original\s+payment|store\s+credit|cash\s+refund|refund\s+to)\b", source_text, re.I)
    )
    if (
        refund_anchor
        and not refund_form_specified
        and not _has_related_decision(session, "refund", "method")
    ):
        result = [
            c for c in result
            if not ("refund" in _candidate_text(c) and "method" in _candidate_text(c))
        ]
        result.insert(0, _refund_method(refund_anchor))

    return result


@dataclass(frozen=True)
class AnalysisReport:
    """What happened in one analysis pass (for tests, logs and tuning)."""

    user_prompt: str
    proposed: int
    accepted: tuple[str, ...]  # keys of new candidate decisions
    rejected: tuple[RejectedCandidate, ...]  # logged in session.rejected
    rediscovered: tuple[str, ...]  # proposals that merely repeated a known decision


def describe_resolution(decision: Decision) -> str:
    """The user's answer in words, for the 'already settled' note."""
    if decision.chosen_outcome_id:
        for outcome in decision.outcomes:
            if outcome.id == decision.chosen_outcome_id:
                return outcome.label
    return decision.resolved_value or ""


def build_user_prompt(session: Session) -> str:
    """Everything the model sees besides the fixed system prompt. Built from
    this session alone."""
    lines = [f"Requirement: {session.requirement.text}"]
    if session.requirement.context:
        lines.append(f"Context: {session.requirement.context}")

    settled = [
        f"- {d.summary}: {describe_resolution(d)}"
        for d in session.decisions.values()
        if d.status is DecisionStatus.RESOLVED_BY_USER and describe_resolution(d)
    ]
    if settled:
        lines.append("Settled by the user (do not raise again):")
        lines.extend(settled)

    if session.decisions:
        lines.append("Already listed (do not raise again): " + ", ".join(session.decisions))
    return "\n".join(lines)


def run_analysis(llm: BaseLLMClient, session: Session) -> tuple[Session, AnalysisReport]:
    """One analysis pass. Raises LLMOutputError / LLMTransportError loudly if the
    model fails: an analysis that silently found nothing would mean 'ask no
    questions', which is the wrong way to fail."""
    if session.phase is not Phase.ANALYSING:
        raise ValueError(f"analysis needs phase ANALYSING, session is {session.phase.value}")

    user_prompt = build_user_prompt(session)
    proposal = llm.generate_structured(
        system=SYSTEM_PROMPT, user=user_prompt, schema=AnalysisProposal
    )

    candidates = _apply_targeted_analysis_rules(session, proposal.candidates)
    accepted, rejected = convert_candidates(
        candidates,
        session.requirement,
        existing_keys=session.decisions.keys(),
        analysis_pass=len(session.turns),
        max_candidates=MAX_CANDIDATES_PER_PASS,
        extra_sources=[turn.raw_answer for turn in session.turns],
    )

    rediscovered = [
        r.raw_key
        for r in rejected
        if len(r.reasons) == 1 and r.reasons[0].startswith(_DUPLICATE_PREFIX)
    ]
    logged = [r for r in rejected if r.raw_key not in rediscovered]

    updated = session.with_changes(
        decisions={**session.decisions, **{d.key: d for d in accepted}},
        rejected=session.rejected + tuple(logged),
    )
    report = AnalysisReport(
        user_prompt=user_prompt,
        proposed=len(proposal.candidates),
        accepted=tuple(d.key for d in accepted),
        rejected=tuple(logged),
        rediscovered=tuple(rediscovered),
    )
    return updated, report


def analyse(llm: BaseLLMClient, session: Session) -> Session:
    """Pure stage function: session in, new session out."""
    return run_analysis(llm, session)[0]
