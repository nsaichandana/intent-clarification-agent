
"""Generate a structured, testable specification from a finalising session."""

from __future__ import annotations

import re
from dataclasses import dataclass

from pydantic import BaseModel, Field

from app.llm.base import BaseLLMClient
from app.validators import ROLE_TERMS, IMPLEMENTATION_TERMS, find_ungrounded_terms, explicit_cancellation_fee_conflict
from app.schemas import (
    AcceptanceCriterion,
    DecisionStatus,
    FinalSpec,
    Phase,
    Session,
    StopReason,
    VerificationScenario,
)


class AcceptanceCriterionProposal(BaseModel):
    """Acceptance criterion plus proposal-only source-feature references."""

    model_config = {"from_attributes": True}

    id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    decision_keys: tuple[str, ...] = ()
    feature_ids: list[str] = Field(default_factory=list)


class FinalSpecProposal(BaseModel):
    """Untrusted structured output requested from the LLM."""

    requirement_statement: str = Field(min_length=1)
    acceptance_criteria: list[AcceptanceCriterionProposal] = Field(min_length=1)
    scenarios: list[VerificationScenario] = Field(min_length=1)


@dataclass(frozen=True)
class RequestedFeature:
    """A deterministic, source-backed capability item for one finalisation."""

    id: str
    source_text: str
    actor: str
    action: str
    object: str
    details: tuple[str, ...]
    uncertain: bool = False


SYSTEM_PROMPT = """\
You generate a clear, structured, testable software specification.

Rules:
- Use only the original requirement, supplied context, and decisions in the input.
- Preserve the requirement's scope; do not make it broader or narrower.
- Preserve every explicitly requested capability in the acceptance criteria; keep distinct capabilities distinct.
- First identify every separately requested capability and each material detail
  that must be preserved. Then write acceptance criteria that explicitly cover
  each one; keep distinct capabilities separately identifiable when needed to
  verify none was omitted. The requirement statement and verification scenarios
  do not substitute for acceptance-criterion coverage. Only after completing
  the acceptance criteria, generate scenarios that test the specified behaviour.
- Use the REQUESTED FEATURE CHECKLIST supplied in the input. Cover every
  checklist item in acceptance criteria and include its ID(s) in each criterion's
  proposal-only feature_ids metadata. An ID does not count as coverage unless
  the criterion text states that behavior. Preserve source clauses marked
  unclassified using their source wording; do not omit them.
- Incorporate decisions resolved by the user and decisions resolved by
  explicit requirement evidence.
- Apply each user answer only to the decision and scope of the question it answers. Do not extend it to adjacent policies.
- Keep each actor's responsibilities aligned with the source; do not transfer an action to another role.
- Do not invent features, business rules, limits, roles, permissions,
  implementation choices, or additional workflow steps.
- Do not infer cardinality such as "one or more", multiple recipients,
  bulk actions, or multiple items unless the sources say so.
- A plausible user-interface step is not automatically a requirement.
- Treat unresolved decisions as unspecified. Do not silently choose an outcome.
- Every unresolved decision must be explicitly represented in the final
  specification as unspecified, not decided, or requiring clarification.
- Do not describe any particular outcome of an unresolved decision as fact.
- Each acceptance criterion must be traceable to the original requirement,
  context, or a resolved decision. Do not add acceptance criteria merely to
  make the specification look comprehensive.
- Each scenario must test stated or resolved behaviour without adding new
  preconditions, actors, quantities, or outcomes that the sources do not support.
- In Given, state only the precondition before the event under test. Do not describe that event as already completed.
- Keep scenario actions and outcomes traceable to source text or a resolved decision.
- Write acceptance criteria as observable, testable requirements.
- Write verification scenarios using Given, When, Then.
- Every criterion and scenario must have a unique, stable ID.
- Use decision_keys only for decision keys included in the input.
- Link unresolved decisions to specification items that explicitly preserve
  their unspecified status.
- Return only the JSON object matching the requested schema.
"""


# These phrases are deliberately checked by Python as well as requested
# in the prompt. This is a lightweight guard, not a full semantic proof.
_UNSPECIFIED_MARKERS = (
    "unspecified",
    "not specified",
    "not yet specified",
    "remains undecided",
    "not decided",
    "not yet decided",
    "not defined",
    "not yet defined",
    "requires clarification",
    "needs clarification",
    "to be clarified",
    "not determined",
    "not yet determined",
)


def _session_context(
    session: Session,
    requested_features: tuple[RequestedFeature, ...] | None = None,
) -> str:
    """Build a self-contained specification input from the session."""
    requested_features = requested_features or _requested_feature_checklist(session)
    lines = [
        "ORIGINAL REQUIREMENT:",
        session.requirement.text,
    ]

    if session.requirement.context:
        lines.extend([
            "",
            "ADDITIONAL CONTEXT:",
            session.requirement.context,
        ])

    lines.extend(["", "REQUESTED FEATURE CHECKLIST:"])
    if requested_features:
        for feature in requested_features:
            if feature.uncertain:
                lines.append(
                    f"- {feature.id} [UNCLASSIFIED SOURCE CLAUSE; preserve source wording]: "
                    f"{feature.source_text}"
                )
            else:
                details = "; ".join(feature.details) or "not separately identified"
                lines.append(
                    f"- {feature.id}: actor={feature.actor or 'not explicit'}; "
                    f"action={feature.action}; object={feature.object or 'not explicit'}; "
                    f"material details={details}. Source: {feature.source_text}"
                )
    else:
        lines.append("No independently requested action was confidently extracted.")

    lines.extend(["", "DECISIONS:"])

    if not session.decisions:
        lines.append("No behavioural decisions were recorded.")
    else:
        for decision in session.decisions.values():
            lines.extend([
                f"- Key: {decision.key}",
                f"  Summary: {decision.summary}",
                f"  Status: {decision.status.value}",
            ])

            if decision.status in (
                DecisionStatus.RESOLVED_BY_TEXT,
                DecisionStatus.RESOLVED_BY_USER,
            ):
                if decision.chosen_outcome_id:
                    outcome = next(
                        (
                            item
                            for item in decision.outcomes
                            if item.id == decision.chosen_outcome_id
                        ),
                        None,
                    )
                    if outcome is not None:
                        lines.append(
                            f"  Chosen behaviour: {outcome.label}"
                        )
                        lines.append(
                            f"  Effect: {outcome.effect_in_scenario}"
                        )
                elif decision.resolved_value:
                    lines.append(
                        f"  Resolved value: {decision.resolved_value}"
                    )

            elif decision.status is DecisionStatus.UNRESOLVED:
                lines.append(
                    "  Instruction: Do not assume an outcome. "
                    "Represent this decision explicitly as unspecified."
                )

            elif decision.status is DecisionStatus.NOT_MATERIAL:
                lines.append(
                    "  Instruction: This decision was judged not to require "
                    "clarification."
                )

    lines.extend([
        "",
        f"STOP REASON: {session.stop_reason.value}",
        f"CLARIFICATION TURNS USED: {len(session.turns)}",
    ])

    for turn in session.turns:
        lines.extend([
            f"Turn {turn.index}: {turn.question.text}",
            f"Answer: {turn.raw_answer}",
        ])

    return "\n".join(lines)



# Numeric claims in generated specification text are especially risky: a model
# can obey the prompt during analysis and still invent a threshold at finalisation.
# Keep this list intentionally explicit and conservative. IDs are excluded from
# the checked text, so AC-1 / SC-1 do not count as requirements.
_NUMBER_TOKENS = {
    "zero", "one", "two", "three", "four", "five", "six", "seven",
    "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen",
    "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty",
    "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    "once", "twice", "single", "first", "second", "third", "fourth",
    "fifth", "sixth", "seventh", "eighth", "ninth", "tenth",
}
_NUMBER_TOKEN_RE = re.compile(
    r"(?:\b\d+(?:\.\d+)?(?=(?:[A-Za-z]+(?:\b|$))|\b)|"
    + r"\b(?:"
    + "|".join(sorted(_NUMBER_TOKENS, key=len, reverse=True))
    + r")\b)",
    re.IGNORECASE,
)


def _source_evidence_text(session: Session) -> str:
    """Return only user/source facts that may ground generated numeric claims."""
    parts = [session.requirement.text, session.requirement.context or ""]
    parts.extend(turn.raw_answer for turn in session.turns)
    for decision in session.decisions.values():
        if decision.status in (
            DecisionStatus.RESOLVED_BY_TEXT,
            DecisionStatus.RESOLVED_BY_USER,
        ):
            if decision.resolved_value:
                parts.append(decision.resolved_value)
            if decision.chosen_outcome_id:
                chosen = next(
                    (o for o in decision.outcomes if o.id == decision.chosen_outcome_id),
                    None,
                )
                if chosen is not None:
                    parts.extend([chosen.label, chosen.effect_in_scenario])
    return " ".join(parts).casefold()


def _validate_numeric_grounding(final_spec: FinalSpec, session: Session) -> None:
    """Reject numeric/cardinality claims absent from the source evidence."""
    source_tokens = set(_NUMBER_TOKEN_RE.findall(_source_evidence_text(session)))
    entries = [final_spec.requirement_statement]
    entries.extend(item.text for item in final_spec.acceptance_criteria)
    entries.extend(
        " ".join((item.title, item.given, item.when, item.then))
        for item in final_spec.scenarios
    )

    unsupported: set[str] = set()
    for entry in entries:
        for token in _NUMBER_TOKEN_RE.findall(entry):
            normalised = token.casefold()
            if normalised not in source_tokens:
                unsupported.add(normalised)

    if unsupported:
        raise ValueError(
            "final specification contains unsupported numeric/cardinality "
            "claims not present in the requirement, context, or user answers: "
            + ", ".join(sorted(unsupported))
        )

def _validate_decision_references(
    final_spec: FinalSpec,
    session: Session,
) -> None:
    """Reject specification items that reference unknown decisions."""
    known_keys = set(session.decisions)

    items = (
        ("acceptance criterion", final_spec.acceptance_criteria),
        ("verification scenario", final_spec.scenarios),
    )

    for label, entries in items:
        for entry in entries:
            unknown_keys = set(entry.decision_keys) - known_keys

            if unknown_keys:
                raise ValueError(
                    f"{label} {entry.id} references unknown decision keys: "
                    + ", ".join(sorted(unknown_keys))
                )


def _validate_unresolved_decisions(
    final_spec: FinalSpec,
    session: Session,
) -> None:
    """Require unresolved decisions to remain explicitly unspecified."""
    unresolved_keys = {
        decision.key
        for decision in session.decisions.values()
        if decision.status is DecisionStatus.UNRESOLVED
    }

    if not unresolved_keys:
        return

    entries = [
        (
            "acceptance criterion",
            entry.id,
            entry.decision_keys,
            entry.text,
        )
        for entry in final_spec.acceptance_criteria
    ]

    entries.extend(
        (
            "verification scenario",
            entry.id,
            entry.decision_keys,
            " ".join((entry.title, entry.given, entry.when, entry.then)),
        )
        for entry in final_spec.scenarios
    )

    referenced_unresolved: set[str] = set()
    for label, entry_id, decision_keys, text in entries:
        linked_unresolved = set(decision_keys) & unresolved_keys
        if not linked_unresolved:
            continue
        referenced_unresolved.update(linked_unresolved)
        normalised_text = " ".join(text.lower().split())
        if not any(marker in normalised_text for marker in _UNSPECIFIED_MARKERS):
            raise ValueError(
                f"{label} {entry_id} references unresolved decision(s) "
                f"{', '.join(sorted(linked_unresolved))} but does not "
                "explicitly preserve their unresolved behaviour"
            )

    missing_keys = unresolved_keys - referenced_unresolved
    if missing_keys:
        raise ValueError(
            "unresolved decisions must be explicitly represented in the "
            "final specification: " + ", ".join(sorted(missing_keys))
        )


def _validate_resolved_numeric_values_in_acceptance_criteria(
    final_spec: FinalSpec,
    session: Session,
) -> None:
    """Keep answered quantitative values visible in the acceptance criteria."""
    for decision in session.decisions.values():
        if (
            decision.status is not DecisionStatus.RESOLVED_BY_USER
            or decision.decision_type.value != "value"
        ):
            continue
        turn = next(
            (item for item in session.turns if item.question.decision_key == decision.key),
            None,
        )
        if turn is None:
            continue
        value_tokens = {token.casefold() for token in _NUMBER_TOKEN_RE.findall(turn.raw_answer)}
        if not value_tokens:
            continue

        topic_terms = {
            word.casefold().rstrip("s")
            for word in re.findall(r"[a-z]+", f"{decision.key} {decision.parameter_name} {decision.summary}")
        } - {"the", "how", "long", "what", "when", "before", "after", "for", "to", "a", "of", "is", "be", "sent", "send"}
        unit_pattern = (
            re.compile(r"\b" + re.escape(decision.parameter_unit.rstrip("s")) + r"s?\b", re.I)
            if decision.parameter_unit
            else None
        )
        found = False
        for criterion in final_spec.acceptance_criteria:
            criterion_tokens = {token.casefold() for token in _NUMBER_TOKEN_RE.findall(criterion.text)}
            criterion_words = {word.casefold().rstrip("s") for word in re.findall(r"[a-z]+", criterion.text)}
            topic_matches = bool(topic_terms & criterion_words) or decision.key in criterion.decision_keys
            unit_matches = unit_pattern is None or bool(unit_pattern.search(criterion.text))
            if value_tokens <= criterion_tokens and unit_matches and topic_matches:
                found = True
                break
        if not found:
            raise ValueError(
                f"acceptance criteria omit the answered value for decision {decision.key!r}"
            )


# Small, explicit action vocabulary used to catch omitted source capabilities.
# This is a conservative backstop: it does not try to infer arbitrary natural
# language entailment or accept semantic synonyms beyond these listed forms.
_ACTION_FORMS: dict[str, tuple[str, ...]] = {
    "create": ("create", "creates", "created", "creating"),
    "sign_up": ("sign up", "signs up", "sign-up", "register", "registers"),
    "receive": ("receive", "receives", "received", "receiving"),
    "close": ("close", "closes", "closed", "closing"),
    "export": ("export", "exports", "exported", "exporting"),
    "lock": ("lock", "locks", "locked", "locking"),
    "update": ("update", "updates", "updated", "updating"),
    "record": ("record", "records", "recorded", "recording"),
    "send": ("send", "sends", "sent", "sending"),
    "book": ("book", "books", "booked"),
    "charge": ("charge", "charges", "charged", "charging"),
    "reschedule": ("reschedule", "reschedules", "rescheduled", "rescheduling"),
    "cancel": ("cancel", "cancels", "cancelled", "canceled", "cancellation", "cancellations"),
    "upload": ("upload", "uploads", "uploaded", "uploading"),
    "view": ("view", "views", "viewed", "viewing"),
    "approve": ("approve", "approves", "approved", "approving"),
    "delete": ("delete", "deletes", "deleted", "deleting"),
    "check": ("check", "checks", "checked", "checking"),
    "list": ("list", "lists", "listed", "listing"),
    "sign_in": ("sign in", "sign-in", "log in", "login"),
    "notify": ("notify", "notifies", "notified", "notification", "notifications"),
    "save": ("save", "saves", "saved", "saving"),
    "share": ("share", "shares", "shared", "sharing"),
}


def _actions_in(text: str) -> set[str]:
    lowered = text.casefold()
    return {
        action
        for action, forms in _ACTION_FORMS.items()
        if any(re.search(r"(?<![a-z])" + re.escape(form) + r"(?![a-z])", lowered) for form in forms)
    }


_CHECKLIST_UNKNOWN_MODAL_RE = re.compile(
    r"\b(?:can|may|must|should|will|shall)\s+([a-z][a-z-]+)\b", re.I
)
_CHECKLIST_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can",
    "do", "does", "for", "from", "has", "have", "in", "is",
    "it", "may", "must", "of", "on", "or", "should", "that", "the",
    "their", "then", "this", "to", "up", "when", "where", "which",
    "will", "with", "within", "without", "shall",
}
_CHECKLIST_CONCEPTS = {
    "visits": "appointment",
    "visit": "appointment",
    "appointments": "appointment",
    "services": "service",
    "comments": "note",
    "observations": "note",
    "remarks": "note",
    "notes": "note",
    "performed": "service_completion",
    "provided": "service_completion",
    "completed": "service_completion",
    "owners": "customer",
    "owner": "customer",
    "customers": "customer",
    "customer": "customer",
    "clients": "customer",
    "client": "customer",
    "files": "file",
    "uploads": "upload",
    "upload": "upload",
}
_CHECKLIST_ACTION_ALIASES = {
    "book": ("reserve", "reserves", "reserved", "schedule", "schedules", "scheduled"),
    "record": ("document", "documents", "documented", "log", "logs", "logged", "capture", "captures"),
    "cancel": ("cancellation", "cancellations", "cancelled", "canceled"),
    "support": ("upload", "uploads", "allow", "allows", "enable", "enables"),
}
_CHECKLIST_EXTRA_ACTIONS = {
    "allow": ("allow", "allows", "allowed", "allowing"),
    "edit": ("edit", "edits", "edited", "editing"),
    "enable": ("enable", "enables", "enabled", "enabling"),
    "include": ("include", "includes", "included", "including"),
    "manage": ("manage", "manages", "managed", "managing"),
    "provide": ("provide", "provides", "provided", "providing"),
    "search": ("search", "searches", "searched", "searching"),
    "show": ("show", "shows", "showed", "shown", "showing"),
    "support": ("support", "supports", "supported", "supporting"),
    "track": ("track", "tracks", "tracked", "tracking"),
    "view": ("view", "views", "viewed", "viewing"),
}


def _checklist_concept(token: str) -> str:
    token = token.casefold().strip("-'\"")
    if token in _CHECKLIST_CONCEPTS:
        return _CHECKLIST_CONCEPTS[token]
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("s") and len(token) > 3:
        return token[:-1]
    return token


def _checklist_terms(text: str) -> set[str]:
    return {
        concept
        for raw in re.findall(r"[a-z][a-z'-]*", text.casefold())
        if raw not in _CHECKLIST_STOP_WORDS
        for concept in (_checklist_concept(raw),)
    }


def _action_occurrences(clause: str) -> list[tuple[int, int, str, str]]:
    """Find recognized action phrases in source order, preferring long forms."""
    matches: list[tuple[int, int, str, str]] = []
    form_groups = {**_ACTION_FORMS, **_CHECKLIST_EXTRA_ACTIONS}
    for action, forms in form_groups.items():
        for form in forms:
            pattern = re.compile(
                r"(?<![a-z])" + re.escape(form) + r"(?![a-z])", re.I
            )
            for match in pattern.finditer(clause):
                # Noun forms such as "cancellation fees" are not capabilities
                # by themselves; an actual cancel verb is captured separately.
                if action == "cancel" and match.group().casefold().startswith("cancellation"):
                    continue
                preceding = clause[:match.start()].rstrip().casefold()
                if re.search(r"\bthe\s+$", preceding) and form in {"list", "view"}:
                    continue
                if form in {"upload", "uploads", "download", "downloads", "record", "records"}:
                    previous_word = re.search(r"([a-z]+)$", preceding)
                    if previous_word and previous_word.group(1) in {"file", "files", "service", "services"}:
                        continue
                matches.append((match.start(), match.end(), action, match.group()))
    matches.sort(key=lambda item: (item[0], -(item[1] - item[0]), item[2]))
    selected: list[tuple[int, int, str, str]] = []
    for candidate in matches:
        if any(candidate[0] < end and start < candidate[1] for start, end, *_ in selected):
            continue
        selected.append(candidate)
    return sorted(selected)


def _source_actor_prefix(clause: str, action_start: int) -> str:
    prefix = clause[:action_start].strip(" ,;:")
    coordinated_subject = re.search(
        r"(?:,?\s+and\s+)([^,]+?\s+(?:can|may|must|should|will|shall))\s*$",
        prefix,
        re.I,
    )
    if coordinated_subject:
        subject = re.search(
            r"(.+?)\s+(?:can|may|must|should|will|shall)$",
            coordinated_subject.group(1),
            re.I,
        )
        if subject:
            return subject.group(1).strip()
    previous_actions = _action_occurrences(prefix)
    if previous_actions and re.search(r"\b(?:and|then)\s*$", prefix, re.I):
        return _source_actor_prefix(prefix, previous_actions[-1][0])
    modal_subject = re.search(
        r"(.+?)\s+(?:can|may|must|should|will|shall|is able to)(?:\s+be)?\s*$",
        prefix,
        re.I,
    )
    if modal_subject:
        return modal_subject.group(1).strip()
    words = re.findall(r"[A-Za-z][A-Za-z'-]*", prefix)
    return words[-1] if words else ""


def _object_details(text: str) -> tuple[str, ...]:
    """Split coordinated object phrases into independently checkable facets."""
    cleaned = re.sub(r"^\s*(?:(?:and|then)\s+)?", "", text, flags=re.I).strip(" ,.;:")
    cleaned = re.sub(r"\s+(?:and|or)\s*$", "", cleaned, flags=re.I)
    if not cleaned:
        return ()
    details = tuple(
        part.strip(" ,.;:")
        for part in re.split(r"\s+(?:and|or)\s+|\s*,\s*", cleaned, flags=re.I)
        if _checklist_terms(part)
    )
    return details or (cleaned,)


def _requested_feature_checklist(session: Session) -> tuple[RequestedFeature, ...]:
    """Extract action/object items from source clauses without an LLM call.

    Unknown modal predicates are retained as unclassified source clauses so
    they remain visible to finalisation and cannot silently count as covered.
    """
    source = " ".join(filter(None, (session.requirement.text, session.requirement.context)))
    sentence_clauses = [
        clause.strip() for clause in re.split(r"(?<=[.!?;])\s+|[;]+", source)
        if clause.strip()
    ]
    clauses = [
        (part.strip(), clause)
        for clause in sentence_clauses
        if not re.match(r"\s*build\b.*\bapp\s*\.?\s*$", clause, re.I)
        for part in re.split(r",\s+but\s+", clause, flags=re.I)
        if part.strip()
    ]
    features: list[RequestedFeature] = []
    for clause, supporting_source in clauses:
        occurrences = _action_occurrences(clause)
        if not occurrences:
            if re.search(r"\bfees?\b", clause, re.I) and re.search(
                r"\bmay\s+(?:apply|be\s+charged)\b", clause, re.I
            ):
                # A modal fee clause describes a policy decision; that decision
                # is represented and validated separately from capabilities.
                continue
            if _CHECKLIST_UNKNOWN_MODAL_RE.search(clause):
                features.append(RequestedFeature(
                    id=f"F{len(features) + 1:03d}",
                    source_text=supporting_source,
                    actor="",
                    action="",
                    object=clause,
                    details=(clause,),
                    uncertain=True,
                ))
            continue

        for index, (start, end, action, form) in enumerate(occurrences):
            next_start = occurrences[index + 1][0] if index + 1 < len(occurrences) else len(clause)
            object_text = clause[end:next_start].strip()
            object_text = re.sub(
                r",?\s+and\s+[A-Za-z][A-Za-z'-]*(?:\s+[A-Za-z][A-Za-z'-]*)*"
                r"\s+(?:can|may|must|should|will|shall)\s*$",
                "",
                object_text,
                flags=re.I,
            )
            if not _checklist_terms(object_text) and index + 1 < len(occurrences):
                # Coordinated verbs often share a trailing object: "book and
                # cancel appointments". Retain that object for both actions.
                object_text = clause[occurrences[index + 1][1]:]
            details = _object_details(object_text)
            actor = _source_actor_prefix(clause, start)
            features.append(RequestedFeature(
                id=f"F{len(features) + 1:03d}",
                source_text=supporting_source,
                actor=actor,
                action=action,
                object=" and ".join(details),
                details=details,
            ))
    return tuple(features)


def _coverage_actions_in(text: str) -> set[str]:
    actions = _actions_in(text)
    lowered = text.casefold()
    for action, forms in _CHECKLIST_ACTION_ALIASES.items():
        if any(re.search(r"(?<![a-z])" + re.escape(form) + r"(?![a-z])", lowered) for form in forms):
            actions.add(action)
    for action, forms in _CHECKLIST_EXTRA_ACTIONS.items():
        if any(re.search(r"(?<![a-z])" + re.escape(form) + r"(?![a-z])", lowered) for form in forms):
            actions.add(action)
    return actions


def _feature_actor_terms(actor: str) -> set[str]:
    terms = _checklist_terms(actor)
    return terms - {"system", "app", "application", "software", "platform"}




def _criterion_relevant_to_feature(
    text: str,
    feature: RequestedFeature,
    session: Session | None = None,
) -> bool:
    normalised_source = " ".join(
        re.findall(r"[a-z0-9]+", feature.source_text.casefold())
    )
    normalised_criterion = " ".join(
        re.findall(r"[a-z0-9]+", text.casefold())
    )

    # Preserve strict matching for uncertain source features.
    if feature.uncertain:
        if normalised_source and normalised_source in normalised_criterion:
            return True

    # A resolved cancellation-fee conflict may be represented by the user's
    # explicit resolution rather than repeating the contradictory source text.
    if session is not None:
        source_text = " ".join(
            (session.requirement.text, session.requirement.context or "")
        )
        decision = session.decisions.get("cancellation_fee_policy_conflict")

        if (
            decision is not None
            and decision.status is DecisionStatus.RESOLVED_BY_USER
            and re.search(r"\bcancel\w*\b", source_text, re.I)
            and re.search(r"\bfees?\b", source_text, re.I)
            and re.search(r"\bbut\b", source_text, re.I)
            and re.search(r"\bcancel\w*\b", feature.source_text, re.I)
            and re.search(r"\bfees?\b", feature.source_text, re.I)
        ):
            resolved_answer = decision.resolved_value

            if not resolved_answer:
                turn = next(
                    (
                        item
                        for item in session.turns
                        if item.question.decision_key == decision.key
                    ),
                    None,
                )
                if turn is not None:
                    resolved_answer = (
                        turn.interpreted_statement or turn.raw_answer
                    )

            normalised_answer = " ".join(
                re.findall(
                    r"[a-z0-9]+",
                    (resolved_answer or "").casefold(),
                )
            )

            if (
                normalised_answer
                and normalised_answer in normalised_criterion
            ):
                return True

    if feature.uncertain:
        return False

    actions = _coverage_actions_in(text)
    action_covered = feature.action in actions

    if (
        feature.action == "charge"
        and _criterion_states_no_cancellation_fee(text)
    ):
        action_covered = True

    if not action_covered:
        return False

    if feature.actor:
        actor_terms = _feature_actor_terms(feature.actor)
        if actor_terms and not (actor_terms & _checklist_terms(text)):
            return False

    source_terms = _checklist_terms(feature.object)
    criterion_terms = _checklist_terms(text)

    return not source_terms or bool(source_terms & criterion_terms)




def _scenario_actions_in(text: str) -> set[str]:
    """Return operation verbs, ignoring cancellation used only as a noun."""
    actions = _actions_in(text)
    if "cancel" in actions and not re.search(r"\bcancel(?:s|led|ed|ling|ing)?\b", text, re.I):
        actions.discard("cancel")
    return actions


def _delivery_pair_matches(title: str, when: str) -> bool:
    """Allow a recipient-receives title for a source-grounded send action."""
    title_actions = _scenario_actions_in(title)
    when_actions = _scenario_actions_in(when)
    if (title_actions, when_actions) not in (({"receive"}, {"send"}), ({"send"}, {"receive"})):
        return False
    delivery_objects = ("reminder", "notification", "message", "email", "pickup instructions")
    return any(
        re.search(r"(?<![a-z])" + re.escape(noun) + r"s?(?![a-z])", title, re.I)
        and re.search(r"(?<![a-z])" + re.escape(noun) + r"s?(?![a-z])", when, re.I)
        for noun in delivery_objects
    )


_NO_FEE_OUTCOME_RE = re.compile(
    r"\bno\s+(?:cancellation\s+)?fees?\b|"
    r"\bwithout\s+(?:any\s+)?(?:cancellation\s+)?fees?\b|"
    r"\bfee[- ]free\b|"
    r"\b(?:not|never)\s+(?:be\s+)?charged\b.{0,40}\bfees?\b|"
    r"\b(?:do|does)\s+not\s+charge\b.{0,40}\bfees?\b",
    re.I,
)


def _selected_cancellation_fee_policy_is_no_fee(session: Session) -> bool:
    if not _fee_answer_selects_policy(session):
        return False
    answer = _resolved_fee_condition(session)
    return bool(answer and _NO_FEE_OUTCOME_RE.search(answer))


def _criterion_states_no_cancellation_fee(text: str) -> bool:
    return bool(
        re.search(r"\bcancel\w*\b", text, re.I)
        and re.search(r"\bfees?\b", text, re.I)
        and _NO_FEE_OUTCOME_RE.search(text)
    )


def _source_charge_actions_are_only_cancellation_fees(source: str) -> bool:
    """Limit the no-fee coverage exception to charge actions about cancellation fees."""
    clauses = [
        clause for clause in re.split(r"[.!?;]", source)
        if "charge" in _actions_in(clause)
    ]
    if not clauses:
        return False
    for clause in clauses:
        fee_mentions = list(re.finditer(r"\bfees?\b", clause, re.I))
        if not fee_mentions or any(
            not re.search(r"\bcancellation\s+$", clause[max(0, mention.start() - 32):mention.start()], re.I)
            for mention in fee_mentions
        ):
            return False
    return True


_GROOMING_ACTOR_RE = re.compile(r"\b(?:groomers?|grooming\s+staff|grooming\s+professionals)\b", re.I)
_GROOMER_RECORDING_ACTION_RE = re.compile(
    r"\b(?:record|document|log|capture|enter)(?:s|ed|ing)?\b", re.I
)
_SERVICE_PERFORMANCE_RE = re.compile(
    r"\b(?:services?\s+(?:performed|provided|completed)|"
    r"(?:performed|provided|completed)\s+(?:grooming\s+)?services?|"
    r"grooming\s+services?)\b",
    re.I,
)
_APPOINTMENT_NOTES_RE = re.compile(r"\b(?:notes?|comments?|observations?|remarks?)\b", re.I)


def _requested_recording_detail_gaps(
    source: str, criteria: tuple[AcceptanceCriterion, ...]
) -> list[str]:
    """Find omitted groomer service/note details when the source requests both."""
    source_requests_both = any(
        _GROOMING_ACTOR_RE.search(clause)
        and _GROOMER_RECORDING_ACTION_RE.search(clause)
        and _SERVICE_PERFORMANCE_RE.search(clause)
        and _APPOINTMENT_NOTES_RE.search(clause)
        for clause in re.split(r"[.!?;]", source)
    )
    if not source_requests_both:
        return []

    groomer_recording_criteria = [
        item.text for item in criteria
        if _GROOMING_ACTOR_RE.search(item.text) and _GROOMER_RECORDING_ACTION_RE.search(item.text)
    ]
    missing = []
    if not any(_SERVICE_PERFORMANCE_RE.search(text) for text in groomer_recording_criteria):
        missing.append("groomer service recording")
    if not any(_APPOINTMENT_NOTES_RE.search(text) for text in groomer_recording_criteria):
        missing.append("groomer note recording")
    return missing


def _validate_requested_feature_coverage(final_spec: FinalSpec, session: Session) -> None:
    """Require acceptance criteria to retain explicit source action families."""
    source = " ".join((session.requirement.text, session.requirement.context))
    requested = _actions_in(source)
    criteria = " ".join(item.text for item in final_spec.acceptance_criteria)
    missing = requested - _actions_in(criteria)
    recording_detail_gaps = _requested_recording_detail_gaps(
        source, final_spec.acceptance_criteria
    )
    if "record" in missing and not recording_detail_gaps and any(
        _GROOMING_ACTOR_RE.search(item.text)
        and _GROOMER_RECORDING_ACTION_RE.search(item.text)
        for item in final_spec.acceptance_criteria
    ):
        missing.remove("record")
    fee_key = "cancellation_fee_condition"
    if (
        "charge" in missing
        and _selected_cancellation_fee_policy_is_no_fee(session)
        and _source_charge_actions_are_only_cancellation_fees(source)
        and any(
            (not item.decision_keys or fee_key in item.decision_keys)
            and _criterion_states_no_cancellation_fee(item.text)
            for item in final_spec.acceptance_criteria
        )
    ):
        missing.remove("charge")
    if missing:
        raise ValueError(
            "acceptance criteria omit explicitly requested behavior: "
            + ", ".join(sorted(missing))
        )
    if recording_detail_gaps:
        raise ValueError(
            "acceptance criteria omit explicitly requested behavior: "
            + ", ".join(recording_detail_gaps)
        )


def _validate_checklist_coverage(
    proposal: FinalSpecProposal,
    session: Session,
    features: tuple[RequestedFeature, ...],
) -> None:
    """Validate proposal-only feature references against criterion wording."""
    if not features:
        return

    by_id = {feature.id: feature for feature in features}
    mapped: dict[str, list[str]] = {feature.id: [] for feature in features}

    for criterion in proposal.acceptance_criteria:
        declared_ids = set(criterion.feature_ids)
        unknown = declared_ids - by_id.keys()
        if unknown:
            raise ValueError(
                f"acceptance criterion {criterion.id} references unknown feature IDs: "
                + ", ".join(sorted(unknown))
            )

        if declared_ids:
            for feature_id in declared_ids:
                feature = by_id[feature_id]
                if not _criterion_relevant_to_feature(criterion.text, feature, session):
                    raise ValueError(
                        f"acceptance criterion {criterion.id} has misleading feature ID "
                        f"{feature_id}: its text does not cover the requested behavior"
                    )
                mapped[feature_id].append(criterion.text)
        else:
            # Backward-compatible proposals without IDs are mapped from their
            # wording; IDs never stand in for semantic coverage.
            for feature in features:
                if _criterion_relevant_to_feature(criterion.text, feature, session):
                    mapped[feature.id].append(criterion.text)

    source = " ".join(
        (session.requirement.text, session.requirement.context or "")
    )
    no_fee_is_scoped = (
        _selected_cancellation_fee_policy_is_no_fee(session)
        and _source_charge_actions_are_only_cancellation_fees(source)
    )
    cancellation_conflict = explicit_cancellation_fee_conflict([source])
    cancellation_decision = session.decisions.get(
        "cancellation_fee_policy_conflict"
    )
    resolved_cancellation_conflict = (
        cancellation_conflict is not None
        and cancellation_decision is not None
        and cancellation_decision.status is DecisionStatus.RESOLVED_BY_USER
    )

    resolved_answer = None
    if resolved_cancellation_conflict:
        resolved_answer = cancellation_decision.resolved_value
        if not resolved_answer:
            matching_turn = next(
                (
                    turn
                    for turn in session.turns
                    if turn.question.decision_key == cancellation_decision.key
                ),
                None,
            )
            if matching_turn is not None:
                resolved_answer = (
                    matching_turn.interpreted_statement or matching_turn.raw_answer
                )

    normalise = lambda value: " ".join(
        re.findall(r"[a-z0-9]+", value.casefold())
    )
    normalised_answer = normalise(resolved_answer or "")

    for feature in features:
        texts = mapped[feature.id]
        if not texts:
            raise ValueError(
                f"acceptance criteria omit requested feature {feature.id}: "
                f"{feature.source_text}"
            )
        if feature.uncertain:
            # Unclassified source clauses must be retained verbatim.
            continue

        combined = " ".join(texts)
        feature_is_resolved_cancellation_conflict = (
            resolved_cancellation_conflict
            and bool(normalised_answer)
            and normalised_answer in normalise(combined)
            and re.search(r"\bcancel\w*\b", feature.source_text, re.I)
            and re.search(r"\bfees?\b", feature.source_text, re.I)
        )

        if (
            feature.action == "charge"
            and no_fee_is_scoped
            and any(_criterion_states_no_cancellation_fee(text) for text in texts)
        ):
            # This exception covers only the source's cancellation-fee item;
            # the legacy validator continues to guard unrelated fee actions.
            continue

        if feature.action not in _coverage_actions_in(combined):
            raise ValueError(
                f"acceptance criteria do not state action {feature.action!r} "
                f"for requested feature {feature.id}"
            )

        # A resolved answer replaces the contradictory source policy. In this
        # one case, requiring the old actor/object wording would reject the
        # very answer that resolves the conflict. Other feature checks remain
        # unchanged and strict.
        if feature_is_resolved_cancellation_conflict:
            continue

        actor_terms = _feature_actor_terms(feature.actor)
        if actor_terms and not (actor_terms & _checklist_terms(combined)):
            raise ValueError(
                f"acceptance criteria omit the requested actor for feature {feature.id}"
            )

        combined_terms = _checklist_terms(combined)
        missing_details = []

        for detail in feature.details:
            detail_terms = _checklist_terms(detail)
            if detail_terms <= combined_terms:
                continue

            # "appointment notes" is valid coverage of
            # "notes for each appointment". Only ignore "each"
            # for this specific appointment-note detail.
            is_appointment_notes_paraphrase = (
                "each" in detail_terms
                and "note" in detail_terms
                and "appointment" in detail_terms
                and detail_terms - {"each"} <= combined_terms
            )
            if not is_appointment_notes_paraphrase:
                missing_details.append(detail)

        if missing_details:
            raise ValueError(
                f"acceptance criteria omit requested details for feature {feature.id}: "
                + "; ".join(missing_details)
            )


def _validate_action_traceability(final_spec: FinalSpec, session: Session) -> None:
    """Reject listed actions in criteria/scenarios that have no source action."""
    evidence = _source_evidence_text(session)
    supported = _actions_in(evidence)
    entries = [item.text for item in final_spec.acceptance_criteria]
    entries.extend(" ".join((s.title, s.given, s.when, s.then)) for s in final_spec.scenarios)
    introduced = set().union(*(_actions_in(entry) for entry in entries)) - supported
    # A recipient receiving a source-grounded reminder/message is the other
    # side of the same delivery event. Keep this exception limited to explicit
    # delivery nouns present in both the source and the individual output item.
    if "receive" in introduced and "send" in supported:
        delivery_objects = ("reminder", "notification", "message", "email", "pickup instructions")
        if any(
            re.search(r"(?<![a-z])" + re.escape(noun) + r"s?(?![a-z])", evidence, re.I)
            and any(
                "receive" in _actions_in(entry)
                and re.search(r"(?<![a-z])" + re.escape(noun) + r"s?(?![a-z])", entry, re.I)
                for entry in entries
            )
            for noun in delivery_objects
        ):
            introduced.remove("receive")
    if introduced:
        raise ValueError(
            "acceptance criteria or scenarios introduce behavior not traceable to source: "
            + ", ".join(sorted(introduced))
        )


_UNSUPPORTED_DETAIL_TERMS = (
    ("button", "buttons"), ("click", "clicks", "clicked"),
    ("dropdown", "dropdowns"), ("modal", "modals"),
    ("form", "forms"), ("screen", "screens"),
    ("push", "push notification", "push notifications"),
    ("sms", "text message", "text messages"), ("email", "emails"),
    ("confirmation message", "confirmation messages", "email confirmation", "email confirmations",
     "booking confirmation", "booking confirmations", "cancellation confirmation", "cancellation confirmations",
     "confirms the booking", "confirm the booking", "confirms the cancellation", "confirm the cancellation"),
    ("phone", "phone number", "phone numbers"),
    ("calendar", "calendars", "calendar integration", "calendar sync", "calendar synchronization"),
    ("password", "passcode"),
    ("fee calculation", "calculate the fee", "calculates the fee", "percentage fee"),
)


def _validate_unsupported_details(final_spec: FinalSpec, session: Session) -> None:
    """Reject known implementation/detail claims absent from source evidence."""
    evidence = _source_evidence_text(session)
    output = " ".join([
        final_spec.requirement_statement,
        *(item.text for item in final_spec.acceptance_criteria),
        *(" ".join((s.title, s.given, s.when, s.then)) for s in final_spec.scenarios),
    ])
    unsupported = find_ungrounded_terms(output, IMPLEMENTATION_TERMS, evidence)
    unsupported.extend(find_ungrounded_terms(output, ROLE_TERMS, evidence))
    for group in _UNSUPPORTED_DETAIL_TERMS:
        if any(re.search(r"(?<![a-z])" + re.escape(term) + r"(?![a-z])", output, re.I) for term in group) and not any(
            re.search(r"(?<![a-z])" + re.escape(term) + r"(?![a-z])", evidence, re.I) for term in group
        ):
            unsupported.append(group[0])
    # A channel mentioned for an unrelated workflow (for example, pickup
    # instructions by email) does not ground that channel for reminders.
    communication_types = (
        r"reminders?", r"notifications?", r"confirmations?", r"messages?",
        r"alerts?", r"pickup instructions",
    )
    channels = ("email", "emails", "sms", "text messages?", "phone(?: numbers?)?")
    channel_pattern = re.compile(r"\b(?:" + "|".join(channels) + r")\b", re.I)
    source_sentences = re.split(r"[.!?;]", evidence)
    output_sentences = re.split(r"[.!?;]", output)
    for sentence in output_sentences:
        output_channels = channel_pattern.findall(sentence)
        output_types = [
            kind for kind, expression in enumerate(communication_types)
            if re.search(r"\b(?:" + expression + r")\b", sentence, re.I)
        ]
        for channel in output_channels:
            if output_types and not any(
                re.search(r"\b(?:" + communication_types[kind] + r")\b", source_sentence, re.I)
                and channel_pattern.search(source_sentence)
                for kind in output_types
                for source_sentence in source_sentences
            ):
                unsupported.append("notification channel")
    for actor in _ACTOR_TERMS:
        if re.search(rf"\b{actor}s?\b", output, re.I) and not re.search(rf"\b{actor}s?\b", evidence, re.I):
            unsupported.append(actor)
    if unsupported:
        raise ValueError("final specification contains unsupported implementation details or roles: " + ", ".join(sorted(set(unsupported))))


_ACTOR_TERMS = (
    "student", "staff", "guardian", "parent", "volunteer", "coordinator",
    "patient", "employee", "manager", "customer", "teacher",
)


def _actor_action_pairs(text: str) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    for actor in _ACTOR_TERMS:
        for match in re.finditer(rf"\b{actor}s?\b([^.;:!?]{{0,100}})", text, re.I):
            following = match.group(1)
            for action, forms in _ACTION_FORMS.items():
                if any(re.search(r"(?<![a-z])" + re.escape(form) + r"(?![a-z])", following, re.I) for form in forms):
                    pairs.add((actor, action))
    return pairs


def _validate_actor_responsibilities(final_spec: FinalSpec, session: Session) -> None:
    """Reject a listed actor being assigned a listed action absent from sources."""
    evidence = _source_evidence_text(session)
    final_text = " ".join([
        *(item.text for item in final_spec.acceptance_criteria),
        *(" ".join((s.title, s.given, s.when, s.then)) for s in final_spec.scenarios),
    ])
    source_pairs = _actor_action_pairs(evidence)
    # Only compare actors explicitly present in source, and only actions that
    # the source itself assigns somewhere; ordinary inferred end-user actions
    # and unrelated vocabulary are outside this narrow ownership check.
    source_actors = {actor for actor, _action in source_pairs}
    source_actions = _actions_in(evidence)
    output_pairs = _actor_action_pairs(final_text)
    invented = {
        pair for pair in output_pairs
        if pair[0] in source_actors and pair[1] in source_actions and pair not in source_pairs
    }
    if invented:
        rendered = ", ".join(f"{actor}:{action}" for actor, action in sorted(invented))
        raise ValueError("final specification changes actor responsibilities: " + rendered)


def _validate_conflicting_cancellation_policy(final_spec: FinalSpec, session: Session) -> None:
    """Do not turn explicitly conflicting cancellation rules into settled facts."""
    sources = [session.requirement.text, session.requirement.context]
    conflict = explicit_cancellation_fee_conflict(sources)
    if not conflict:
        return
    entries = [item.text for item in final_spec.acceptance_criteria]
    entries.extend(" ".join((s.title, s.given, s.when, s.then)) for s in final_spec.scenarios)
    fee_claim = re.compile(r"\b(?:fees?|fee[- ]free|without\s+(?:a\s+)?fees?)\b", re.I)
    fee_entries = [
        entry for entry in entries
        if fee_claim.search(entry)
        and not any(marker in entry.casefold() for marker in _UNSPECIFIED_MARKERS)
    ]
    if not fee_entries:
        return

    # A policy conflict may be settled only by a recorded user answer to its
    # own decision. The final specification must preserve that answer and may
    # not also state the opposing source policy as settled.
    resolved_answers: list[str] = []
    for decision in session.decisions.values():
        identity = f"{decision.key} {decision.summary} {decision.anchor}".casefold()
        if (
            decision.status is DecisionStatus.RESOLVED_BY_USER
            and "cancellation" in identity
            and ("fee" in identity or "policy" in identity or "conflict" in identity)
        ):
            turn = next(
                (item for item in session.turns if item.question.decision_key == decision.key),
                None,
            )
            if turn is not None:
                resolved_answers.append(decision.resolved_value or turn.raw_answer)

    final_text = " ".join(entries).casefold()
    normalised_final = " ".join(re.sub(r"[^\w\s]", " ", final_text).split())
    resolved_answer = next(
        (
            answer for answer in resolved_answers
            if " ".join(re.sub(r"[^\w\s]", " ", answer.casefold()).split()) in normalised_final
        ),
        None,
    )
    if resolved_answer is not None:
        def policy_claims(text: str) -> set[tuple[str, str]]:
            """Extract only explicit fee polarity and a small set of stated scopes."""
            claims: set[tuple[str, str]] = set()
            lowered = text.casefold()
            if re.search(r"\b(?:before|until|up\s+to)\b.{0,200}\bpickup\b", lowered):
                entry_scope = "before_pickup"
            elif re.search(r"\bafter\b.{0,100}\bpickup\b", lowered):
                entry_scope = "after_pickup"
            elif re.search(r"\bwithin\b.{0,100}\b(?:hours?|days?)\b", lowered):
                entry_scope = "within_window"
            elif re.search(r"\b(?:re\s*schedule|reschedul\w*)\b", lowered):
                entry_scope = "rescheduled"
            elif re.search(r"\b(?:all|every|any)\s+cancellations?\b", lowered):
                entry_scope = "all_cancellations"
            else:
                entry_scope = "unspecified_scope"
            clauses = re.split(r"[.;!?]", text.casefold())
            for clause in clauses:
                if not re.search(r"\bfees?\b", clause):
                    continue
                if re.search(
                    r"\b(?:fee[- ]free|without\s+(?:a\s+)?fee|no\s+(?:cancellation\s+)?fees?|"
                    r"does\s+not\s+incur\s+(?:a\s+)?(?:cancellation\s+)?fee|"
                    r"is\s+not\s+charged\s+(?:a\s+)?fee|not\s+charged\s+(?:a\s+)?fee)\b",
                    clause,
                ):
                    polarity = "no_fee"
                elif re.search(
                    r"\b(?:fees?\s+(?:apply|are\s+charged)|(?:a\s+)?fee\s+(?:applies|is\s+charged)|"
                    r"(?:incurs?|charged|charge)\s+(?:a\s+)?(?:cancellation\s+)?fee|"
                    r"applies?\s+(?:a\s+)?cancellation\s+fee)\b",
                    clause,
                ):
                    polarity = "fee"
                else:
                    continue

                if re.search(r"\b(?:before|until|up\s+to)\b.{0,200}\bpickup\b", clause):
                    scope = "before_pickup"
                elif re.search(r"\bafter\b.{0,30}\bpickup\b", clause):
                    scope = "after_pickup"
                elif re.search(r"\bwithin\b.{0,35}\b(?:hours?|days?)\b", clause):
                    scope = "within_window"
                elif re.search(r"\b(?:re\s*schedule|reschedul\w*)\b", clause):
                    scope = "rescheduled"
                elif re.search(r"\b(?:all|every|any)\s+cancellations?\b", clause):
                    scope = "all_cancellations"
                else:
                    scope = entry_scope
                claims.add((polarity, scope))
            return claims

        answer_claims = policy_claims(" ".join(resolved_answers))
        output_claims = set().union(*(policy_claims(entry) for entry in fee_entries))
        if not answer_claims or not output_claims.issubset(answer_claims):
            raise ValueError("conflicting cancellation fee rules cannot be presented as settled behavior")
        for entry in fee_entries:
            if not policy_claims(entry).issubset(answer_claims):
                raise ValueError("conflicting cancellation fee rules cannot be presented as settled behavior")
        return

    raise ValueError("conflicting cancellation fee rules cannot be presented as settled behavior")


_COMPLETED_EVENT_RE = re.compile(
    r"\b(?:has|have|had|was|were)\s+(?:already\s+)?(?:been\s+)?"
    r"(?:created|submitted|included|exported|viewed|approved|sent|recorded|deleted|cancelled|canceled)\b",
    re.I,
)

_COMPLETED_BOOKING_RE = re.compile(
    r"\b(?:(?:has|have|had|is|was|were)\s+(?:already\s+)?|already\s+)booked\b",
    re.I,
)
_COMPLETED_CANCELLATION_RE = re.compile(
    r"\b(?:(?:has|have|had|is|was|were)\s+(?:already\s+)?|already\s+)cancel(?:led|ed)\b",
    re.I,
)
_COMPLETED_CHARGE_RE = re.compile(
    r"\b(?:(?:has|have|had|is|was|were)\s+(?:already\s+)?|already\s+)charg(?:ed|e[sd])\b",
    re.I,
)


def _validate_scenario_preconditions(final_spec: FinalSpec) -> None:
    """Keep the title, precondition, and action aligned around one event."""
    for scenario in final_spec.scenarios:
        title_actions = _scenario_actions_in(scenario.title)
        when_actions = _scenario_actions_in(scenario.when)
        then_actions = _scenario_actions_in(scenario.then)
        effect_trigger_pair = (
            "lock" in title_actions
            and "sign_in" in when_actions
            and "sign_in" in then_actions
        )
        if (
            title_actions
            and not title_actions.intersection(when_actions)
            and not _delivery_pair_matches(scenario.title, scenario.when)
            and not effect_trigger_pair
        ):
            raise ValueError(
                f"verification scenario {scenario.id} title action is inconsistent with its When step"
            )
        completed_actions = {
            action
            for action, pattern in (
                ("book", _COMPLETED_BOOKING_RE),
                ("cancel", _COMPLETED_CANCELLATION_RE),
                ("charge", _COMPLETED_CHARGE_RE),
            )
            if pattern.search(scenario.given)
        }
        repeated_actions = completed_actions & (when_actions | title_actions)
        if repeated_actions:
            raise ValueError(
                f"verification scenario {scenario.id} Given clause already contains the action under test: "
                + ", ".join(sorted(repeated_actions))
            )
        if _COMPLETED_EVENT_RE.search(scenario.given):
            raise ValueError(
                f"verification scenario {scenario.id} Given clause starts after a completed event"
            )


_DEFINITE_FEE_CLAIM_RE = re.compile(
    r"\b(?:fee[- ]free|no\s+(?:cancellation\s+)?fees?|"
    r"without\s+(?:a\s+)?(?:cancellation\s+)?fees?|"
    r"fees?\s+(?:apply|applies|are\s+charged|will\s+apply|will\s+be\s+charged)|"
    r"(?:a\s+)?(?:cancellation\s+)?fees?\s+(?:applies|is\s+(?:charged|applied|incurred)|"
    r"will\s+(?:apply|be\s+(?:charged|applied|incurred))|(?:has|have|was|were)\s+"
    r"(?:been\s+)?(?:charged|applied|incurred))|"
    r"(?:apply|applies|applied|impose|imposes|imposed|charge|charges|charged|incur|incurs|incurred)\s+"
    r"(?:a\s+)?(?:cancellation\s+)?fees?)\b",
    re.I,
)
_MODAL_FEE_CLAIM_RE = re.compile(
    r"\b(?:may|might|could)\s+(?:not\s+)?(?:charge|apply|impose|be\s+charged|be\s+applied)\b|"
    r"\bfees?\s+(?:may|might|could)\s+(?:be\s+)?(?:applied|charged|incurred|apply)\b",
    re.I,
)
_UNSPECIFIED_FEE_ANSWER_RE = re.compile(
    r"\b(?:unspecified|unresolved|undecided|not\s+specified|not\s+decided|not\s+defined|"
    r"not\s+determined|not\s+sure|do\s+not\s+know|don't\s+know|leave\s+open|keep\s+open)\b",
    re.I,
)
_AMBIGUOUS_FEE_ANSWER_RE = re.compile(r"\b(?:maybe|perhaps|possibly|might|could)\b", re.I)
_UNSET_FEE_QUESTION_RE = re.compile(
    r"\bwhether\b.{0,100}\b(?:fee|fees|cancellation\s+fee)\b.{0,100}"
    r"\b(?:unspecified|unresolved|undecided|not\s+specified|not\s+determined)\b",
    re.I,
)


def _has_definite_fee_claim(text: str) -> bool:
    """Find a settled fee assertion while allowing modal possibility wording."""
    return any(
        _DEFINITE_FEE_CLAIM_RE.search(clause)
        and not _MODAL_FEE_CLAIM_RE.search(clause)
        and not _UNSET_FEE_QUESTION_RE.search(clause)
        for clause in re.split(r"[.;!?]", text)
    )


def _resolved_fee_condition(session: Session) -> str | None:
    decision = session.decisions.get("cancellation_fee_condition")
    if decision is None or decision.status is not DecisionStatus.RESOLVED_BY_USER:
        return None
    if decision.resolved_value:
        return decision.resolved_value
    turn = next((item for item in session.turns if item.question.decision_key == decision.key), None)
    if turn is None:
        return None
    outcome = next((item for item in decision.outcomes if item.id == decision.chosen_outcome_id), None)
    return outcome.effect_in_scenario if outcome else turn.raw_answer


def _fee_answer_selects_policy(session: Session) -> bool:
    """Whether the user actually selected a fee outcome or supplied its condition."""
    decision = session.decisions.get("cancellation_fee_condition")
    if decision is None or decision.status is not DecisionStatus.RESOLVED_BY_USER:
        return False
    if decision.chosen_outcome_id:
        return True

    answer = _resolved_fee_condition(session)
    if (
        not answer
        or _UNSPECIFIED_FEE_ANSWER_RE.search(answer)
        or _AMBIGUOUS_FEE_ANSWER_RE.search(answer)
        or _MODAL_FEE_CLAIM_RE.search(answer)
    ):
        return False

    # A free-text answer can define the condition without repeating the fee
    # outcome (for example, "only when cancelled within 12 hours").
    condition = re.search(r"\b(?:only|if|when|unless|within|before|after)\b", answer, re.I)
    if condition:
        remainder = answer[condition.end():]
        return bool(re.search(r"\b(?:cancel\w*|appointment|visit|booking|hours?|days?|minutes?|date|time)\b", remainder, re.I))
    return _has_definite_fee_claim(answer)


def _validate_resolved_fee_condition(final_spec: FinalSpec, session: Session) -> None:
    answer = _resolved_fee_condition(session)
    if answer is None:
        return
    normalise = lambda value: " ".join(re.sub(r"[^\w\s]", " ", value.casefold()).split())
    expected = normalise(answer)
    if not any(expected in normalise(item.text) for item in final_spec.acceptance_criteria):
        if (
            _selected_cancellation_fee_policy_is_no_fee(session)
            and any(
                _criterion_states_no_cancellation_fee(item.text)
                for item in final_spec.acceptance_criteria
            )
        ):
            return
        raise ValueError("acceptance criteria omit the recorded cancellation-fee condition")


def _source_has_grounded_fee_policy(session: Session) -> bool:
    if _fee_answer_selects_policy(session):
        return True
    source = " ".join((session.requirement.text, session.requirement.context or ""))
    for clause in re.split(r"[.;!?]", source):
        if not re.search(r"\bcancel\w*\b", clause, re.I) or not re.search(r"\bfees?\b", clause, re.I):
            continue
        has_condition = bool(re.search(r"\b(?:only|when|if|unless|within|before|after)\b", clause, re.I))
        definitive = _has_definite_fee_claim(clause)
        modal_possibility = bool(_MODAL_FEE_CLAIM_RE.search(clause))
        if has_condition or (definitive and not modal_possibility):
            return True
    return False


def _validate_fee_claim_grounding(final_spec: FinalSpec, session: Session) -> None:
    entries = [item.text for item in final_spec.acceptance_criteria]
    entries.extend(" ".join((item.title, item.given, item.when, item.then)) for item in final_spec.scenarios)
    definite_claims = [entry for entry in entries if _has_definite_fee_claim(entry)]
    fee_decision = session.decisions.get("cancellation_fee_condition")
    fee_answer_is_open = (
        fee_decision is not None
        and fee_decision.status is DecisionStatus.RESOLVED_BY_USER
        and not _fee_answer_selects_policy(session)
    )
    if (
        definite_claims
        and fee_decision is not None
        and (
            fee_decision.status in (DecisionStatus.CANDIDATE, DecisionStatus.UNRESOLVED)
            or fee_answer_is_open
        )
    ):
        raise ValueError(
            "final specification asserts a definite cancellation-fee outcome while its condition is unresolved"
        )
    if definite_claims and not _source_has_grounded_fee_policy(session):
        raise ValueError("final specification asserts a cancellation-fee outcome without a grounded policy")


def run_finalisation(
    llm: BaseLLMClient,
    session: Session,
) -> Session:
    """Generate and validate the final specification for a finalising session."""
    if session.phase is not Phase.FINALISING:
        raise ValueError(
            "finalisation needs phase FINALISING, "
            f"session is {session.phase.value}"
        )

    if session.stop_reason is None:
        raise ValueError("finalisation requires a stop reason")

    if session.stop_reason is StopReason.NO_UNRESOLVED:
        open_decisions = [
            decision.key
            for decision in session.decisions.values()
            if decision.status in (
                DecisionStatus.CANDIDATE,
                DecisionStatus.UNRESOLVED,
            )
        ]
        if open_decisions:
            raise ValueError(
                "cannot finalise with open decisions: "
                + ", ".join(open_decisions)
            )

    requested_features = _requested_feature_checklist(session)
    proposal = llm.generate_structured(
        system=SYSTEM_PROMPT,
        user=_session_context(session, requested_features),
        schema=FinalSpecProposal,
    )

    # Construct the strict state model before changing the session.
    final_spec = FinalSpec(
        requirement_statement=proposal.requirement_statement,
        acceptance_criteria=tuple(
            AcceptanceCriterion(
                id=item.id,
                text=item.text,
                decision_keys=item.decision_keys,
            )
            for item in proposal.acceptance_criteria
        ),
        scenarios=tuple(proposal.scenarios),
    )

    _validate_decision_references(final_spec, session)
    _validate_unresolved_decisions(final_spec, session)
    _validate_numeric_grounding(final_spec, session)
    _validate_resolved_numeric_values_in_acceptance_criteria(final_spec, session)
    _validate_requested_feature_coverage(final_spec, session)
    _validate_unsupported_details(final_spec, session)
    _validate_conflicting_cancellation_policy(final_spec, session)
    _validate_action_traceability(final_spec, session)
    _validate_actor_responsibilities(final_spec, session)
    _validate_scenario_preconditions(final_spec)
    _validate_fee_claim_grounding(final_spec, session)
    _validate_resolved_fee_condition(final_spec, session)
    _validate_checklist_coverage(proposal, session, requested_features)

    return session.with_changes(
        phase=Phase.COMPLETE,
        final_spec=final_spec,
    )
