"""
app/validators.py -- the deterministic gates between "the LLM proposed it"
and "Python accepts it".
Nothing here calls an LLM. Every function is pure (same input, same output),
which is why this file can be tested exhaustively and why it carries most of
the project's reliability claims:
  * quote check      -- evidence must appear VERBATIM in the named source
                        (kills fabricated evidence; anchors "already resolved")
  * number guard     -- a number may only appear in user-facing text if the
                        requirement or the user supplied it (kills "5 minutes")
  * term filters     -- implementation terms (PostgreSQL, table, API, ...) and
                        roles (admin, manager, ...) must be grounded in the
                        requirement, or the candidate is rejected
  * key identity     -- stable keys + near-duplicate detection, so a decision
                        is never re-discovered under a new name and re-asked
  * conversions      -- CandidateProposal -> Decision (or RejectedCandidate
                        with reasons), EvidenceClaim -> verified Evidence
Design choices worth defending in a viva
----------------------------------------
* The vocabularies below are a deliberately CONSERVATIVE backstop. A term that
  also has everyday meanings (queue, library, server, flag, owner) is left out:
  falsely rejecting a legitimate candidate costs more than letting an odd one
  through to the (LLM-based) impact check.
* A term that appears in the requirement itself is always allowed. "Users can
  book a table" legitimately talks about tables.
* Number words: "one" is ignored on purpose ("one of the users" is not a
  quantity), so an invented "one hour" is not caught. Precision over recall.
"""
from __future__ import annotations
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pydantic import ValidationError
from app.schemas import (
    KEY_PATTERN,
    MAX_CANDIDATES_PER_PASS,
    CandidateProposal,
    Decision,
    DecisionStatus,
    DecisionType,
    Evidence,
    EvidenceClaim,
    EvidenceSource,
    EvidenceVerdict,
    Layer,
    Outcome,
    OutcomeProposal,
    RejectedCandidate,
    RequirementInput,
    normalise_text,
)
MAX_CANDIDATES = MAX_CANDIDATES_PER_PASS
DUPLICATE_KEY_SIMILARITY = 0.6
MIN_QUOTE_CHARS = 3
# ---------------------------------------------------------------------------
# Vocabularies (each inner tuple is a group of synonyms)
# ---------------------------------------------------------------------------
IMPLEMENTATION_TERMS: tuple[tuple[str, ...], ...] = (
    ("database",),
    ("db",),
    ("sql",),
    ("nosql",),
    ("postgres", "postgresql"),
    ("mysql",),
    ("sqlite",),
    ("mongodb", "mongo"),
    ("redis",),
    ("orm",),
    ("table",),
    ("column",),
    ("schema",),
    ("primary key", "foreign key"),
    ("api", "apis"),
    ("endpoint",),
    ("graphql",),
    ("json",),
    ("cache", "caching"),
    ("kafka",),
    ("docker",),
    ("kubernetes", "k8s"),
    ("microservice",),
    ("framework",),
    ("backend", "frontend"),
    ("cron", "cron job"),
    ("regex",),
    ("boolean",),
    ("hash", "hashing", "bcrypt"),
    ("jwt",),
    ("aws", "s3"),
    ("sdk",),
)
ROLE_TERMS: tuple[tuple[str, ...], ...] = (
    ("admin", "administrator"),
    ("moderator", "mod"),
    ("manager",),
    ("supervisor",),
    ("superuser", "super user", "super admin"),
    ("staff",),
    ("hr", "human resources"),
    ("team lead",),
    ("support agent", "customer support", "support staff"),
    ("guest", "visitor", "anonymous user"),
)
_NUMBER_WORDS: dict[str, int] = {
    "zero": 0, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "dozen": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
    "hundred": 100, "thousand": 1000, "million": 1_000_000,
}  # "one" is intentionally absent: it is usually a pronoun.
_DIGITS = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")
_WORDS = re.compile(r"(?<![a-z])(" + "|".join(_NUMBER_WORDS) + r")(?![a-z])", re.IGNORECASE)
# ---------------------------------------------------------------------------
# Keys
# ---------------------------------------------------------------------------
_KEY_STOPWORDS = frozenset({"a", "an", "the", "of", "for", "to", "in", "on", "and", "or"})
def normalise_key(raw: str) -> str:
    """'Post Deletion Semantics!' -> 'post_deletion_semantics'."""
    key = re.sub(r"[^a-z0-9]+", "_", raw.strip().lower()).strip("_")
    if len(key) > 60:
        key = key[:60].rsplit("_", 1)[0] if "_" in key[:60] else key[:60]
    return key.strip("_")
def _key_tokens(key: str) -> frozenset[str]:
    tokens = set()
    for part in key.split("_"):
        if not part or part in _KEY_STOPWORDS:
            continue
        tokens.add(part[:-1] if len(part) > 3 and part.endswith("s") else part)
    return frozenset(tokens)
def find_duplicate_key(key: str, existing_keys: Iterable[str]) -> str | None:
    """Return an existing key that is the same decision under another name
    (identical, or sharing >= 60% of word tokens), else None."""
    mine = _key_tokens(key)
    for other in existing_keys:
        if other == key:
            return other
        theirs = _key_tokens(other)
        union = mine | theirs
        if union and len(mine & theirs) / len(union) >= DUPLICATE_KEY_SIMILARITY:
            return other
    return None
# ---------------------------------------------------------------------------
# Term filters
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def _term_pattern(term: str) -> re.Pattern[str]:
    body = r"[\s_-]+".join(re.escape(part) for part in term.split())
    plural = "" if len(term) <= 3 else "(?:s|es)?"
    return re.compile(rf"(?<![a-z0-9]){body}{plural}(?![a-z0-9])", re.IGNORECASE)
def _group_hit(text: str, group: tuple[str, ...]) -> str | None:
    for term in group:
        match = _term_pattern(term).search(text)
        if match:
            return match.group(0).lower()
    return None
def find_ungrounded_terms(
    text: str,
    vocabulary: Sequence[tuple[str, ...]],
    grounding_text: str = "",
) -> list[str]:
    """Terms from `vocabulary` that appear in `text` but whose synonym group
    does NOT appear in `grounding_text` (the requirement + context)."""
    hits = []
    for group in vocabulary:
        found = _group_hit(text, group)
        if found and not _group_hit(grounding_text, group):
            hits.append(found)
    return hits
# ---------------------------------------------------------------------------
# Number guard
# ---------------------------------------------------------------------------
def _canonical_number(token: str) -> str:
    token = token.replace(",", "")
    value = float(token) if "." in token else int(token)
    return str(int(value)) if float(value).is_integer() else str(value)
def extract_numbers(text: str) -> set[str]:
    """Canonical numbers in `text`, digits and number words alike
    ('10', '10.0' and 'ten' all become '10')."""
    numbers = {_canonical_number(m.group(0)) for m in _DIGITS.finditer(text)}
    numbers |= {str(_NUMBER_WORDS[m.group(1).lower()]) for m in _WORDS.finditer(text)}
    return numbers
def find_ungrounded_numbers(text: str, *sources: str) -> list[str]:
    """Numbers in `text` that appear in none of `sources`. Used on every
    piece of user-facing text: a number is allowed only if the requirement,
    context, or the user supplied it."""
    allowed: set[str] = set()
    for source in sources:
        allowed |= extract_numbers(source)
    return sorted(extract_numbers(text) - allowed, key=lambda n: float(n))

def _value_parameter_already_specified(
    parameter_name: str,
    parameter_unit: str,
    sources: Sequence[str],
) -> bool:
    """Conservatively detect a quantity already specified for this parameter."""
    parameter_terms = {
        word.lower()
        for word in re.findall(r"[a-z]+", f"{parameter_name} {parameter_unit}")
        if len(word) > 2
    }
    if not parameter_terms:
        return False

    for source in sources:
        matches = list(_DIGITS.finditer(source)) + list(_WORDS.finditer(source))
        for match in matches:
            start = max(0, match.start() - 25)
            end = min(len(source), match.end() + 35)
            nearby_terms = set(re.findall(r"[a-z]+", source[start:end].lower()))
            if parameter_terms & nearby_terms:
                return True
    return False


# ---------------------------------------------------------------------------
# Quote verification
# ---------------------------------------------------------------------------
_WRAP_CHARS = " \t\r\n\"'`\u201c\u201d\u2018\u2019.,;:!?"
def locate_quote(quote: str, source: str) -> tuple[str, int, int] | None:
    """Find `quote` inside `source`. Returns (verbatim_text_from_source, start, end)
    or None. Whitespace is normalised and case is ignored, but the returned text
    is always the source's own wording. Offsets index into normalise_text(source)."""
    cleaned = normalise_text(quote.strip(_WRAP_CHARS))
    haystack = normalise_text(source)
    if len(cleaned) < MIN_QUOTE_CHARS or not re.search(r"[A-Za-z0-9]", cleaned):
        return None
    index = haystack.find(cleaned)
    if index == -1 and len(haystack.lower()) == len(haystack) and len(cleaned.lower()) == len(cleaned):
        index = haystack.lower().find(cleaned.lower())
    if index == -1:
        return None
    end = index + len(cleaned)
    return haystack[index:end], index, end


def explicit_cancellation_fee_conflict(
    sources: Sequence[str],
) -> tuple[str, str] | None:
    """Return exact clauses when a fee-free boundary conflicts with fees on all cancellations.

    The deliberately narrow pair avoids inferring a contradiction from an
    unspecified cancellation policy.
    """
    fee_free = re.compile(
        r"\b(?:cancel\w*|cancellation\w*)\b[^.]{0,100}"
        r"\b(?:without\s+(?:a\s+)?fee|fee[- ]free)\b[^.]{0,80}"
        r"\b(?:up\s+to|until|before)\s+[^.]{1,40}",
        re.IGNORECASE,
    )
    all_fee = re.compile(
        r"\b(?:cancellation\s+)?fees?\s+(?:apply|are\s+charged|will\s+be\s+charged)"
        r"\s+to\s+all\s+cancellations\b",
        re.IGNORECASE,
    )
    for source in sources:
        free_match = fee_free.search(source)
        fee_match = all_fee.search(source)
        if free_match and fee_match:
            return free_match.group(0), fee_match.group(0)
    return None


@dataclass(frozen=True)
class AuditResult:
    verdict: EvidenceVerdict
    evidence: Evidence | None
    notes: tuple[str, ...] = ()
def audit_claim(
    claim: EvidenceClaim,
    decision: Decision,
    sources: Mapping[EvidenceSource, str],
) -> AuditResult:
    """Turn the LLM's evidence claim into a trusted verdict.
    RESOLVING requires ALL of: the quote exists verbatim in a source; the LLM
    says it excludes every other outcome AND gives a reason; the outcome it
    supports is a real outcome of this decision; and, for a VALUE decision with
    a unit, the quote actually contains a number. Any failed gate downgrades the
    verdict -- the project's asymmetric rule is "when unsure, do not call it
    resolved on the LLM's say-so"."""
    if claim.decision_key != decision.key:
        raise ValueError(f"claim is for {claim.decision_key!r}, decision is {decision.key!r}")
    quote = (claim.quote or "").strip()
    if not quote:
        return AuditResult(EvidenceVerdict.NONE_FOUND, None, ("no quote supplied",))
    found: tuple[EvidenceSource, str, int, int] | None = None
    for source in (EvidenceSource.REQUIREMENT, EvidenceSource.CONTEXT, EvidenceSource.USER_ANSWER):
        text = sources.get(source, "")
        hit = locate_quote(quote, text) if text else None
        if hit:
            found = (source, *hit)
            break
    if found is None:
        return AuditResult(
            EvidenceVerdict.NONE_FOUND,
            None,
            ("quote not found verbatim in any source: treated as fabricated",),
        )
    source, verbatim, start, end = found
    notes: list[str] = []
    reason = (claim.exclusion_reason or "").strip()
    outcome_id: str | None = None
    resolving = claim.excludes_others
    if decision.decision_type is DecisionType.CHOICE:
        valid_ids = {o.id for o in decision.outcomes}
        if claim.supported_outcome_id in valid_ids:
            outcome_id = claim.supported_outcome_id
        else:
            notes.append("quote does not point at a known outcome")
            resolving = False
    elif claim.supported_outcome_id:
        notes.append("outcome id ignored: VALUE decisions have no outcomes")
    if resolving and not reason:
        notes.append("exclusion claimed without a reason")
        resolving = False
    if resolving and decision.decision_type is DecisionType.VALUE and decision.parameter_unit:
        if not extract_numbers(verbatim):
            notes.append("quantity decision, but the quote contains no number")
            resolving = False
    evidence = Evidence(
        quote=verbatim,
        source=source,
        supported_outcome_id=outcome_id,
        excludes_others=resolving,
        exclusion_reason=reason if resolving else "",
        verified=True,
        start=start,
        end=end,
    )
    verdict = EvidenceVerdict.RESOLVING if resolving else EvidenceVerdict.NON_EXCLUDING
    return AuditResult(verdict, evidence, tuple(notes))
def attach_audit(decision: Decision, audit: AuditResult) -> Decision:
    """Record the audit result on a candidate (its status stays CANDIDATE;
    the policy in Step 5 decides what the verdict means)."""
    if decision.status is not DecisionStatus.CANDIDATE:
        raise ValueError("an audit can only be attached to a CANDIDATE decision")
    return decision.with_changes(evidence=audit.evidence, evidence_verdict=audit.verdict)
# ---------------------------------------------------------------------------
# Proposal -> Decision
# ---------------------------------------------------------------------------
def _clean_pydantic_errors(error: ValidationError) -> list[str]:
    return [e["msg"].removeprefix("Value error, ") for e in error.errors()]
def _find_anchor(anchor: str, sources: Sequence[str]) -> str | None:
    """The anchor in the source's own wording, or None if no source contains it.
    This is what ties every candidate to text that really exists."""
    for source in sources:
        hit = locate_quote(anchor, source) if source else None
        if hit:
            return hit[0]
    return None
def _contradicts_explicit_permanent_deletion(
    requirement_text: str,
    outcomes: Sequence[OutcomeProposal],
) -> bool:
    """Reject alternatives that contradict explicitly permanent deletion."""

    text = requirement_text.lower()

    explicitly_permanent = bool(
        re.search(r"\bpermanent(?:ly)?\b", text)
        and re.search(r"\bdelet(?:e|es|ed|ing|ion)\b", text)
    )

    if not explicitly_permanent:
        return False

    for outcome in outcomes:
        outcome_text = (
            f"{outcome.label} {outcome.effect_in_scenario}"
        ).lower()

        preserves_content = bool(
            re.search(
                r"\b(?:remains? visible|stays? visible|still visible|"
                r"remains? accessible|still accessible|pending review)\b",
                outcome_text,
            )
        )

        if preserves_content:
            return True

    return False


_CONCEPTUAL_VALUE_TERMS = re.compile(
    r"\b(?:permission|permissions|authori[sz]ation|authori[sz]ations|"
    r"role|roles|user|users)\b",
    re.IGNORECASE,
)
_QUANTITY_MARKERS = re.compile(
    r"\b(?:number|count|threshold|amount|quantity|total|maximum|minimum|"
    r"limit|max|min)\b",
    re.IGNORECASE,
)
_MEASURABLE_UNITS = {
    "attempt", "attempts", "second", "seconds", "minute", "minutes",
    "hour", "hours", "day", "days", "week", "weeks", "month", "months",
    "year", "years", "byte", "bytes", "kb", "mb", "gb", "kilobytes",
    "megabytes", "gigabytes",
}


def _is_non_quantitative_value_parameter(
    parameter_name: str,
    parameter_unit: str,
) -> bool:
    """Reject role/permission labels masquerading as VALUE quantities.

    A role or permission may still be counted: an explicit quantity marker
    keeps candidates such as "number of roles" valid. Recognized measurement
    units also remain valid for parameters such as a permission expiry period.
    """
    name = parameter_name.replace("_", " ")
    unit = parameter_unit.strip().casefold()
    is_conceptual = bool(_CONCEPTUAL_VALUE_TERMS.search(f"{name} {unit}"))
    has_quantity_marker = bool(_QUANTITY_MARKERS.search(f"{name} {unit}"))
    has_measurement_unit = unit in _MEASURABLE_UNITS
    return is_conceptual and not (has_quantity_marker or has_measurement_unit)


def _unsupported_confirmation(proposal: CandidateProposal, sources: Sequence[str]) -> bool:
    """Confirmation behavior must be mentioned by a supplied source."""
    candidate_text = " ".join(
        [
            proposal.key,
            proposal.anchor,
            proposal.summary,
            proposal.divergence_scenario,
            proposal.parameter_name,
            proposal.parameter_unit,
            *(outcome.label for outcome in proposal.outcomes),
            *(outcome.effect_in_scenario for outcome in proposal.outcomes),
        ]
    )
    source_text = " ".join(source for source in sources if source)
    mentions_confirmation = re.search(
        r"\bconfirm(?:ation|ations|ed|ing|s)?\b", candidate_text, re.IGNORECASE
    )
    confirmation_is_grounded = re.search(
        r"\bconfirm(?:ation|ations|ed|ing|s)?\b", source_text, re.IGNORECASE
    )
    return bool(mentions_confirmation and not confirmation_is_grounded)


def _unsupported_batch_behavior(
    proposal: CandidateProposal,
    sources: Sequence[str],
) -> bool:
    """Batch behavior needs explicit source evidence."""
    candidate_text = _proposal_text(proposal)
    source_text = " ".join(sources)
    mentions_batch = re.search(r"\b(?:batch|bulk)\b", candidate_text, re.IGNORECASE)
    batch_is_grounded = re.search(r"\b(?:batch|bulk)\b", source_text, re.IGNORECASE)
    return bool(mentions_batch and not batch_is_grounded)


def _unsupported_permanent_deletion_trigger(
    proposal: CandidateProposal,
    sources: Sequence[str],
) -> bool:
    """Do not invent a trigger/count for an explicitly permanent delete action."""
    source_text = " ".join(sources)
    explicit_permanent_deletion = bool(
        re.search(r"\bpermanent(?:ly)?\b", source_text, re.IGNORECASE)
        and re.search(r"\bdelet\w*\b", source_text, re.IGNORECASE)
    )
    if not explicit_permanent_deletion:
        return False

    candidate_text = _proposal_text(proposal)
    deletion_topic = bool(
        re.search(r"\bdelet\w*\b", candidate_text, re.IGNORECASE)
        and re.search(r"\bposts?\b", candidate_text, re.IGNORECASE)
    )
    invents_trigger = bool(
        re.search(r"\b(?:trigger|attempt|count|threshold)\w*\b", candidate_text, re.IGNORECASE)
    )
    trigger_is_grounded = bool(
        re.search(r"\b(?:trigger|attempt|count|threshold)\w*\b", source_text, re.IGNORECASE)
    )
    return deletion_topic and invents_trigger and not trigger_is_grounded


def _proposal_text(proposal: CandidateProposal) -> str:
    return " ".join(
        [
            proposal.key,
            proposal.anchor,
            proposal.summary,
            proposal.divergence_scenario,
            proposal.parameter_name,
            proposal.parameter_unit,
            *(outcome.label for outcome in proposal.outcomes),
            *(outcome.effect_in_scenario for outcome in proposal.outcomes),
        ]
    ).replace("_", " ")


def _normalise_word(token: str) -> str:
    """Lightweight singular/plural normalisation for overlap checks."""
    token = token.lower()
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("s") and len(token) > 3 and not token.endswith("ss"):
        return token[:-1]
    return token


def _unsupported_time_duration(
    proposal: CandidateProposal,
    sources: Sequence[str],
) -> bool:
    """Reject invented durations that replace a grounded event boundary."""
    if proposal.decision_type is not DecisionType.VALUE:
        return False

    unit = re.sub(r"[^a-z]", "", proposal.parameter_unit.lower()).rstrip("s")
    if unit not in {"second", "minute", "hour", "day", "week", "month"}:
        return False

    
# Treat underscores in snake_case identifiers as word separators.
    candidate_text = (
    f"{proposal.key} {proposal.summary} {proposal.parameter_name}"
    ).lower().replace("_", " ")

    if not re.search(
        r"\b(?:duration|time|delay|window|period|lead|retrieval)\b",
        candidate_text,
    ):
        return False

    source_text = " ".join(source for source in sources if source).lower()
    # A missing reminder lead time is the parameter being clarified, not an
    # invented duration that replaces the event boundary. Exact anchor
    # grounding and all other candidate safeguards still apply downstream.
    if (
        re.search(r"\breminders?\b", candidate_text)
        and re.search(r"\breminders?\s+before\b", source_text)
        and re.search(r"\breminders?\s+before\b", proposal.anchor, re.IGNORECASE)
        and re.search(r"\b(?:lead|time|how long)\b", candidate_text)
    ):
        return False

    permanent_deletion = bool(
        re.search(r"\bpermanent(?:ly)?\b", source_text)
        and re.search(r"\bdelet(?:e|es|ed|ing|ion)\b", source_text)
    )
    describes_deletion_timing = bool(
        re.search(r"\b(?:delet\w*|remov\w*|retriev\w*)\b", candidate_text)
    )
    if permanent_deletion and describes_deletion_timing:
        return True

    # "Before shipping" is already an event-based eligibility boundary.
    # Only apply this rule when the proposed duration concerns the same
    # action/entity as the grounded anchor, rather than any unrelated timing.
    anchor_text = proposal.anchor.lower()
    if not re.search(r"\b(?:before|until)\b", anchor_text):
        return False

    ignored = {
        "the", "and", "for", "with", "from", "that", "this", "their",
        "user", "users", "can", "within", "before", "until", "after",
        "duration", "time", "delay", "window", "period", "lead", "retrieval",
        "second", "seconds", "minute", "minutes", "hour", "hours",
        "day", "days", "week", "weeks", "month", "months",
    }
    anchor_terms = {
        _normalise_word(word)
        for word in re.findall(r"[a-z]+", anchor_text)
        if word not in ignored and len(word) > 2
    }
    candidate_terms = {
        _normalise_word(word)
        for word in re.findall(r"[a-z]+", candidate_text)
        if word not in ignored and len(word) > 2
    }
    if anchor_terms & candidate_terms:
        return True

    # Match related forms such as "cancel" and "cancellation".
    cancellation_terms = {"cancel", "cancellation", "cancelled", "canceled"}
    return bool(
        anchor_terms & cancellation_terms
        and candidate_terms & cancellation_terms
)


def _contradicts_explicit_time_limit(
    proposal: CandidateProposal,
    sources: Sequence[str],
) -> bool:
    """Reject choices that allow an action after its explicit time limit."""
    if proposal.decision_type is not DecisionType.CHOICE:
        return False

    source_text = " ".join(source for source in sources if source).lower()
    limit_pattern = re.compile(
        r"\bwithin\s+(\d+(?:\.\d+)?|[a-z]+)\s+"
        r"(seconds?|minutes?|hours?|days?|weeks?|months?)\b"
    )
    limit = limit_pattern.search(source_text)
    if not limit:
        return False

    limit_numbers = extract_numbers(limit.group(1))
    if not limit_numbers:
        return False
    limit_number = next(iter(limit_numbers))
    limit_unit = limit.group(2).rstrip("s")

    candidate_text = " ".join(
        [
            proposal.summary,
            proposal.divergence_scenario,
            *(outcome.label for outcome in proposal.outcomes),
            *(outcome.effect_in_scenario for outcome in proposal.outcomes),
        ]
    ).lower()

    refers_to_after_limit = False
    after_pattern = re.compile(
        r"\b(?:after|beyond|past)\s+(\d+(?:\.\d+)?|[a-z]+)\s+"
        r"(seconds?|minutes?|hours?|days?|weeks?|months?)\b"
    )
    for match in after_pattern.finditer(candidate_text):
        candidate_numbers = extract_numbers(match.group(1))
        candidate_unit = match.group(2).rstrip("s")
        if limit_number in candidate_numbers and candidate_unit == limit_unit:
            refers_to_after_limit = True
            break

    if not refers_to_after_limit:
        return False

    outcome_text = " ".join(
        f"{outcome.label} {outcome.effect_in_scenario}"
        for outcome in proposal.outcomes
    ).lower()
    allows_continuation = bool(
        re.search(
            r"\b(?:remains? editable|remains? available|remains? allowed|"
            r"still editable|can still edit|can continue to edit|"
            r"continue to edit|continues to edit|keep editing|"
            r"can continue using|remains? accessible)\b",
            outcome_text,
        )
    )
    return allows_continuation


def candidate_to_decision(
    proposal: CandidateProposal,
    requirement: RequirementInput,
    *,
    existing_keys: Iterable[str] = (),
    analysis_pass: int = 0,
    extra_sources: Sequence[str] = (),
) -> Decision | RejectedCandidate:
    """Accept a candidate as a (CANDIDATE-status) Decision, or reject it with
    reasons. Harmless slips are repaired (outcomes on a VALUE decision are
    dropped, parameters on a CHOICE decision are blanked); semantic problems
    reject the candidate.
    `extra_sources` are texts the USER supplied earlier in this session (raw
    answers). They count as grounding for anchors, roles, terms and numbers:
    if the user said "5 attempts", a later candidate may mention 5."""
    grounding_parts = [requirement.text, requirement.context, *extra_sources]
    grounding = " ".join(part for part in grounding_parts if part)
    reasons: list[str] = []
    if proposal.layer is Layer.IMPLEMENTATION:
        reasons.append("candidate is an implementation choice, not a behaviour decision")
    key = normalise_key(proposal.key)
    if not KEY_PATTERN.match(key):
        reasons.append(f"key {proposal.key!r} cannot be normalised to a valid snake_case key")
    else:
        duplicate = find_duplicate_key(key, existing_keys)
        if duplicate:
            reasons.append(f"duplicate of existing decision {duplicate!r}")
    anchor = _find_anchor(proposal.anchor, grounding_parts)
    if anchor is None:
        reasons.append(
            "anchor not found verbatim in the requirement, context or user answers: "
            "the candidate is not grounded"
        )
    is_choice = proposal.decision_type is DecisionType.CHOICE

    if is_choice and _contradicts_explicit_permanent_deletion(
    requirement.text,
    proposal.outcomes,
    ):
        reasons.append(
        "candidate contradicts explicit permanent deletion by allowing "
        "the content to remain visible or accessible"
    )
    outcomes = proposal.outcomes if is_choice else []
    parameter_name = "" if is_choice else proposal.parameter_name
    parameter_unit = "" if is_choice else proposal.parameter_unit

    if _unsupported_time_duration(proposal, grounding_parts):
        reasons.append(
            "time duration is unsupported by the requirement or replaces "
            "an existing event boundary"
        )
    if _contradicts_explicit_time_limit(proposal, grounding_parts):
        reasons.append(
            "candidate allows behaviour after an explicitly stated time limit"
        )

    # Text that could reach the user (or define the decision) is guarded.
    user_facing = [proposal.summary, parameter_name, parameter_unit]
    user_facing += [o.label for o in outcomes]
    all_text = user_facing + [proposal.divergence_scenario] + [o.effect_in_scenario for o in outcomes]
    impl = find_ungrounded_terms(" . ".join(all_text), IMPLEMENTATION_TERMS, grounding)
    if impl:
        reasons.append(f"implementation-level term(s): {', '.join(impl)}")
    roles = find_ungrounded_terms(" . ".join(all_text), ROLE_TERMS, grounding)
    if roles:
        reasons.append(f"role(s) not present in the requirement or context: {', '.join(roles)}")
    if _unsupported_confirmation(proposal, grounding_parts):
        reasons.append(
            "confirmation behavior is unsupported by the requirement, context, or user answers"
        )
    if _unsupported_batch_behavior(proposal, grounding_parts):
        reasons.append(
            "batch behavior is unsupported by the requirement, context, or user answers"
        )
    if _unsupported_permanent_deletion_trigger(proposal, grounding_parts):
        reasons.append(
            "deletion trigger or count is unsupported for explicit permanent deletion"
        )
    # A divergence scenario is an internal thought experiment used to show
    # why a decision matters; example quantities there must not invalidate an
    # otherwise grounded decision candidate. Quantities in summaries, parameter
    # labels/units, outcome labels, and outcome effects remain user-visible or
    # decision-defining and must be grounded.
    number_guard_text = " . ".join(
        user_facing + [o.effect_in_scenario for o in outcomes]
    )
    numbers = find_ungrounded_numbers(number_guard_text, *grounding_parts)
    if numbers:
        reasons.append(f"number(s) not present in the requirement or context: {', '.join(numbers)}")

    if (
        proposal.decision_type is DecisionType.VALUE
        and _value_parameter_already_specified(
            parameter_name,
            parameter_unit,
            grounding_parts,
        )
    ):
        reasons.append(
            "value parameter appears to be already specified "
            "by a quantity in the requirement or context"
        )
    if (
        proposal.decision_type is DecisionType.VALUE
        and _is_non_quantitative_value_parameter(parameter_name, parameter_unit)
    ):
        reasons.append(
            "VALUE candidate describes a permission or role, not a quantitative parameter"
        )
    if not reasons:
        try:
            return Decision(
                key=key,
                anchor=anchor,
                category=proposal.category,
                decision_type=proposal.decision_type,
                summary=proposal.summary,
                divergence_scenario=proposal.divergence_scenario,
                outcomes=tuple(
                    Outcome(id=f"o{i}", label=o.label, effect_in_scenario=o.effect_in_scenario)
                    for i, o in enumerate(outcomes, start=1)
                ),
                parameter_name=parameter_name,
                parameter_unit=parameter_unit,
            )
        except ValidationError as error:
            reasons.extend(_clean_pydantic_errors(error))
    return RejectedCandidate(
        raw_key=proposal.key.strip() or "(empty key)",
        summary=proposal.summary,
        reasons=tuple(reasons),
        analysis_pass=analysis_pass,
    )
def convert_candidates(
    proposals: Sequence[CandidateProposal],
    requirement: RequirementInput,
    *,
    existing_keys: Iterable[str] = (),
    analysis_pass: int = 0,
    max_candidates: int = MAX_CANDIDATES,
    extra_sources: Sequence[str] = (),
) -> tuple[list[Decision], list[RejectedCandidate]]:
    """Validate a batch. Later candidates are also checked against earlier ones
    in the same batch, and the batch is capped (small models over-generate)."""
    known = set(existing_keys)
    accepted: list[Decision] = []
    rejected: list[RejectedCandidate] = []
    for proposal in proposals:
        if len(accepted) >= max_candidates:
            rejected.append(
                RejectedCandidate(
                    raw_key=proposal.key.strip() or "(empty key)",
                    summary=proposal.summary,
                    reasons=(f"over the cap of {max_candidates} candidates per pass",),
                    analysis_pass=analysis_pass,
                )
            )
            continue
        result = candidate_to_decision(
            proposal,
            requirement,
            existing_keys=known,
            analysis_pass=analysis_pass,
            extra_sources=extra_sources,
        )
        if isinstance(result, Decision):
            accepted.append(result)
            known.add(result.key)
        else:
            rejected.append(result)
    return accepted, rejected
