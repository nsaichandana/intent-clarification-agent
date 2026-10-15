"""
app/schemas.py -- data structures for the Minimal Intent Clarification Agent.

Two layers (the core design rule: "the LLM proposes, Python decides"):

  1. PROPOSAL models   -- what the LLM returns. Untrusted and deliberately
     lenient: they only check shape, never meaning. Semantic checks happen in
     validators.py (Step 2), which turns a proposal into state or rejects it.

  2. STATE models      -- what Python stores after validation. Strict and
     immutable. An invalid state object cannot be constructed, so a bug in a
     later stage fails loudly instead of silently corrupting a session.

State models are frozen. To "change" one, call `with_changes(...)`, which
returns a NEW validated object and applies all changes atomically (a Session
can never be observed half-updated).
"""

from __future__ import annotations

import re
import uuid
from enum import StrEnum
from typing import Any, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

# ---------------------------------------------------------------------------
# Constants and helpers
# ---------------------------------------------------------------------------

KEY_PATTERN = re.compile(r"^[a-z][a-z0-9_]{1,59}$")
OUTCOME_ID_PATTERN = re.compile(r"^o[1-9][0-9]*$")

DEFAULT_QUESTION_BUDGET = 4
MAX_CANDIDATES_PER_PASS = 3  # candidates one analysis pass may propose
MAX_CHOICE_CANDIDATES = 2  # per-list caps inside the analysis schema
MAX_VALUE_CANDIDATES = 2
MAX_OUTCOMES = 3  # outcomes one CHOICE decision may have


def normalise_text(text: str) -> str:
    """Strip and collapse whitespace. Applied once to the requirement so that
    quote offsets stay valid for the whole session."""
    return " ".join(text.split())


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class Category(StrEnum):
    """The six behavioural lenses. Values match the legacy parser strings.
    Used for prompting and reporting; never decides whether to ask."""

    RULE = "rule"
    BOUNDARY = "boundary"
    STATE = "state"
    AUTHORIZATION = "authorization"
    FAILURE = "failure"
    TEMPORAL_SEQUENCE = "temporal_sequence"


class DecisionType(StrEnum):
    CHOICE = "choice"  # a few discrete behaviours
    VALUE = "value"  # a quantity the user must supply (e.g. a threshold)


class Layer(StrEnum):
    """LLM self-report on what a candidate is about. 'implementation'
    candidates are rejected by the validators."""

    BEHAVIOUR = "behaviour"
    IMPLEMENTATION = "implementation"


class DecisionStatus(StrEnum):
    CANDIDATE = "candidate"  # proposed and structurally valid, not yet judged
    RESOLVED_BY_TEXT = "resolved_by_text"  # settled by requirement/context text
    RESOLVED_BY_USER = "resolved_by_user"  # settled by a user answer
    NOT_MATERIAL = "not_material"  # gap exists but does not change behaviour
    UNRESOLVED = "unresolved"  # unresolved AND material: eligible to ask


class EvidenceSource(StrEnum):
    REQUIREMENT = "requirement"
    USER_ANSWER = "user_answer"
    CONTEXT = "context"  # reserved: context is not used yet


class EvidenceVerdict(StrEnum):
    RESOLVING = "resolving"  # verified quote that excludes every other outcome
    NON_EXCLUDING = "non_excluding"  # quote exists but other outcomes still possible
    NONE_FOUND = "none_found"  # no supporting text


class ImpactLevel(StrEnum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class AnswerMode(StrEnum):
    PICK = "pick"  # choose an option (or custom text)
    VALUE_INPUT = "value_input"  # type a value, no pre-filled options


class AnswerKind(StrEnum):
    OPTION = "option"
    CUSTOM_TEXT = "custom_text"
    VALUE = "value"


class Phase(StrEnum):
    ANALYSING = "analysing"
    AWAITING_ANSWER = "awaiting_answer"
    FINALISING = "finalising"
    COMPLETE = "complete"


class StopReason(StrEnum):
    NO_UNRESOLVED = "no_unresolved"
    BUDGET_EXHAUSTED = "budget_exhausted"


# ---------------------------------------------------------------------------
# Base classes
# ---------------------------------------------------------------------------


class _StateModel(BaseModel):
    """Strict, immutable base for validated state."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    def with_changes(self, **changes: Any) -> Self:
        """Return a new, fully validated copy with `changes` applied atomically."""
        fields = type(self).model_fields
        unknown = set(changes) - set(fields)
        if unknown:
            raise ValueError(
                f"{type(self).__name__} has no field(s): {', '.join(sorted(unknown))}"
            )
        data = {name: getattr(self, name) for name in fields}
        data.update(changes)
        return type(self).model_validate(data)


class _ProposalModel(BaseModel):
    """Lenient base for untrusted LLM output: unknown keys are ignored."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)


# ---------------------------------------------------------------------------
# Intent (facts the requirement explicitly states)
# ---------------------------------------------------------------------------


class Intent(BaseModel):
    """What the requirement explicitly says, extracted by the analysis stage.
    Lenient on input (the LLM produces it) but immutable once built.
    Field names match the legacy parser so old prompts/outputs still fit."""

    model_config = ConfigDict(frozen=True, extra="ignore", str_strip_whitespace=True)

    actor: str = ""
    action: str = ""
    object: str = ""
    conditions: tuple[str, ...] = ()
    constraints: tuple[str, ...] = ()
    state: tuple[str, ...] = ()
    timing_sequence: tuple[str, ...] = ()
    outcome: str = ""


# ---------------------------------------------------------------------------
# PROPOSAL models (untrusted LLM output)
# ---------------------------------------------------------------------------


class OutcomeProposal(_ProposalModel):
    label: str
    effect_in_scenario: str


class CandidateProposal(_ProposalModel):
    """One candidate behavioural decision, as proposed by the analysis stage.

    Field ORDER matters: the model generates left to right, so `anchor` comes
    first -- it must pick a phrase of the requirement before reasoning about it.
    Only shape is checked here; everything semantic (anchor really is in the
    requirement, >=2 distinct outcomes, snake_case key, ...) is checked in
    validators.py."""

    anchor: str
    key: str
    category: Category
    decision_type: DecisionType
    layer: Layer
    summary: str
    divergence_scenario: str
    outcomes: list[OutcomeProposal] = Field(
        default_factory=list, json_schema_extra={"maxItems": MAX_OUTCOMES}
    )
    parameter_name: str = ""
    parameter_unit: str = ""


class ChoiceCandidateProposal(_ProposalModel):
    """A candidate with a few distinct behaviours. `outcomes` is REQUIRED and
    the schema asks for 2-3, so the model cannot emit a choice without them."""

    anchor: str
    key: str
    category: Category
    layer: Layer
    summary: str
    divergence_scenario: str
    outcomes: list[OutcomeProposal] = Field(
        json_schema_extra={"minItems": 2, "maxItems": MAX_OUTCOMES}
    )


class ValueCandidateProposal(_ProposalModel):
    """A candidate that needs a quantity from the user. It has no outcomes at
    all, and `parameter_name` / `parameter_unit` are REQUIRED, so invented
    options and nameless quantities are unrepresentable at generation time."""

    anchor: str
    key: str
    category: Category
    layer: Layer
    summary: str
    divergence_scenario: str
    parameter_name: str
    parameter_unit: str


class AnalysisProposal(_ProposalModel):
    """The analysis stage's whole reply: two lists, one per decision shape.
    `maxItems` bounds decoding (a 4B model cannot ramble); Python enforces the
    same caps regardless of what the decoder does."""

    choice_candidates: list[ChoiceCandidateProposal] = Field(
        json_schema_extra={"maxItems": MAX_CHOICE_CANDIDATES}
    )
    value_candidates: list[ValueCandidateProposal] = Field(
        json_schema_extra={"maxItems": MAX_VALUE_CANDIDATES}
    )

    @property
    def candidates(self) -> list[CandidateProposal]:
        """Both lists as unified candidates, interleaved (choice, value, choice,
        value) so a later cap does not silently favour one shape."""
        unified: list[CandidateProposal] = []
        choices = [
            CandidateProposal(decision_type=DecisionType.CHOICE, **c.model_dump())
            for c in self.choice_candidates
        ]
        values = [
            CandidateProposal(decision_type=DecisionType.VALUE, **v.model_dump())
            for v in self.value_candidates
        ]
        for i in range(max(len(choices), len(values))):
            if i < len(choices):
                unified.append(choices[i])
            if i < len(values):
                unified.append(values[i])
        return unified

    @classmethod
    def from_candidates(cls, candidates: list[CandidateProposal]) -> "AnalysisProposal":
        """Build a reply from unified candidates (used by tests and fakes)."""
        choice, value = [], []
        shared = ("anchor", "key", "category", "layer", "summary", "divergence_scenario")
        for c in candidates:
            base = {name: getattr(c, name) for name in shared}
            if c.decision_type is DecisionType.CHOICE:
                choice.append(ChoiceCandidateProposal(**base, outcomes=c.outcomes))
            else:
                value.append(
                    ValueCandidateProposal(
                        **base, parameter_name=c.parameter_name, parameter_unit=c.parameter_unit
                    )
                )
        return cls(choice_candidates=choice, value_candidates=value)


class EvidenceClaim(_ProposalModel):
    """The LLM's claim about evidence for one decision. `quote` is NOT trusted
    until Python verifies it appears verbatim in the named source."""

    decision_key: str
    supported_outcome_id: str | None = None
    quote: str | None = None
    excludes_others: bool = False
    exclusion_reason: str = ""


class ImpactClaim(_ProposalModel):
    decision_key: str
    material: bool
    level: ImpactLevel
    reason: str = ""


# ---------------------------------------------------------------------------
# STATE models
# ---------------------------------------------------------------------------


class RequirementInput(_StateModel):
    """The immutable input. Whitespace is normalised once, here, so every
    quote offset computed later stays valid."""

    text: str = Field(min_length=1)
    context: str = ""

    @field_validator("text", "context", mode="after")
    @classmethod
    def _normalise(cls, value: str) -> str:
        return normalise_text(value)


class Outcome(_StateModel):
    id: str
    label: str = Field(min_length=1)
    effect_in_scenario: str = Field(min_length=1)

    @field_validator("id")
    @classmethod
    def _id_format(cls, value: str) -> str:
        if not OUTCOME_ID_PATTERN.match(value):
            raise ValueError(f"outcome id must look like 'o1', 'o2', ... (got {value!r})")
        return value


class Evidence(_StateModel):
    quote: str = Field(min_length=1)
    source: EvidenceSource
    supported_outcome_id: str | None = None
    excludes_others: bool = False
    exclusion_reason: str = ""
    verified: bool = False  # set by Python only, after the substring check
    start: int | None = Field(default=None, ge=0)
    end: int | None = Field(default=None, ge=1)

    @field_validator("supported_outcome_id")
    @classmethod
    def _outcome_id_format(cls, value: str | None) -> str | None:
        if value is not None and not OUTCOME_ID_PATTERN.match(value):
            raise ValueError(f"invalid outcome id {value!r}")
        return value

    @model_validator(mode="after")
    def _offsets_match_verification(self) -> Self:
        if self.verified:
            if self.start is None or self.end is None:
                raise ValueError("verified evidence must carry start/end offsets")
            if self.end - self.start != len(self.quote):
                raise ValueError("evidence offsets do not match the quote length")
        elif self.start is not None or self.end is not None:
            raise ValueError("offsets are only allowed on verified evidence")
        return self


class Decision(_StateModel):
    """One behavioural decision. Always structurally valid: candidates that
    fail validation never become a Decision (see RejectedCandidate)."""

    key: str
    anchor: str = Field(min_length=1)  # phrase of the requirement/context/user answers this is about
    category: Category
    decision_type: DecisionType
    summary: str = Field(min_length=1)
    divergence_scenario: str = Field(min_length=1)  # internal; never shown to the user

    # CHOICE decisions
    outcomes: tuple[Outcome, ...] = ()
    # VALUE decisions
    parameter_name: str = ""
    parameter_unit: str = ""

    # audit
    evidence: Evidence | None = None
    evidence_verdict: EvidenceVerdict | None = None

    # impact
    is_material: bool | None = None
    impact_level: ImpactLevel | None = None
    impact_reason: str = ""

    # lifecycle and resolution
    status: DecisionStatus = DecisionStatus.CANDIDATE
    chosen_outcome_id: str | None = None
    resolved_value: str | None = None  # VALUE answer, or interpreted custom behaviour

    @field_validator("key")
    @classmethod
    def _key_format(cls, value: str) -> str:
        if not KEY_PATTERN.match(value):
            raise ValueError(
                f"decision key must be snake_case, 2-60 chars, start with a letter (got {value!r})"
            )
        return value

    # -- structure ---------------------------------------------------------

    def _check_structure(self) -> None:
        if self.decision_type is DecisionType.CHOICE:
            if len(self.outcomes) < 2:
                raise ValueError("a CHOICE decision needs at least two outcomes")
            if len(self.outcomes) > MAX_OUTCOMES:
                raise ValueError(f"a CHOICE decision allows at most {MAX_OUTCOMES} outcomes")
            ids = [o.id for o in self.outcomes]
            if len(set(ids)) != len(ids):
                raise ValueError("outcome ids must be unique")
            labels = [o.label.lower() for o in self.outcomes]
            if len(set(labels)) != len(labels):
                raise ValueError("outcome labels must be unique")
            effects = {o.effect_in_scenario.lower() for o in self.outcomes}
            if len(effects) < 2:
                raise ValueError(
                    "outcomes must differ in the divergence scenario "
                    "(test-divergence criterion)"
                )
            if self.parameter_name or self.parameter_unit:
                raise ValueError("a CHOICE decision must not define a parameter")
        else:
            if self.outcomes:
                raise ValueError("a VALUE decision must not have outcomes")
            if not self.parameter_name:
                raise ValueError("a VALUE decision needs a parameter_name")
            if self.chosen_outcome_id is not None:
                raise ValueError("a VALUE decision cannot have a chosen outcome")

    # -- evidence / verdict consistency ----------------------------------------

    def _check_audit(self) -> None:
        ev, verdict = self.evidence, self.evidence_verdict
        if verdict is EvidenceVerdict.RESOLVING:
            if ev is None or not ev.verified or not ev.excludes_others:
                raise ValueError(
                    "RESOLVING needs verified evidence that excludes the other outcomes"
                )
        elif verdict is EvidenceVerdict.NON_EXCLUDING:
            if ev is None or ev.excludes_others:
                raise ValueError("NON_EXCLUDING needs evidence that does not exclude others")
        elif verdict is EvidenceVerdict.NONE_FOUND:
            if ev is not None:
                raise ValueError("NONE_FOUND cannot carry evidence")
        if ev is not None and ev.supported_outcome_id is not None:
            ids = {o.id for o in self.outcomes}
            if self.decision_type is DecisionType.VALUE or ev.supported_outcome_id not in ids:
                raise ValueError("evidence refers to an unknown outcome")

    # -- status rules -----------------------------------------------------------

    def _check_status(self) -> None:
        s = self.status
        ids = {o.id for o in self.outcomes}

        if self.chosen_outcome_id is not None and self.chosen_outcome_id not in ids:
            raise ValueError(f"chosen outcome {self.chosen_outcome_id!r} is not an outcome")

        if s is DecisionStatus.CANDIDATE:
            if self.chosen_outcome_id or self.resolved_value:
                raise ValueError("a CANDIDATE cannot be resolved")
            if self.is_material is not None or self.impact_level is not None:
                raise ValueError("a CANDIDATE has no impact judgement yet")

        elif s is DecisionStatus.RESOLVED_BY_TEXT:
            if self.evidence_verdict is not EvidenceVerdict.RESOLVING or self.evidence is None:
                raise ValueError("RESOLVED_BY_TEXT requires a RESOLVING audit verdict")
            if self.evidence.source is EvidenceSource.USER_ANSWER:
                raise ValueError("user-sourced evidence resolves as RESOLVED_BY_USER")
            if self.is_material is not None:
                raise ValueError("impact is never judged for a text-resolved decision")
            if self.decision_type is DecisionType.CHOICE:
                if self.chosen_outcome_id != self.evidence.supported_outcome_id:
                    raise ValueError("chosen outcome must match the evidence")
                if self.chosen_outcome_id is None:
                    raise ValueError("RESOLVED_BY_TEXT needs a chosen outcome")
            elif not self.resolved_value:
                raise ValueError("a resolved VALUE decision needs resolved_value")

        elif s is DecisionStatus.RESOLVED_BY_USER:
            if self.is_material is False:
                raise ValueError("a NOT_MATERIAL decision is never resolved by the user")
            if self.evidence is not None and self.evidence.source is not EvidenceSource.USER_ANSWER:
                raise ValueError("RESOLVED_BY_USER evidence must come from a user answer")
            if self.decision_type is DecisionType.VALUE:
                if not self.resolved_value:
                    raise ValueError("a resolved VALUE decision needs resolved_value")
            elif self.chosen_outcome_id is None and not self.resolved_value:
                raise ValueError("RESOLVED_BY_USER needs a chosen outcome or a custom behaviour")

        elif s is DecisionStatus.NOT_MATERIAL:
            if self.is_material is not False:
                raise ValueError("NOT_MATERIAL requires is_material=False")
            if self.chosen_outcome_id or self.resolved_value:
                raise ValueError("NOT_MATERIAL cannot be resolved")

        elif s is DecisionStatus.UNRESOLVED:
            # The "necessity certificate": a decision may reach the user only if
            # the audit found no resolving text AND impact is material.
            if self.evidence_verdict not in (
                EvidenceVerdict.NONE_FOUND,
                EvidenceVerdict.NON_EXCLUDING,
            ):
                raise ValueError("UNRESOLVED requires a NONE_FOUND or NON_EXCLUDING verdict")
            if self.is_material is not True or self.impact_level is None:
                raise ValueError("UNRESOLVED requires a material impact judgement")
            if self.chosen_outcome_id or self.resolved_value:
                raise ValueError("UNRESOLVED cannot be resolved")

    @model_validator(mode="after")
    def _invariants(self) -> Self:
        self._check_structure()
        self._check_audit()
        self._check_status()
        return self


class RejectedCandidate(_StateModel):
    """Audit-trail entry for a proposal Python refused. Kept separate from
    `Decision` so the registry only ever holds valid decisions."""

    raw_key: str
    summary: str = ""
    reasons: tuple[str, ...] = Field(min_length=1)
    analysis_pass: int = Field(default=0, ge=0)


class QuestionOption(_StateModel):
    id: str  # an outcome id
    label: str = Field(min_length=1)

    @field_validator("id")
    @classmethod
    def _id_format(cls, value: str) -> str:
        if not OUTCOME_ID_PATTERN.match(value):
            raise ValueError(f"invalid option id {value!r}")
        return value


class Question(_StateModel):
    decision_key: str
    text: str = Field(min_length=1)
    answer_mode: AnswerMode
    options: tuple[QuestionOption, ...] = ()
    allow_custom: bool = True

    @field_validator("decision_key")
    @classmethod
    def _key_format(cls, value: str) -> str:
        if not KEY_PATTERN.match(value):
            raise ValueError(f"invalid decision key {value!r}")
        return value

    @model_validator(mode="after")
    def _mode_rules(self) -> Self:
        ids = [o.id for o in self.options]
        if self.answer_mode is AnswerMode.PICK:
            if len(ids) < 2 or len(set(ids)) != len(ids):
                raise ValueError("a PICK question needs two or more unique options")
        else:
            if self.options:
                raise ValueError("a VALUE_INPUT question must not pre-fill options")
            if not self.allow_custom:
                raise ValueError("a VALUE_INPUT question is answered with free input")
        return self


class Turn(_StateModel):
    """One answered clarification. Immutable: created when the user answers."""

    index: int = Field(ge=1)
    question: Question
    answer_kind: AnswerKind
    selected_option_id: str | None = None
    raw_answer: str = Field(min_length=1)  # verbatim; ground truth for user evidence
    interpreted_statement: str | None = None

    @model_validator(mode="after")
    def _answer_rules(self) -> Self:
        q = self.question
        option_ids = {o.id for o in q.options}
        if self.answer_kind is AnswerKind.OPTION:
            if q.answer_mode is not AnswerMode.PICK:
                raise ValueError("OPTION answers only apply to PICK questions")
            if self.selected_option_id not in option_ids:
                raise ValueError("selected option is not one of the options shown")
        elif self.answer_kind is AnswerKind.CUSTOM_TEXT:
            if q.answer_mode is not AnswerMode.PICK or not q.allow_custom:
                raise ValueError("custom text was not allowed for this question")
            if self.selected_option_id is not None:
                raise ValueError("a custom answer cannot also select an option")
        else:  # VALUE
            if q.answer_mode is not AnswerMode.VALUE_INPUT:
                raise ValueError("VALUE answers only apply to VALUE_INPUT questions")
            if self.selected_option_id is not None:
                raise ValueError("a value answer cannot select an option")
        return self


class AcceptanceCriterion(_StateModel):
    id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    decision_keys: tuple[str, ...] = ()


class VerificationScenario(_StateModel):
    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    given: str = Field(min_length=1)
    when: str = Field(min_length=1)
    then: str = Field(min_length=1)
    decision_keys: tuple[str, ...] = ()


class FinalSpec(_StateModel):
    requirement_statement: str = Field(min_length=1)
    acceptance_criteria: tuple[AcceptanceCriterion, ...] = Field(min_length=1)
    scenarios: tuple[VerificationScenario, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_ids(self) -> Self:
        for label, items in (
            ("acceptance criterion", self.acceptance_criteria),
            ("scenario", self.scenarios),
        ):
            ids = [i.id for i in items]
            if len(set(ids)) != len(ids):
                raise ValueError(f"{label} ids must be unique")
        return self


class Session(_StateModel):
    """Everything about ONE requirement. A new Session per requirement is the
    isolation boundary: nothing here is shared across sessions.

    Update with `session.with_changes(...)` (atomic, validated). Do not mutate
    `decisions` in place -- build a new dict and pass it to with_changes."""

    session_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    requirement: RequirementInput
    intent: Intent | None = None
    decisions: dict[str, Decision] = Field(default_factory=dict)
    rejected: tuple[RejectedCandidate, ...] = ()
    turns: tuple[Turn, ...] = ()
    pending_question: Question | None = None
    question_budget: int = Field(default=DEFAULT_QUESTION_BUDGET, ge=1, le=10)
    phase: Phase = Phase.ANALYSING
    stop_reason: StopReason | None = None
    final_spec: FinalSpec | None = None

    @model_validator(mode="after")
    def _invariants(self) -> Self:
        # registry keys match decision keys
        for key, decision in self.decisions.items():
            if key != decision.key:
                raise ValueError(f"registry key {key!r} does not match decision {decision.key!r}")

        # every decision is anchored in text that really exists in this session
        grounding = normalise_text(
            " ".join([self.requirement.text, self.requirement.context]
                     + [t.raw_answer for t in self.turns])
        ).lower()
        for decision in self.decisions.values():
            if normalise_text(decision.anchor).lower() not in grounding:
                raise ValueError(
                    f"decision {decision.key!r} has an anchor that is not in the "
                    "requirement, context or user answers"
                )

        # turns: consecutive, refer to known decisions, and resolve them
        for expected, turn in enumerate(self.turns, start=1):
            if turn.index != expected:
                raise ValueError("turn indices must be consecutive starting at 1")
            decision = self.decisions.get(turn.question.decision_key)
            if decision is None:
                raise ValueError(f"turn {turn.index} refers to an unknown decision")
            if decision.status is not DecisionStatus.RESOLVED_BY_USER:
                raise ValueError(f"turn {turn.index} was answered but its decision is not resolved")
        answered_keys = [t.question.decision_key for t in self.turns]
        if len(set(answered_keys)) != len(answered_keys):
            raise ValueError("a decision can be asked at most once")

        # user-resolved decisions need a supporting answer
        for decision in self.decisions.values():
            if decision.status is DecisionStatus.RESOLVED_BY_USER:
                own_turn = decision.key in answered_keys
                from_other_answer = decision.evidence is not None and bool(self.turns)
                if not (own_turn or from_other_answer):
                    raise ValueError(f"decision {decision.key!r} is user-resolved but has no answer")
                if own_turn and decision.is_material is not True:
                    raise ValueError(f"decision {decision.key!r} was asked but never judged material")

        # budget counts the pending question too
        asked = len(self.turns) + (1 if self.pending_question else 0)
        if asked > self.question_budget:
            raise ValueError("question budget exceeded")

        # pending question <-> AWAITING_ANSWER
        if (self.phase is Phase.AWAITING_ANSWER) != (self.pending_question is not None):
            raise ValueError("pending_question is set exactly when phase is AWAITING_ANSWER")
        if self.pending_question is not None:
            pending = self.decisions.get(self.pending_question.decision_key)
            if pending is None or pending.status is not DecisionStatus.UNRESOLVED:
                raise ValueError("the pending question must refer to an UNRESOLVED decision")

        # stopping rules
        if self.phase is Phase.FINALISING and self.stop_reason is None:
            raise ValueError("FINALISING requires a stop_reason")
        if self.stop_reason is not None and self.phase not in (Phase.FINALISING, Phase.COMPLETE):
            raise ValueError("stop_reason is only set when finalising or complete")
        if (self.phase is Phase.COMPLETE) != (self.final_spec is not None):
            raise ValueError("final_spec is set exactly when phase is COMPLETE")
        if self.stop_reason is StopReason.NO_UNRESOLVED:
            open_states = (DecisionStatus.CANDIDATE, DecisionStatus.UNRESOLVED)
            if any(d.status in open_states for d in self.decisions.values()):
                raise ValueError("NO_UNRESOLVED but an open decision remains")
        if self.stop_reason is StopReason.BUDGET_EXHAUSTED and len(self.turns) != self.question_budget:
            raise ValueError("BUDGET_EXHAUSTED but the budget has not been used up")
        return self


def create_session(
    text: str,
    context: str = "",
    question_budget: int = DEFAULT_QUESTION_BUDGET,
) -> Session:
    """Start a fresh, isolated session for one requirement."""
    return Session(
        requirement=RequirementInput(text=text, context=context),
        question_budget=question_budget,
    )