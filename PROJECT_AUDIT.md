# Project Audit — Minimal Intent Clarification Agent

## Audit scope and verification status

The original uploaded ZIP was inspected. It included `.env`, `.git`, and `.venv` in the archive. The working source used for this audit is the cleaned audited source tree, preserving the existing staged architecture while applying the changes below. The deliverable excludes credentials, Git internals, virtual environments, Python caches, and generated local evaluation output.

Checks run in the isolated audit environment:

- Python compilation: passed (`python -m compileall -q app app_ui.py tests scripts evaluation`).
- Tests not requiring the external Ollama Python package: **207 passed** (`python -m pytest -q --ignore=tests/test_llm.py`).
- Full test suite: **not verified here**. Collection stops because `ollama` is not installed in this environment. Installing dependencies was attempted, but package-index/network access was unavailable.
- Streamlit UI: syntax-checked, not launched here; runtime verification needs the declared dependencies and a working Ollama server/model.
- Live local-model evaluation: not run in this environment. Prompt adherence and final-spec semantic grounding therefore remain unverified against a live model.

## What is working in the codebase

- The workflow separates analysis, evidence audit, question selection, answer application, orchestration, and finalisation.
- Pydantic models enforce state and phase invariants, unique specification IDs, and decision-key references.
- Candidate validation includes source-anchor grounding, number/role/implementation-term checks, duplicate-key checks, and known contradiction guards.
- Ollama structured generation supplies a JSON schema to the model rather than relying only on free-form JSON instructions.
- Fake LLM clients support fast deterministic tests without calling a model.
- The UI exposes rejected-candidate reasons and a decision/audit trail for debugging.

## Changes made in this pass

1. Fixed a stray leading double quote in `app/prompts/analyse.py` caused by four opening quote characters. The prompt now begins with the intended instruction text.
2. Strengthened `app/stages/finalise.py`'s system prompt against common over-generation: invented workflow steps, unsupported cardinality (such as “one or more” or multiple recipients), unsupported actors/quantities, and criteria added merely to make the specification appear comprehensive.
3. Added regression tests for the analysis prompt's leading quote and finalisation prompt's grounding constraints.
4. Re-ran compilation and the offline-compatible tests: 207 passed.

## Remaining important limitations

### Final-specification grounding is still not deterministically proven

The finalisation prompt now more clearly instructs the model not to invent details, but the Python code does not semantically prove that every criterion and scenario is entailed by the requirement/context/resolved decisions. A model may still produce plausible but unsupported details. Treat the generated specification as a draft until reviewed. A stronger next step is structured evidence/traceability per specification item plus validation of that evidence; simple keyword overlap is not sufficient proof of semantic support.

### Candidate necessity is partly model-dependent

The deterministic validators can reject malformed or ungrounded candidates, but an exact quoted anchor does not prove that the proposed decision is necessary. For example, a model could anchor a deletion-quota question to “delete their posts” even though the source does not require a quota. The analysis/audit/impact prompts and a negative live-model evaluation set must control this risk; do not add brittle one-off domain rules to the validator.

### Runtime and dependency verification

`ollama` and `streamlit` are declared dependencies, but neither a live Ollama call nor a Streamlit session was verified here. On the target Windows machine, install `requirements.txt`, confirm Ollama is running and the configured model is pulled, then run the full test suite and a small live-model evaluation before treating the app as submission-ready.

### Original archive hygiene

The original ZIP included `.env`, `.git`, and `.venv`. The cleaned deliverable excludes them. Keep `.env` local and untracked; use `.env.example` only as a template. Removing `.env` from a new ZIP does not erase it from existing Git history, so clean repository history before sharing if a credential was ever committed.

## Test commands

```powershell
python -m pip install -r requirements.txt
python -m pytest -q
python -m compileall -q app app_ui.py tests scripts evaluation
python -m streamlit run app_ui.py
```

The last command requires Ollama to be running and the model configured in `.env` to be available. Full local-model behavior is not certified by unit tests alone.


## Follow-up audit: real-model account-locking test (2026-10-17)

### Reproduced defect
For the requirement `The system should lock an account after failed login attempts.`, the live run completed with zero questions, then generated a scenario saying the account locks after three failed attempts. The saved session JSON confirmed that the `3` was not present in the requirement, context, or user answers. Analysis had rejected candidates because numeric examples in the internal divergence scenario were treated as if they were user-facing policy values.

### Changes made
- The candidate number-grounding check no longer rejects a candidate solely because its *internal divergence scenario* uses illustrative quantities. Numeric claims in the decision summary, parameter fields, outcome labels, and outcome effects remain grounded.
- The analysis prompt now instructs the model not to choose numeric examples in divergence scenarios and to describe contrasts abstractly.
- Finalisation now validates numeric/cardinality tokens in the generated specification against the requirement, context, user answers, and resolved decisions. An unsupported threshold such as `three times` is rejected rather than silently accepted.
- Added regression tests for rejecting invented final-spec thresholds, allowing explicitly supplied thresholds, and preventing internal illustrative quantities from discarding a valid trigger-threshold candidate.

### Verification
- `python -m pytest -q --ignore=tests/test_llm.py`: 210 passed.
- Python compilation (`python -m compileall -q app app_ui.py scripts evaluation`): passed.
- The `tests/test_llm.py` module could not be collected in this isolated audit environment because the `ollama` Python package is not installed here. Run the complete test suite on the user's machine where dependencies are installed.
- Live Ollama behaviour must be rechecked after replacing the local project with this updated archive. The deterministic regression tests do not guarantee every model response will be correct.
