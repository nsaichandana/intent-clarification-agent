"""Contract tests for high-impact analysis prompt guardrails.

These tests verify that the model is instructed not to invent optional policies.
They do not claim the model will always obey the prompt; model behavior is
probabilistic and must also be checked in evaluation runs.
"""

from app.prompts.analyse import SYSTEM_PROMPT


def test_analysis_prompt_rejects_unsupported_optional_policies():
    prompt = SYSTEM_PROMPT.lower()
    assert "do not infer extra policies from a capability" in prompt
    assert "quotas" in prompt
    assert "require supporting evidence" in prompt


def test_analysis_prompt_prioritizes_reversibility_without_inventing_policies():
    prompt = SYSTEM_PROMPT.lower()
    assert "treat explicit irreversibility as settled" in prompt
    assert "consider reversibility only when unspecified" in prompt
    assert "do not default to authorization" in prompt
    assert "infer confirmation steps or batch thresholds" in prompt
    assert "represent a missing count only as a value candidate" in prompt
    assert "never offer numeric choices unless supplied sources contain the values" in prompt


def test_analysis_prompt_requires_observable_material_differences():
    prompt = SYSTEM_PROMPT.lower()
    assert "observable behaviour or acceptance tests" in prompt
    assert "if none qualifies" in prompt


def test_analysis_prompt_does_not_start_with_stray_quote():
    assert not SYSTEM_PROMPT.startswith('"')
