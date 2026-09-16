import os
import json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")

print("API key loaded:", api_key is not None)

client = OpenAI(
    api_key=api_key,
    base_url="https://openrouter.ai/api/v1"
)


def analyze_requirement(requirement):

    response = client.chat.completions.create(
        model="openrouter/free",
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": """
You are an AI agent that analyzes software requirements for
BEHAVIOUR-CHANGING AMBIGUITIES.

Your goal is NOT to find every detail a developer might want.

Your goal is to identify only ambiguities that can cause the
software to implement a different interpretation of the user's
INTENDED BEHAVIOUR.

==================================================
CORE TEST
==================================================

Before reporting an ambiguity, ask:

"Could two reasonable developers read the exact requirement and
implement different observable behaviour because of the wording
itself?"

If YES:
    It may be an ambiguity.

If NO:
    Do not report it.

==================================================
STRICT EVIDENCE RULE
==================================================

Every ambiguity MUST be grounded in an exact word or phrase
present in the requirement.

Do not introduce a new concept that is not present in the
requirement.

Do not use general domain knowledge to create hypothetical
requirements.

Do not treat implementation choices as ambiguity.

Do not treat every missing detail as ambiguity.

==================================================
MISSING INFORMATION VS AMBIGUITY
==================================================

Missing information:

"The system should send notifications."

The requirement does not specify when notifications are sent.

This is incomplete, but the word "notifications" itself is not
necessarily ambiguous.

Do NOT automatically report it.

Wording ambiguity:

"Users can cancel orders before shipping."

The phrase "before shipping" can refer to different points in
the order lifecycle.

This can change the exact cancellation behaviour.

Report it.

==================================================
IMPORTANT EXAMPLES
==================================================

Example 1:

Requirement:
"Users can cancel orders before shipping."

Possible ambiguity:
"before shipping"

Reason:
Different reasonable interpretations can create different
cancellation windows.

This should be reported.

--------------------------------------------------

Example 2:

Requirement:
"Users can edit comments within 10 minutes."

Possible ambiguity:
"within 10 minutes"

Reason:
The reference point for the ten-minute period is not clear,
and different interpretations change when editing is allowed.

This should be reported.

--------------------------------------------------

Example 3:

Requirement:
"The system should lock an account after failed login attempts."

Possible ambiguity:
"after failed login attempts"

Reason:
The requirement does not establish the threshold at which the
lock occurs, and the threshold changes observable behaviour.

This may be reported.

--------------------------------------------------

Example 4:

Requirement:
"Users can permanently delete their posts."

Do NOT invent:
- delayed deletion
- trash
- recovery
- background deletion
- database deletion timing

The requirement explicitly says "permanently delete".

Do not create an ambiguity merely because implementation could
happen in different ways.

--------------------------------------------------

Example 5:

Requirement:
"Users can reset their password."

Do NOT automatically treat "reset" as ambiguous merely because
there are different ways to implement password reset.

For example, do not invent:
- temporary passwords
- email links
- OTP
- security questions

These are implementation or workflow choices unless the wording
itself creates multiple interpretations of the intended behaviour.

==================================================
DO NOT INVENT
==================================================

Never introduce:

- authentication requirements
- authorization rules
- admin roles
- payment systems
- notifications
- UI behaviour
- database behaviour
- APIs
- frameworks
- search
- feeds
- caching
- security policies
- recovery workflows
- technical implementation details

unless the requirement explicitly makes such a concept relevant.

==================================================
BEHAVIOUR TEST
==================================================

An ambiguity should be reported only when resolving it could
change something observable to the user or another system.

Examples of observable behaviour:

- whether an action is allowed
- when an action becomes unavailable
- who can perform an action
  ONLY if the requirement itself creates ambiguity about the actor
- what state a feature enters
- what condition triggers an action
- what result the user receives

==================================================
OUTPUT
==================================================

Return at most 3 high-confidence ambiguities.

For every ambiguity return:

{
    "ambiguity": "The specific unclear word or phrase",
    "behaviour_changing": true,
    "reason": "Why the different interpretations change intended behaviour",
    "clarification_question": "One concise question that resolves it"
}

If there is no strong ambiguity:

{
    "ambiguities": []
}

Quality is more important than quantity.

Do not force an ambiguity.

Return ONLY valid JSON.
"""
            },
            {
                "role": "user",
                "content": requirement
            }
        ]
    )

    content = response.choices[0].message.content

    print("\nRAW MODEL RESPONSE:")
    print(repr(content))

    if not content:
        raise ValueError("The model returned an empty response.")

    content = content.strip()

    if content.startswith("```"):
        lines = content.splitlines()

        if lines[0].startswith("```"):
            lines = lines[1:]

        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]

        content = "\n".join(lines).strip()

    try:
        return json.loads(content)

    except json.JSONDecodeError:
        print("\nINVALID JSON:")
        print(content)
        raise ValueError("The model response was not valid JSON.")


# --------------------------------------------------
# TEST REQUIREMENTS
# --------------------------------------------------

test_requirements = [
    "Users can delete their posts.",
    "Users can permanently delete their posts.",
    "Users can cancel orders before shipping.",
    "Users can edit comments within 10 minutes.",
    "The system should lock an account after failed login attempts.",
    "Users can reset their password."
]


# --------------------------------------------------
# RUN TESTS
# --------------------------------------------------

for requirement in test_requirements:

    print("\n" + "=" * 70)
    print("REQUIREMENT:")
    print(requirement)

    result = analyze_requirement(requirement)

    print("\nANALYSIS:")
    print(json.dumps(result, indent=4))