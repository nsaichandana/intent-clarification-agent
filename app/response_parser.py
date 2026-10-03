import json


REQUIRED_INTENT_FIELDS = {
    "actor",
    "action",
    "object",
    "conditions",
    "constraints",
    "state",
    "timing_sequence",
    "outcome",
}


REQUIRED_DECISION_FIELDS = {
    "type",
    "evidence",
    "decision",
    "options",
    "allow_custom_response",
    "clarification_question",
}


REQUIRED_OPTION_FIELDS = {
    "id",
    "label",
    "description",
}


VALID_DECISION_TYPES = {
    "rule",
    "boundary",
    "state",
    "authorization",
    "failure",
    "temporal_sequence",
}


def parse_response(content):
    """
    Parse and validate the structured JSON returned by the LLM.

    The parser:
    1. Removes Markdown code fences if present.
    2. Parses JSON.
    3. Validates the intent structure.
    4. Validates behavioural decisions.
    5. Validates the options provided for each decision.
    6. Returns the validated structured result.
    """

    if not content:
        raise ValueError(
            "The model returned an empty response."
        )

    content = content.strip()

    # ---------------------------------------------------------
    # Remove Markdown code fences
    # ---------------------------------------------------------

    if content.startswith("```"):
        lines = content.splitlines()

        if lines and lines[0].startswith("```"):
            lines = lines[1:]

        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]

        content = "\n".join(lines).strip()

    # ---------------------------------------------------------
    # Parse JSON
    # ---------------------------------------------------------

    try:
        data = json.loads(content)

    except json.JSONDecodeError as error:
        raise ValueError(
            "The model response was not valid JSON."
        ) from error

    # ---------------------------------------------------------
    # Top-level validation
    # ---------------------------------------------------------

    if not isinstance(data, dict):
        raise ValueError(
            "The model response must be a JSON object."
        )

    if "intent" not in data:
        raise ValueError(
            "Missing 'intent' in model response."
        )

    if "decisions" not in data:
        raise ValueError(
            "Missing 'decisions' in model response."
        )

    intent = data["intent"]
    decisions = data["decisions"]

    # ---------------------------------------------------------
    # Intent validation
    # ---------------------------------------------------------

    if not isinstance(intent, dict):
        raise ValueError(
            "'intent' must be a JSON object."
        )

    missing_intent_fields = (
        REQUIRED_INTENT_FIELDS - intent.keys()
    )

    if missing_intent_fields:
        raise ValueError(
            "Missing intent fields: "
            + ", ".join(sorted(missing_intent_fields))
        )

    list_fields = {
        "conditions",
        "constraints",
        "state",
        "timing_sequence",
    }

    for field in list_fields:
        if not isinstance(intent[field], list):
            raise ValueError(
                f"Intent field '{field}' must be a list."
            )

    string_fields = {
        "actor",
        "action",
        "object",
        "outcome",
    }

    for field in string_fields:
        if not isinstance(intent[field], str):
            raise ValueError(
                f"Intent field '{field}' must be a string."
            )

    # ---------------------------------------------------------
    # Decision validation
    # ---------------------------------------------------------

    if not isinstance(decisions, list):
        raise ValueError(
            "'decisions' must be a list."
        )

    valid_decisions = []

    for index, decision in enumerate(decisions):

        if not isinstance(decision, dict):
            raise ValueError(
                f"Decision {index} must be a JSON object."
            )

        # -----------------------------------------------------
        # Required decision fields
        # -----------------------------------------------------

        missing_fields = (
            REQUIRED_DECISION_FIELDS - decision.keys()
        )

        if missing_fields:
            raise ValueError(
                f"Decision {index} is missing fields: "
                + ", ".join(sorted(missing_fields))
            )

        # -----------------------------------------------------
        # Validate decision type
        # -----------------------------------------------------

        if decision["type"] not in VALID_DECISION_TYPES:
            raise ValueError(
                f"Decision {index} has invalid type: "
                f"{decision['type']}"
            )

        # -----------------------------------------------------
        # Validate decision text fields
        # -----------------------------------------------------

        text_fields = {
            "evidence",
            "decision",
            "clarification_question",
        }

        for field in text_fields:
            if not isinstance(decision[field], str):
                raise ValueError(
                    f"Decision {index} field "
                    f"'{field}' must be a string."
                )

        # -----------------------------------------------------
        # Validate custom-response flag
        # -----------------------------------------------------

        if not isinstance(
            decision["allow_custom_response"],
            bool
        ):
            raise ValueError(
                f"Decision {index} field "
                "'allow_custom_response' must be a boolean."
            )

        # -----------------------------------------------------
        # Validate options
        # -----------------------------------------------------

        options = decision["options"]

        if not isinstance(options, list):
            raise ValueError(
                f"Decision {index} field "
                "'options' must be a list."
            )

        if len(options) < 2:
            raise ValueError(
                f"Decision {index} must provide at least "
                "two options."
            )

        valid_options = []

        for option_index, option in enumerate(options):

            if not isinstance(option, dict):
                raise ValueError(
                    f"Decision {index} option "
                    f"{option_index} must be a JSON object."
                )

            missing_option_fields = (
                REQUIRED_OPTION_FIELDS - option.keys()
            )

            if missing_option_fields:
                raise ValueError(
                    f"Decision {index} option "
                    f"{option_index} is missing fields: "
                    + ", ".join(
                        sorted(missing_option_fields)
                    )
                )

            option_text_fields = {
                "id",
                "label",
                "description",
            }

            for field in option_text_fields:
                if not isinstance(option[field], str):
                    raise ValueError(
                        f"Decision {index} option "
                        f"{option_index} field "
                        f"'{field}' must be a string."
                    )

            valid_options.append(option)

        # -----------------------------------------------------
        # Store validated options
        # -----------------------------------------------------

        decision["options"] = valid_options

        valid_decisions.append(decision)

    # ---------------------------------------------------------
    # Return structured result
    # ---------------------------------------------------------

    return {
        "intent": intent,
        "decisions": valid_decisions,
    }