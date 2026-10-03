import json
import sys
import os

# Allow Python to find the app folder
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.agent import analyze_requirement


# Load evaluation dataset
with open("evaluation/test_requirements.json", "r", encoding="utf-8") as file:
    test_cases = json.load(file)


results = []

correct = 0
total = len(test_cases)


for test in test_cases:

    requirement = test["requirement"]
    expected = test["expected_ambiguity"]

    print("\n" + "=" * 70)
    print(f"TEST {test['id']}")
    print("Requirement:", requirement)
    print("Expected ambiguity:", expected)

    try:
        result = analyze_requirement(requirement)

        # If the agent returned one or more ambiguities,
        # we consider its prediction TRUE.
        predicted = len(result.get("ambiguities", [])) > 0

        if predicted == expected:
            correct += 1
            status = "CORRECT"
        else:
            status = "INCORRECT"

        results.append({
            "id": test["id"],
            "requirement": requirement,
            "expected_ambiguity": expected,
            "predicted_ambiguity": predicted,
            "status": status,
            "agent_output": result
        })

        print("Predicted ambiguity:", predicted)
        print("Status:", status)

    except Exception as error:

        print("ERROR:", error)

        results.append({
            "id": test["id"],
            "requirement": requirement,
            "expected_ambiguity": expected,
            "predicted_ambiguity": None,
            "status": "ERROR",
            "error": str(error)
        })


# Calculate accuracy
accuracy = correct / total * 100


print("\n" + "=" * 70)
print("EVALUATION COMPLETE")
print("=" * 70)

print(f"Correct predictions: {correct}/{total}")
print(f"Accuracy: {accuracy:.2f}%")


# Save detailed results
with open(
    "evaluation/results.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        {
            "total_tests": total,
            "correct_predictions": correct,
            "accuracy": accuracy,
            "results": results
        },
        file,
        indent=4
    )

print("\nDetailed results saved to:")
print("evaluation/results.json")