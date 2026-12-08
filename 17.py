
from test_evaluator import evaluate_checkpoint

results = evaluate_checkpoint(
    checkpoint_path="checkpoints/checkpoint_test",
    dataset_path="validation.csv"
)

print("\n===== EVALUATOR FUNCTION TEST =====")

for key, value in results.items():

    print(f"{key}: {value}")

total_predictions = (
    results["true_negative"]
    + results["false_positive"]
    + results["false_negative"]
    + results["true_positive"]
)

assert total_predictions == results["samples"]

print("\nEvaluator test successful.")
