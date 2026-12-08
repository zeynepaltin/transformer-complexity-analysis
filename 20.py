
from pathlib import Path

import pandas as pd
import torch

from test_evaluator import evaluate_checkpoint


# ==========================================
# 1. Configuration
# ==========================================

SEEDS = [42, 123, 2026, 777, 2027]

N_RUNS = len(SEEDS)

BATCH_SIZE = 4
MAX_LENGTH = 256

TEST_FILE = Path("test.csv")

OUTPUT_DIR = Path("test_results")

BEST_FILE = Path(
    "analysis_results/best_configurations.csv"
)

EXPERIMENT_DIR = Path("experiment_results")

CHECKPOINT_DIR = Path("checkpoints")

EXPECTED_CONFIGURATIONS = {
    "distilbert": 5000,
    "bert": 2500,
    "roberta": 2500
}

N_CONFIGURATIONS = len(EXPECTED_CONFIGURATIONS)

N_TEST_RUNS = N_CONFIGURATIONS * N_RUNS


# ==========================================
# 2. Validate test dataset
# ==========================================

if not TEST_FILE.exists():
    raise FileNotFoundError(TEST_FILE)

test_df = pd.read_csv(TEST_FILE)

if len(test_df) != 1000:
    raise ValueError("Unexpected test dataset size.")

if test_df["label"].value_counts().to_dict() != {
    0: 500,
    1: 500
}:
    raise ValueError("Unexpected class distribution.")

print("===== TEST DATASET =====")
print("Samples:", len(test_df))
print(test_df["label"].value_counts())


# ==========================================
# 3. Load selected configurations
# ==========================================

if not BEST_FILE.is_file():
    raise FileNotFoundError(BEST_FILE)

best = pd.read_csv(BEST_FILE)

if len(best) != N_CONFIGURATIONS:
    raise ValueError(
        "Unexpected number of selected configurations."
    )

if best["model_key"].duplicated().any():
    raise ValueError("Duplicate selected models.")

if not (best["n_runs"] == N_RUNS).all():
    raise ValueError(
        f"Each configuration must contain {N_RUNS} runs."
    )

selected = {
    row["model_key"]: int(row["train_size"])
    for _, row in best.iterrows()
}

if selected != EXPECTED_CONFIGURATIONS:
    raise ValueError(
        "Selected configurations have changed."
    )

print("\n===== SELECTED CONFIGURATIONS =====")
print(best.to_string(index=False))

print("\nSeeds:", SEEDS)
print("Seeds per configuration:", N_RUNS)
print("Expected test evaluations:", N_TEST_RUNS)


# ==========================================
# 4. Validate all required checkpoints
# ==========================================

runs = []

for model_key, train_size in selected.items():

    for seed in SEEDS:

        run_id = f"{model_key}_{train_size}_{seed}"

        checkpoint_path = CHECKPOINT_DIR / run_id

        experiment_file = (
            EXPERIMENT_DIR / f"{run_id}.csv"
        )

        if not (checkpoint_path / "config.json").exists():
            raise FileNotFoundError(checkpoint_path)

        if not list(checkpoint_path.glob("*.safetensors")):
            raise FileNotFoundError(
                f"Missing weights: {checkpoint_path}"
            )

        if not experiment_file.exists():
            raise FileNotFoundError(experiment_file)

        original_df = pd.read_csv(experiment_file)

        if len(original_df) != 1:
            raise ValueError(
                f"Invalid experiment file: {run_id}"
            )

        original = original_df.iloc[0]

        if original["run_id"] != run_id:
            raise ValueError(
                f"Run ID mismatch: {run_id}"
            )

        if int(original["seed"]) != seed:
            raise ValueError(
                f"Seed mismatch: {run_id}"
            )

        if int(original["train_size"]) != train_size:
            raise ValueError(
                f"Training size mismatch: {run_id}"
            )

        if str(original.get("checkpoint_path", "")) != str(
            checkpoint_path
        ):
            raise ValueError(
                f"Checkpoint metadata mismatch: {run_id}"
            )

        runs.append({
            "run_id": run_id,
            "model_key": model_key,
            "train_size": train_size,
            "seed": seed,
            "checkpoint_path": checkpoint_path,
            "original": original
        })

if len(runs) != N_TEST_RUNS:
    raise ValueError(
        f"Expected exactly {N_TEST_RUNS} runs."
    )

OUTPUT_DIR.mkdir(exist_ok=True)

if list(OUTPUT_DIR.glob("*.csv")):
    raise FileExistsError(
        "Test results already exist. Do not overwrite."
    )

if not torch.backends.mps.is_available():
    raise RuntimeError("MPS device is not available.")

print(f"\nAll {N_TEST_RUNS} checkpoints validated.")


# ==========================================
# 5. Independent test evaluation
# ==========================================

all_results = []

for index, run in enumerate(runs, start=1):

    print("\n" + "=" * 60)

    print(
        f"TEST {index}/{len(runs)}:"
        f" {run['run_id']}"
    )

    print("=" * 60)

    evaluation = evaluate_checkpoint(
        checkpoint_path=run["checkpoint_path"],
        dataset_path=TEST_FILE,
        batch_size=BATCH_SIZE,
        max_length=MAX_LENGTH
    )

    original = run["original"]

    results = {
        "run_id": run["run_id"],
        "model_key": run["model_key"],
        "model": original["model"],
        "train_size": run["train_size"],
        "seed": run["seed"],
        "parameters": int(original["parameters"]),

        "validation_accuracy":
            original["accuracy"],

        "validation_f1_macro":
            original["f1_macro"]
    }

    results.update(evaluation)

    results["accuracy_gap"] = (
        results["accuracy"]
        - results["validation_accuracy"]
    )

    results["f1_gap"] = (
        results["f1_macro"]
        - results["validation_f1_macro"]
    )

    confusion_total = sum(
        results[key]
        for key in [
            "true_negative",
            "false_positive",
            "false_negative",
            "true_positive"
        ]
    )

    if confusion_total != len(test_df):
        raise ValueError(
            "Confusion matrix sample count mismatch."
        )

    for metric in [
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro"
    ]:
        if not 0 <= results[metric] <= 1:
            raise ValueError(
                f"Invalid metric {metric}: {run['run_id']}"
            )

    all_results.append(results)

    result_file = (
        OUTPUT_DIR / f"{run['run_id']}_test.csv"
    )

    pd.DataFrame([results]).to_csv(
        result_file,
        index=False
    )

    for key, value in results.items():
        print(f"{key}: {value}")

    torch.mps.synchronize()
    torch.mps.empty_cache()


# ==========================================
# 6. Combine all test results
# ==========================================

df = pd.DataFrame(all_results)

if len(df) != N_TEST_RUNS:
    raise ValueError(
        "Unexpected number of test results."
    )

if df["run_id"].duplicated().any():
    raise ValueError("Duplicate test run IDs.")

counts = df.groupby(
    ["model_key", "train_size"]
).size()

if (
    len(counts) != N_CONFIGURATIONS
    or not (counts == N_RUNS).all()
):
    raise ValueError(
        f"Each configuration must contain "
        f"{N_RUNS} test evaluations."
    )

df.to_csv(
    OUTPUT_DIR / "all_test_results.csv",
    index=False
)


# ==========================================
# 7. Statistical summary
# ==========================================

metrics = [
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "loss",
    "inference_time_seconds",
    "inference_ms_per_sample",
    "validation_accuracy",
    "validation_f1_macro",
    "accuracy_gap",
    "f1_gap"
]

summary = (
    df.groupby(["model_key", "train_size"])[metrics]
    .agg(["mean", "std", "min", "max"])
)

summary.columns = [
    f"{metric}_{statistic}"
    for metric, statistic in summary.columns
]

summary = summary.reset_index()

summary["n_runs"] = N_RUNS

summary.to_csv(
    OUTPUT_DIR / "test_statistical_summary.csv",
    index=False
)


# ==========================================
# 8. Confusion matrix summary
# ==========================================

confusion_columns = [
    "true_negative",
    "false_positive",
    "false_negative",
    "true_positive"
]

confusion_summary = (
    df.groupby(["model_key", "train_size"])[
        confusion_columns
    ]
    .sum()
    .reset_index()
)

expected_confusion_total = len(test_df) * N_RUNS

if not (
    confusion_summary[confusion_columns].sum(axis=1)
    == expected_confusion_total
).all():
    raise ValueError(
        "Aggregated confusion matrix count mismatch."
    )

confusion_summary.to_csv(
    OUTPUT_DIR / "confusion_matrix_summary.csv",
    index=False
)


# ==========================================
# 9. Print final results
# ==========================================

print("\n===== TEST VALIDATION =====")
print("Total test evaluations:", len(df))
print("Configurations:", len(summary))
print("Evaluations per configuration:", N_RUNS)
print("Unique test samples:", len(test_df))

print("\n===== FINAL TEST SUMMARY =====")

display_columns = [
    "model_key",
    "train_size",
    "accuracy_mean",
    "accuracy_std",
    "f1_macro_mean",
    "f1_macro_std",
    "precision_macro_mean",
    "recall_macro_mean",
    "f1_gap_mean"
]

print(
    summary[display_columns].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\n===== CONFUSION MATRIX SUMMARY =====")

print(confusion_summary.to_string(index=False))

print("\n===== OUTPUT FILES =====")

for path in sorted(OUTPUT_DIR.glob("*.csv")):
    print(path)

print("\nIndependent test evaluation completed.")
print("No model training was performed.")
