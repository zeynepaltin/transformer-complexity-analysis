
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd


# ==========================================
# 1. Experiment configuration
# ==========================================

MODELS = {
    "distilbert": "distilbert-base-uncased",
    "bert": "bert-base-uncased",
    "roberta": "roberta-base"
}

SIZES = [1000, 2500, 5000]
SEEDS = [42, 123, 2026, 777, 2027]

N_RUNS = len(SEEDS)
N_CONFIGURATIONS = len(MODELS) * len(SIZES)
N_EXPERIMENTS = N_CONFIGURATIONS * N_RUNS

RESULT_DIR = Path("experiment_results")
ENERGY_DIR = Path("energy_logs")
CHECKPOINT_DIR = Path("checkpoints")
OUTPUT_DIR = Path("analysis_results")

OUTPUT_DIR.mkdir(exist_ok=True)

expected_runs = {
    f"{model}_{size}_{seed}"
    for model, size, seed in product(
        MODELS, SIZES, SEEDS
    )
}


# ==========================================
# 2. Check experiment files
# ==========================================

files = sorted(RESULT_DIR.glob("*.csv"))

actual_runs = {file.stem for file in files}

missing_runs = expected_runs - actual_runs
unexpected_runs = actual_runs - expected_runs

print("===== FILE VALIDATION =====")
print("Expected experiments:", len(expected_runs))
print("Found experiments:", len(actual_runs))
print("Missing experiments:", sorted(missing_runs))
print("Unexpected experiments:", sorted(unexpected_runs))

if missing_runs or unexpected_runs:
    raise ValueError("Experiment file mismatch.")


# ==========================================
# 3. Load and validate individual results
# ==========================================

frames = []

for file in files:

    df = pd.read_csv(file)

    if len(df) != 1:
        raise ValueError(
            f"{file.name} must contain exactly one row."
        )

    row = df.iloc[0]

    model_key, size, seed = file.stem.split("_")

    expected_values = {
        "run_id": file.stem,
        "model": MODELS[model_key],
        "device": "mps",
        "train_size": int(size),
        "validation_size": 1000,
        "seed": int(seed),
        "epochs": 2,
        "batch_size": 4,
        "max_length": 256,
        "learning_rate": 2e-5
    }

    for column, expected in expected_values.items():

        if row[column] != expected:
            raise ValueError(
                f"{file.name}: invalid {column}"
            )

    for phase in ["training", "inference"]:

        log_path = ENERGY_DIR / (
            f"{file.stem}_{phase}.txt"
        )

        if not log_path.is_file():
            raise FileNotFoundError(log_path)

        if log_path.stat().st_size == 0:
            raise ValueError(f"Empty log: {log_path}")

    df["model_key"] = model_key

    frames.append(df)


# ==========================================
# 4. Combine all experiments
# ==========================================

results = pd.concat(frames, ignore_index=True)

results = results.sort_values(
    ["model_key", "train_size", "seed"]
).reset_index(drop=True)

if results["run_id"].duplicated().any():
    raise ValueError("Duplicate experiment IDs.")

if len(results) != N_EXPERIMENTS:
    raise ValueError(
        f"Expected exactly {N_EXPERIMENTS} experiments."
    )


# ==========================================
# 5. Validate numerical metrics
# ==========================================

performance_metrics = [
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro"
]

loss_metrics = [
    "epoch_1_loss",
    "epoch_2_loss",
    "validation_loss"
]

time_metrics = [
    "training_time_seconds",
    "inference_time_seconds",
    "inference_ms_per_sample"
]

memory_metrics = [
    "training_peak_ram_gib",
    "training_observed_peak_mps_gib",
    "training_observed_peak_driver_gib",
    "inference_peak_ram_gib",
    "inference_observed_peak_mps_gib",
    "inference_observed_peak_driver_gib"
]

energy_metrics = [
    f"{phase}_{metric}"
    for phase in ["training", "inference"]
    for metric in [
        "cpu_energy_j",
        "gpu_energy_j",
        "ane_energy_j",
        "combined_energy_j",
        "average_power_w",
        "energy_wh"
    ]
]

metrics = (
    performance_metrics
    + loss_metrics
    + time_metrics
    + memory_metrics
    + energy_metrics
)

for column in metrics:

    results[column] = pd.to_numeric(
        results[column],
        errors="raise"
    )

    if not np.isfinite(results[column]).all():
        raise ValueError(
            f"Invalid numerical values: {column}"
        )

    if (results[column] < 0).any():
        raise ValueError(
            f"Negative values: {column}"
        )

for column in performance_metrics:

    if not results[column].between(0, 1).all():
        raise ValueError(
            f"Invalid performance metric: {column}"
        )

for column in time_metrics:

    if (results[column] <= 0).any():
        raise ValueError(
            f"Invalid timing metric: {column}"
        )


# ==========================================
# 6. Validate parameter counts
# ==========================================

expected_parameters = {
    "distilbert": 66955010,
    "bert": 109483778,
    "roberta": 124647170
}

for model, count in expected_parameters.items():

    model_rows = results[
        results["model_key"] == model
    ]

    if not (model_rows["parameters"] == count).all():
        raise ValueError(
            f"Parameter count mismatch: {model}"
        )


# ==========================================
# 7. Check energy measurement coverage
# ==========================================

for phase in ["training", "inference"]:

    duration = results[f"{phase}_duration_seconds"]
    elapsed = results[f"{phase}_time_seconds"]

    if (duration <= 0).any():
        raise ValueError("Invalid energy duration.")

    results[f"{phase}_energy_coverage_pct"] = (
        duration / elapsed * 100
    )

    if not np.allclose(
        results[f"{phase}_energy_wh"],
        results[f"{phase}_combined_energy_j"] / 3600
    ):
        raise ValueError("Energy unit mismatch.")

    if not np.allclose(
        results[f"{phase}_average_power_w"],
        results[f"{phase}_combined_energy_j"] / duration
    ):
        raise ValueError("Average power mismatch.")


# ==========================================
# 8. Check checkpoint availability
# ==========================================

expected_checkpoints = {
    f"{model}_{size}_{seed}"
    for model, size, seed in product(
        MODELS, SIZES, [777, 2027]
    )
}

expected_checkpoints.update({
    f"bert_5000_{seed}"
    for seed in SEEDS
})

expected_checkpoints.update({
    f"roberta_{size}_{seed}"
    for size, seed in product(SIZES, SEEDS)
})

expected_checkpoints.update({
    f"distilbert_5000_{seed}"
    for seed in SEEDS
})

expected_checkpoints.update({
    f"bert_2500_{seed}"
    for seed in SEEDS
})

results["checkpoint_available"] = results[
    "run_id"
].apply(
    lambda run_id: (
        CHECKPOINT_DIR / run_id / "config.json"
    ).is_file()
    and any(
        (CHECKPOINT_DIR / run_id).glob("*.safetensors")
    )
)

available_checkpoints = set(
    results.loc[
        results["checkpoint_available"], "run_id"
    ]
)

missing_checkpoints = (
    expected_checkpoints - available_checkpoints
)

if missing_checkpoints:
    raise FileNotFoundError(
        f"Missing checkpoints: {missing_checkpoints}"
    )


# ==========================================
# 9. Save combined experiment results
# ==========================================

results.to_csv(
    OUTPUT_DIR / "all_experiments.csv",
    index=False
)


# ==========================================
# 10. Statistical aggregation
# ==========================================

grouped = results.groupby(
    ["model_key", "train_size"]
)

counts = grouped.size()

if (
    len(counts) != N_CONFIGURATIONS
    or not (counts == N_RUNS).all()
):
    raise ValueError(
        f"Each configuration must contain {N_RUNS} experiments."
    )

summary = grouped[metrics].agg(
    ["mean", "std", "min", "max"]
)

summary.columns = [
    f"{metric}_{statistic}"
    for metric, statistic in summary.columns
]

summary = summary.reset_index()

summary["n_runs"] = N_RUNS

summary["parameters"] = summary[
    "model_key"
].map(expected_parameters)

summary.to_csv(
    OUTPUT_DIR / "statistical_summary.csv",
    index=False
)


# ==========================================
# 11. Select best validation configurations
# ==========================================

best_indices = summary.groupby(
    "model_key"
)["f1_macro_mean"].idxmax()

best_configurations = summary.loc[
    best_indices
].copy()

best_columns = [
    "model_key",
    "train_size",
    "n_runs",
    "accuracy_mean",
    "accuracy_std",
    "f1_macro_mean",
    "f1_macro_std",
    "training_time_seconds_mean",
    "training_combined_energy_j_mean"
]

best_configurations[best_columns].to_csv(
    OUTPUT_DIR / "best_configurations.csv",
    index=False
)


# ==========================================
# 12. Print final summary
# ==========================================

display_columns = [
    "model_key",
    "train_size",
    "accuracy_mean",
    "accuracy_std",
    "f1_macro_mean",
    "f1_macro_std",
    "training_time_seconds_mean",
    "training_combined_energy_j_mean",
    "training_observed_peak_mps_gib_mean"
]

print("\n===== DATA VALIDATION =====")
print("Total experiments:", len(results))
print("Configurations:", len(summary))
print("Experiments per configuration:", N_RUNS)
print("Available trained checkpoints:",
      len(available_checkpoints))

print("\n===== ENERGY COVERAGE =====")

print(
    results[
        [
            "training_energy_coverage_pct",
            "inference_energy_coverage_pct"
        ]
    ].describe().round(4)
)

print("\n===== STATISTICAL SUMMARY =====")

print(
    summary[display_columns]
    .round(4)
    .to_string(index=False)
)

print("\n===== BEST CONFIGURATIONS =====")

print(
    best_configurations[best_columns]
    .round(4)
    .to_string(index=False)
)

print("\n===== OUTPUT FILES =====")
print("analysis_results/all_experiments.csv")
print("analysis_results/statistical_summary.csv")
print("analysis_results/best_configurations.csv")

print("\nAnalysis completed successfully.")
