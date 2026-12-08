
from pathlib import Path

from itertools import product

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ==========================================
# 1. Configuration
# ==========================================

OUTPUT_DIR = Path("complexity_results")
OUTPUT_DIR.mkdir(exist_ok=True)

FIGURE_DIR = OUTPUT_DIR / "figures"
FIGURE_DIR.mkdir(exist_ok=True)

MODELS = ["distilbert", "bert", "roberta"]
SIZES = [1000, 2500, 5000]
SEEDS = [42, 123, 2026, 777, 2027]
N_RUNS = len(SEEDS)
N_EXPERIMENTS = len(MODELS) * len(SIZES) * N_RUNS

MODEL_NAMES = {
    "distilbert": "DistilBERT",
    "bert": "BERT",
    "roberta": "RoBERTa"
}

COLORS = {
    "distilbert": "#0072B2",
    "bert": "#D55E00",
    "roberta": "#009E73"
}

METRICS = {
    "training_time_seconds": "Training Time (s)",
    "inference_time_seconds": "Inference Time (s)",
    "training_combined_energy_j": "Training Energy (J)",
    "inference_combined_energy_j": "Inference Energy (J)",
    "training_peak_ram_gib": "Training Peak RSS (GiB)",
    "training_observed_peak_mps_gib":
        "Training Observed Peak MPS (GiB)",
    "inference_peak_ram_gib": "Inference Peak RSS (GiB)",
    "inference_observed_peak_mps_gib":
        "Inference Observed Peak MPS (GiB)"
}


# ==========================================
# 2. Load data
# ==========================================

summary = pd.read_csv(
    "analysis_results/statistical_summary.csv"
)

expected_configs = set(product(MODELS, SIZES))
actual_configs = set(zip(summary["model_key"], summary["train_size"]))

if len(summary) != len(expected_configs) or actual_configs != expected_configs:
    raise ValueError("Configuration mismatch in statistical summary.")

if not (summary["n_runs"] == N_RUNS).all():
    raise ValueError(f"Every configuration must contain {N_RUNS} runs.")

experiments = pd.read_csv("analysis_results/all_experiments.csv")
expected_runs = set(product(MODELS, SIZES, SEEDS))
actual_runs = set(zip(experiments["model_key"], experiments["train_size"], experiments["seed"]))

if len(experiments) != N_EXPERIMENTS or actual_runs != expected_runs:
    raise ValueError("Main experiment mismatch: expected all 45 runs.")

# Ensure the summary is consistent with the current experiment records.
grouped = experiments.groupby(["model_key", "train_size"])
keys = ["model_key", "train_size"]
ordered = summary.set_index(keys).sort_index()
for metric in [*METRICS, "f1_macro", "training_average_power_w", "inference_average_power_w"]:
    values = experiments[metric].to_numpy(dtype=float)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError(f"Invalid experiment values: {metric}")
    for stat in ["mean", "std"]:
        expected = grouped[metric].agg(stat).sort_index().to_numpy()
        observed = ordered[f"{metric}_{stat}"].to_numpy(dtype=float)
        if not np.allclose(observed, expected, rtol=1e-8, atol=1e-10):
            raise ValueError(f"Stale or inconsistent summary: {metric}_{stat}")

print("Statistical summary loaded successfully.")


# ==========================================
# 3. Power-law regression
# ==========================================

def fit_power_law(x, y):

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if np.any(x <= 0) or np.any(y <= 0):
        raise ValueError(
            "Power-law regression requires positive values."
        )

    log_x = np.log(x)
    log_y = np.log(y)

    exponent, intercept = np.polyfit(
        log_x,
        log_y,
        1
    )

    coefficient = np.exp(intercept)

    predicted_log = (
        intercept + exponent * log_x
    )

    ss_res = np.sum(
        (log_y - predicted_log) ** 2
    )

    ss_tot = np.sum(
        (log_y - log_y.mean()) ** 2
    )

    if ss_tot < 1e-15:
        r_squared = np.nan
    else:
        r_squared = 1 - ss_res / ss_tot

    return coefficient, exponent, r_squared


# ==========================================
# 4. Descriptive scaling classification
# ==========================================

def describe_scaling(exponent):

    if abs(exponent) <= 0.1:
        return "Approximately constant"

    if 0.9 <= exponent <= 1.1:
        return "Approximately linear"

    if exponent < -0.1:
        return "Decreasing observed trend"

    if exponent < 0.9:
        return "Sublinear observed trend"

    if exponent < 1.9:
        return "Superlinear observed trend"

    if exponent <= 2.1:
        return "Approximately quadratic"

    return "Above quadratic observed trend"


# ==========================================
# 5. Empirical scaling analysis
# ==========================================

scaling_results = []

for metric, ylabel in METRICS.items():

    fig, ax = plt.subplots(figsize=(6.5, 4.5))

    for model in MODELS:

        data = summary[
            summary["model_key"] == model
        ].sort_values("train_size")

        x = data["train_size"].to_numpy()

        y = data[
            f"{metric}_mean"
        ].to_numpy()

        std = data[
            f"{metric}_std"
        ].to_numpy()

        a, b, r_squared = fit_power_law(x, y)

        actual_ratio = y[-1] / y[0]

        scaling_results.append({
            "model_key": model,
            "metric": metric,
            "coefficient_a": a,
            "exponent_b": b,
            "log_scale_r_squared": r_squared,
            "value_at_1000": y[0],
            "value_at_2500": y[1],
            "value_at_5000": y[2],
            "dataset_growth_ratio": x[-1] / x[0],
            "observed_cost_growth_ratio": actual_ratio,
            "scaling_description": describe_scaling(b),
            "number_of_dataset_sizes": len(x)
        })

        # Measured values with standard deviations

        ax.errorbar(
            x,
            y,
            yerr=std,
            fmt="o",
            capsize=4,
            color=COLORS[model],
            label=f"{MODEL_NAMES[model]} measured"
        )

        # Fitted power-law curve

        x_fit = np.linspace(
            x.min(),
            x.max(),
            200
        )

        y_fit = a * x_fit ** b

        ax.plot(
            x_fit,
            y_fit,
            linestyle="--",
            color=COLORS[model],
            label=(
                f"{MODEL_NAMES[model]} fit "
                f"(b={0.0 if abs(b) < 0.0005 else b:.3f})"
            )
        )

    ax.set_xlabel("Training Dataset Size")
    ax.set_ylabel(ylabel)
    ax.set_title(f"Empirical Scaling: {ylabel}\nMean ± SD (n={N_RUNS})")

    ax.set_xticks([1000, 2500, 5000])
    ax.set_ylim(bottom=0)

    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, frameon=False)

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / f"{metric}_scaling.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        FIGURE_DIR / f"{metric}_scaling.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# 6. Save empirical scaling results
# ==========================================

scaling_df = pd.DataFrame(scaling_results)

scaling_df.to_csv(
    OUTPUT_DIR / "empirical_scaling.csv",
    index=False
)


# ==========================================
# 7. Normalized computational costs
# ==========================================

normalized = summary[
    ["model_key", "train_size"]
].copy()

EPOCHS = 2
VALIDATION_SIZE = 1000

normalized["training_seconds_per_sample_epoch"] = (
    summary["training_time_seconds_mean"]
    / (summary["train_size"] * EPOCHS)
)

normalized["training_joules_per_sample_epoch"] = (
    summary["training_combined_energy_j_mean"]
    / (summary["train_size"] * EPOCHS)
)

normalized["inference_ms_per_sample"] = (
    summary["inference_time_seconds_mean"]
    / VALIDATION_SIZE
    * 1000
)

normalized["inference_joules_per_sample"] = (
    summary["inference_combined_energy_j_mean"]
    / VALIDATION_SIZE
)

normalized["training_average_power_w"] = (
    summary["training_average_power_w_mean"]
)

normalized["inference_average_power_w"] = (
    summary["inference_average_power_w_mean"]
)

normalized.to_csv(
    OUTPUT_DIR / "normalized_costs.csv",
    index=False
)


# ==========================================
# 8. Same-size model comparisons
# ==========================================

comparisons = []

for size in [1000, 2500, 5000]:

    subset = summary[
        summary["train_size"] == size
    ]

    baseline = subset[
        subset["model_key"] == "distilbert"
    ].iloc[0]

    for model in ["bert", "roberta"]:

        row = subset[
            subset["model_key"] == model
        ].iloc[0]

        comparisons.append({
            "train_size": size,
            "model_key": model,
            "baseline": "distilbert",

            "training_time_ratio":
                row["training_time_seconds_mean"]
                / baseline["training_time_seconds_mean"],

            "training_energy_ratio":
                row["training_combined_energy_j_mean"]
                / baseline["training_combined_energy_j_mean"],

            "training_mps_memory_ratio":
                row["training_observed_peak_mps_gib_mean"]
                / baseline["training_observed_peak_mps_gib_mean"],

            "inference_time_ratio":
                row["inference_time_seconds_mean"]
                / baseline["inference_time_seconds_mean"],

            "f1_difference_percentage_points":
                (
                    row["f1_macro_mean"]
                    - baseline["f1_macro_mean"]
                ) * 100
        })

comparison_df = pd.DataFrame(comparisons)

comparison_df.to_csv(
    OUTPUT_DIR / "same_size_comparisons.csv",
    index=False
)


# ==========================================
# 9. Pareto efficiency analysis
# ==========================================

pareto = summary[[
    "model_key",
    "train_size",
    "f1_macro_mean",
    "training_time_seconds_mean",
    "training_combined_energy_j_mean",
    "training_observed_peak_mps_gib_mean"
]].copy()


def is_dominated(index, dataframe, cost_columns):

    current = dataframe.loc[index]

    for other_index, other in dataframe.iterrows():

        if index == other_index:
            continue

        no_worse_performance = (
            other["f1_macro_mean"]
            >= current["f1_macro_mean"]
        )

        no_worse_cost = all(
            other[col] <= current[col]
            for col in cost_columns
        )

        strictly_better = (
            other["f1_macro_mean"]
            > current["f1_macro_mean"]
            or any(
                other[col] < current[col]
                for col in cost_columns
            )
        )

        if (
            no_worse_performance
            and no_worse_cost
            and strictly_better
        ):
            return True

    return False


pareto["energy_pareto_efficient"] = [
    not is_dominated(
        index,
        pareto,
        ["training_combined_energy_j_mean"]
    )
    for index in pareto.index
]

pareto["time_pareto_efficient"] = [
    not is_dominated(
        index,
        pareto,
        ["training_time_seconds_mean"]
    )
    for index in pareto.index
]

pareto["multi_cost_pareto_efficient"] = [
    not is_dominated(
        index,
        pareto,
        [
            "training_time_seconds_mean",
            "training_combined_energy_j_mean",
            "training_observed_peak_mps_gib_mean"
        ]
    )
    for index in pareto.index
]

pareto.to_csv(
    OUTPUT_DIR / "pareto_analysis.csv",
    index=False
)


# ==========================================
# 10. Print results
# ==========================================

print("\n===== EMPIRICAL SCALING =====")

print(
    scaling_df[[
        "model_key",
        "metric",
        "exponent_b",
        "log_scale_r_squared",
        "observed_cost_growth_ratio",
        "scaling_description"
    ]].to_string(
        index=False,
        float_format=lambda x: f"{0.0 if abs(x) < 0.00005 else x:.4f}"
    )
)

print("\n===== NORMALIZED COSTS =====")

print(
    normalized.to_string(
        index=False,
        float_format=lambda x: f"{0.0 if abs(x) < 0.00005 else x:.4f}"
    )
)

print("\n===== SAME-SIZE COMPARISONS =====")

print(
    comparison_df.to_string(
        index=False,
        float_format=lambda x: f"{0.0 if abs(x) < 0.00005 else x:.4f}"
    )
)

print("\n===== PARETO ANALYSIS =====")

print(
    pareto.to_string(
        index=False,
        float_format=lambda x: f"{0.0 if abs(x) < 0.00005 else x:.4f}"
    )
)

print("\n===== OUTPUT FILES =====")
print("Main experiments:", len(experiments))
print("Seeds per configuration:", N_RUNS)
print("Scaling fits:", len(scaling_df))
print("Normalized cost rows:", len(normalized))
print("Same-size comparisons:", len(comparison_df))
print("Pareto configurations:", len(pareto))

for path in sorted(OUTPUT_DIR.glob("*.csv")):
    print(path)

print(
    "PNG figures:",
    len(list(FIGURE_DIR.glob("*.png")))
)

print(
    "PDF figures:",
    len(list(FIGURE_DIR.glob("*.pdf")))
)

print("\nEmpirical complexity analysis completed.")
print("No model training was performed.")
