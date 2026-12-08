from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ==========================================
# 1. Configuration
# ==========================================

OUTPUT_DIR = Path("figures")
OUTPUT_DIR.mkdir(exist_ok=True)

MODELS = ["distilbert", "bert", "roberta"]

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

MARKERS = {
    "distilbert": "o",
    "bert": "s",
    "roberta": "^"
}

LINESTYLES = {
    "distilbert": "-",
    "bert": "--",
    "roberta": "-."
}

SIZES = [1000, 2500, 5000]
SEEDS = [42, 123, 2026, 777, 2027]
N_RUNS = len(SEEDS)
N_CONFIGURATIONS = len(MODELS) * len(SIZES)
N_EXPERIMENTS = N_CONFIGURATIONS * N_RUNS
TEST_SAMPLES = 1000
N_TEST_RUNS = len(MODELS) * N_RUNS

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False
})


# ==========================================
# 2. Load experiment results
# ==========================================

summary = pd.read_csv(
    "analysis_results/statistical_summary.csv"
)

experiments = pd.read_csv(
    "analysis_results/all_experiments.csv"
)

best = pd.read_csv(
    "analysis_results/best_configurations.csv"
)

test_summary = pd.read_csv(
    "test_results/test_statistical_summary.csv"
)

confusion = pd.read_csv(
    "test_results/confusion_matrix_summary.csv"
)

test_runs = pd.read_csv("test_results/all_test_results.csv")

expected_configs = {(m, n) for m in MODELS for n in SIZES}
expected_runs = {(m, n, seed) for m in MODELS for n in SIZES for seed in SEEDS}

def require(condition, message):
    if not condition:
        raise ValueError(message)


def keys(frame, columns):
    return set(frame[columns].itertuples(index=False, name=None))


config_cols = ["model_key", "train_size"]
run_cols = config_cols + ["seed"]
require(len(summary) == N_CONFIGURATIONS and
        keys(summary, config_cols) == expected_configs,
        "Invalid statistical summary configurations.")
require(len(experiments) == N_EXPERIMENTS and
        keys(experiments, run_cols) == expected_runs,
        "Invalid experiment count or seed combinations.")
require((summary["n_runs"] == N_RUNS).all(),
        "Statistical summary must use five seeds.")
require(len(best) == len(MODELS) and
        set(best["model_key"]) == set(MODELS) and
        (best["n_runs"] == N_RUNS).all(),
        "Invalid best configurations.")
selected = keys(best, config_cols)
require(selected <= expected_configs, "Unknown selected configuration.")
require(len(test_summary) == len(MODELS) and
        keys(test_summary, config_cols) == selected and
        (test_summary["n_runs"] == N_RUNS).all(),
        "Invalid or outdated test summary.")
require(len(test_runs) == N_TEST_RUNS and
        keys(test_runs, run_cols) == {(m, n, seed) for m, n in selected for seed in SEEDS} and
        (test_runs["samples"] == TEST_SAMPLES).all(),
        "Invalid test runs or sample count.")
require(len(confusion) == len(MODELS) and
        keys(confusion, config_cols) == selected,
        "Invalid confusion matrix configurations.")

print("All analysis files loaded successfully.")


# ==========================================
# 3. Figure saving function
# ==========================================

generated = []


def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / f"{filename}.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        OUTPUT_DIR / f"{filename}.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)

    generated.append(filename)
    print(f"Saved: {filename}")


# ==========================================
# 4. Dataset-size comparison function
# ==========================================

def plot_scaling(
    metric,
    ylabel,
    title,
    filename,
    multiplier=1,
    ylim=None
):

    fig, ax = plt.subplots(figsize=(6.5, 4.5))

    for model in MODELS:

        data = summary[
            summary["model_key"] == model
        ].sort_values("train_size")

        ax.errorbar(
            data["train_size"],
            data[f"{metric}_mean"] * multiplier,
            yerr=data[f"{metric}_std"] * multiplier,
            label=MODEL_NAMES[model],
            color=COLORS[model],
            marker=MARKERS[model],
            linestyle=LINESTYLES[model],
            linewidth=1.8,
            markersize=6,
            capsize=4,
            elinewidth=1.2
        )

    ax.set_xlabel("Training Dataset Size")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{title}\nMean ± SD (n={N_RUNS})")

    ax.set_xticks(SIZES)

    if ylim is not None:
        ax.set_ylim(ylim)
    else:
        ax.set_ylim(bottom=0)

    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(frameon=False)

    save_figure(fig, filename)


# ==========================================
# 5. Time complexity
# ==========================================

plot_scaling(
    "training_time_seconds",
    "Training Time (s)",
    "Training Time vs. Dataset Size",
    "01_training_time"
)

plot_scaling(
    "inference_time_seconds",
    "Inference Time (s)",
    "Validation Inference Time vs. Training Size",
    "02_inference_time"
)


# ==========================================
# 6. Space complexity
# ==========================================

plot_scaling(
    "training_peak_ram_gib",
    "Peak Process RSS (GiB)",
    "Training RAM Usage vs. Dataset Size",
    "03_training_ram"
)

plot_scaling(
    "training_observed_peak_mps_gib",
    "Observed Peak MPS Memory (GiB)",
    "Training MPS Memory vs. Dataset Size",
    "04_training_mps"
)

plot_scaling(
    "inference_peak_ram_gib",
    "Peak Process RSS (GiB)",
    "Inference RAM Usage vs. Training Size",
    "05_inference_ram"
)

plot_scaling(
    "inference_observed_peak_mps_gib",
    "Observed Peak MPS Memory (GiB)",
    "Inference MPS Memory vs. Training Size",
    "06_inference_mps"
)


# ==========================================
# 7. Energy complexity
# ==========================================

plot_scaling(
    "training_combined_energy_j",
    "Training Energy (J)",
    "Training Energy vs. Dataset Size",
    "07_training_energy"
)

plot_scaling(
    "inference_combined_energy_j",
    "Inference Energy (J)",
    "Inference Energy vs. Training Size",
    "08_inference_energy"
)


# ==========================================
# 8. Classification performance
# ==========================================

plot_scaling(
    "accuracy",
    "Validation Accuracy (%)",
    "Accuracy vs. Dataset Size",
    "09_validation_accuracy",
    multiplier=100,
    ylim=(85, 100)
)

plot_scaling(
    "f1_macro",
    "Validation Macro F1 (%)",
    "Macro F1 vs. Dataset Size",
    "10_validation_f1",
    multiplier=100,
    ylim=(85, 100)
)


# ==========================================
# 9. Model parameter counts
# ==========================================

fig, ax = plt.subplots(figsize=(6.0, 4.5))

parameters = []

for model in MODELS:

    values = experiments.loc[
        experiments["model_key"] == model,
        "parameters"
    ].unique()

    assert len(values) == 1

    parameters.append(values[0] / 1e6)

bars = ax.bar(
    [MODEL_NAMES[m] for m in MODELS],
    parameters,
    color=[COLORS[m] for m in MODELS],
    width=0.55
)

ax.bar_label(
    bars,
    fmt="%.2f M",
    padding=4
)

ax.set_ylabel("Parameters (Millions)")
ax.set_title("Model Parameter Counts")
ax.set_ylim(0, max(parameters) * 1.2)
ax.grid(axis="y", alpha=0.25)

save_figure(fig, "11_parameter_count")


# ==========================================
# 10. Validation vs. independent test
# ==========================================

fig, ax = plt.subplots(figsize=(6.5, 4.5))

x = np.arange(len(MODELS))
width = 0.32

validation_means = []
validation_stds = []

test_means = []
test_stds = []

labels = []

for model in MODELS:

    val = best[
        best["model_key"] == model
    ].iloc[0]

    test = test_summary[
        test_summary["model_key"] == model
    ].iloc[0]

    assert val["train_size"] == test["train_size"]

    validation_means.append(
        val["f1_macro_mean"] * 100
    )

    validation_stds.append(
        val["f1_macro_std"] * 100
    )

    test_means.append(
        test["f1_macro_mean"] * 100
    )

    test_stds.append(
        test["f1_macro_std"] * 100
    )

    labels.append(
        f"{MODEL_NAMES[model]}\n"
        f"N={int(val['train_size'])}"
    )

ax.bar(
    x - width / 2,
    validation_means,
    width,
    yerr=validation_stds,
    capsize=4,
    label="Validation",
    color="#0072B2"
)

ax.bar(
    x + width / 2,
    test_means,
    width,
    yerr=test_stds,
    capsize=4,
    label="Independent Test",
    color="#E69F00"
)

ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("Macro F1 (%)")
ax.set_title(f"Validation and Independent Test Performance\nMean ± SD (n={N_RUNS})")
ax.set_ylim(0, 100)
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.25)

save_figure(fig, "12_validation_vs_test")


# ==========================================
# 11. Confusion matrices
# ==========================================

for model in MODELS:

    row = confusion[
        confusion["model_key"] == model
    ].iloc[0]

    matrix = np.array([
        [
            row["true_negative"],
            row["false_positive"]
        ],
        [
            row["false_negative"],
            row["true_positive"]
        ]
    ], dtype=int)

    require(matrix.sum() == TEST_SAMPLES * N_RUNS,
            f"Invalid confusion matrix total: {model}")
    require((matrix.sum(axis=1) == TEST_SAMPLES * N_RUNS // 2).all(),
            f"Invalid confusion matrix class counts: {model}")

    normalized = (
        matrix / matrix.sum(axis=1, keepdims=True)
    ) * 100

    fig, ax = plt.subplots(figsize=(4.8, 4.2))

    image = ax.imshow(
        normalized,
        cmap="Blues",
        vmin=0,
        vmax=100
    )

    for i in range(2):
        for j in range(2):

            ax.text(
                j,
                i,
                f"{matrix[i, j]}\n"
                f"({normalized[i, j]:.1f}%)",
                ha="center",
                va="center",
                fontsize=12,
                color=(
                    "white"
                    if normalized[i, j] > 50
                    else "black"
                )
            )

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(["Negative", "Positive"])
    ax.set_yticklabels(["Negative", "Positive"])

    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")

    ax.set_title(
        f"{MODEL_NAMES[model]} Confusion Matrix\n"
        f"{N_RUNS} seeds, same {TEST_SAMPLES:,} test reviews"
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Row Percentage (%)"
    )

    save_figure(
        fig,
        f"13_confusion_{model}"
    )


# ==========================================
# 12. Performance-cost trade-offs
# ==========================================

def plot_tradeoff(
    cost_metric,
    xlabel,
    title,
    filename
):

    fig, ax = plt.subplots(figsize=(7, 5))

    for model in MODELS:

        data = summary[
            summary["model_key"] == model
        ].sort_values("train_size")

        ax.errorbar(
            data[f"{cost_metric}_mean"],
            data["f1_macro_mean"] * 100,
            xerr=data[f"{cost_metric}_std"],
            yerr=data["f1_macro_std"] * 100,
            color=COLORS[model],
            marker=MARKERS[model],
            linestyle="none",
            markersize=7,
            capsize=3,
            label=MODEL_NAMES[model]
        )

        for _, row in data.iterrows():

            ax.annotate(
                f"N={int(row['train_size'])}",
                (
                    row[f"{cost_metric}_mean"],
                    row["f1_macro_mean"] * 100
                ),
                xytext={"distilbert": (6, -12), "bert": (6, 7), "roberta": (-6, 9)}[model],
                ha="right" if model == "roberta" else "left",
                textcoords="offset points",
                fontsize=8
            )

    ax.margins(x=0.15, y=0.15)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Validation Macro F1 (%)")
    ax.set_title(f"{title}\nMean ± SD (n={N_RUNS})")
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(frameon=False)

    save_figure(fig, filename)


plot_tradeoff(
    "training_combined_energy_j",
    "Training Energy (J)",
    "Performance-Energy Trade-off",
    "14_f1_vs_energy"
)

plot_tradeoff(
    "training_time_seconds",
    "Training Time (s)",
    "Performance-Time Trade-off",
    "15_f1_vs_training_time"
)


# ==========================================
# 13. Final output
# ==========================================

require(len(generated) == 17 and len(set(generated)) == 17,
        "Expected 17 distinct figures.")

print("\n===== VISUALIZATION SUMMARY =====")
print("Main experiments:", N_EXPERIMENTS)
print("Seeds per configuration:", N_RUNS)
print("Test evaluations:", N_TEST_RUNS)

print(
    "PNG figures:",
    len(generated)
)

print(
    "PDF figures:",
    len(generated)
)

print(
    "Output directory:",
    OUTPUT_DIR.resolve()
)

print("\nAll visualizations completed successfully.")
print("No model training was performed.")
