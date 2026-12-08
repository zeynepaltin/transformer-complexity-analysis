
from pathlib import Path

import pandas as pd
import numpy as np


# ==========================================
# 1. Configuration
# ==========================================

OUTPUT_DIR = Path("publication_tables")
OUTPUT_DIR.mkdir(exist_ok=True)

MODEL_NAMES = {
    "distilbert": "DistilBERT",
    "bert": "BERT",
    "roberta": "RoBERTa"
}

MODEL_ORDER = [
    "distilbert",
    "bert",
    "roberta"
]


# ==========================================
# 2. Load analysis files
# ==========================================

summary = pd.read_csv(
    "analysis_results/statistical_summary.csv"
)

experiments = pd.read_csv(
    "analysis_results/all_experiments.csv"
)

test_summary = pd.read_csv(
    "test_results/test_statistical_summary.csv"
)

scaling = pd.read_csv(
    "complexity_results/empirical_scaling.csv"
)

comparisons = pd.read_csv(
    "complexity_results/same_size_comparisons.csv"
)

pareto = pd.read_csv(
    "complexity_results/pareto_analysis.csv"
)

assert len(summary) == 9
assert len(experiments) == 45
assert len(test_summary) == 3
assert len(scaling) == 24
assert len(comparisons) == 6
assert len(pareto) == 9

assert (summary["n_runs"] == 5).all()
assert (test_summary["n_runs"] == 5).all()

SEEDS = {42, 123, 2026, 777, 2027}
SIZES = {1000, 2500, 5000}
expected = {(m, n, seed) for m in MODEL_ORDER for n in SIZES for seed in SEEDS}
actual = set(experiments[["model_key", "train_size", "seed"]].itertuples(index=False, name=None))
if actual != expected or experiments["run_id"].duplicated().any():
    raise ValueError("Main experiment combinations mismatch.")
expected_configs = {(m, n) for m in MODEL_ORDER for n in SIZES}
for name, frame in [("summary", summary), ("pareto", pareto)]:
    if set(frame[["model_key", "train_size"]].itertuples(index=False, name=None)) != expected_configs:
        raise ValueError(f"Invalid configurations: {name}")
test_runs = pd.read_csv("test_results/all_test_results.csv")
selected = {("distilbert", 5000), ("bert", 2500), ("roberta", 2500)}
expected_tests = {(m, n, seed) for m, n in selected for seed in SEEDS}
if len(test_runs) != 15 or set(test_runs[["model_key", "train_size", "seed"]].itertuples(index=False, name=None)) != expected_tests:
    raise ValueError("Independent test combinations mismatch.")
if set(test_summary[["model_key", "train_size"]].itertuples(index=False, name=None)) != selected:
    raise ValueError("Test summary configurations mismatch.")
for col in ["accuracy", "f1_macro", "training_time_seconds", "training_combined_energy_j", "training_observed_peak_mps_gib"]:
    means = experiments.groupby(["model_key", "train_size"])[col].mean()
    reported = summary.set_index(["model_key", "train_size"])[col + "_mean"].reindex(means.index)
    if not np.allclose(means, reported, rtol=1e-9, atol=1e-12):
        raise ValueError(f"Stale main summary: {col}")
for col in ["accuracy", "f1_macro", "inference_time_seconds"]:
    means = test_runs.groupby(["model_key", "train_size"])[col].mean()
    reported = test_summary.set_index(["model_key", "train_size"])[col + "_mean"].reindex(means.index)
    if not np.allclose(means, reported, rtol=1e-9, atol=1e-12):
        raise ValueError(f"Stale test summary: {col}")
for _, row in scaling.iterrows():
    data = summary.loc[summary["model_key"] == row["model_key"]].sort_values("train_size")
    values = data[row["metric"] + "_mean"].to_numpy()
    if not np.allclose(values, [row["value_at_1000"], row["value_at_2500"], row["value_at_5000"]], rtol=1e-9, atol=1e-12):
        raise ValueError("Stale empirical scaling results.")
for col in ["f1_macro_mean", "training_time_seconds_mean", "training_combined_energy_j_mean", "training_observed_peak_mps_gib_mean"]:
    a = summary.set_index(["model_key", "train_size"])[col].sort_index()
    b = pareto.set_index(["model_key", "train_size"])[col].reindex(a.index)
    if not np.allclose(a, b, rtol=1e-9, atol=1e-12):
        raise ValueError(f"Stale Pareto results: {col}")
print("All required analysis files loaded.")


def format_exponent(value):
    formatted = f"{value:.4f}"
    return "0.0000" if formatted == "-0.0000" else formatted



# ==========================================
# 3. Helper functions
# ==========================================

def sort_models(df):

    df = df.copy()

    df["_order"] = df["model_key"].map({
        model: i
        for i, model in enumerate(MODEL_ORDER)
    })

    columns = ["_order"]

    if "train_size" in df.columns:
        columns.append("train_size")

    return (
        df.sort_values(columns)
        .drop(columns="_order")
        .reset_index(drop=True)
    )


def mean_std(
    row,
    metric,
    decimals=2,
    multiplier=1
):

    mean = row[f"{metric}_mean"] * multiplier

    std = row[f"{metric}_std"] * multiplier

    return (
        f"{mean:.{decimals}f}"
        f" ± "
        f"{std:.{decimals}f}"
    )


tables = {}


def save_table(df, filename, title):

    csv_path = OUTPUT_DIR / f"{filename}.csv"

    tex_path = OUTPUT_DIR / f"{filename}.tex"

    df.to_csv(csv_path, index=False)

    latex_df = df.copy()

    # Use LaTeX math notation for plus/minus.

    for column in latex_df.columns:

        latex_df[column] = latex_df[column].map(
            lambda value:
                str(value).replace(
                    "±", r"$\pm$"
                )
        )

    latex = latex_df.to_latex(
        index=False,
        escape=False,
        caption=title,
        label=f"tab:{filename}"
    )

    # Escape percentage signs in headings.

    latex = latex.replace("%", r"\%")

    tex_path.write_text(
        latex,
        encoding="utf-8"
    )

    tables[filename] = {
        "title": title,
        "dataframe": df
    }

    print(f"\n===== {title} =====")
    print(df.to_string(index=False))
    print(f"Saved: {csv_path}")
    print(f"Saved: {tex_path}")


summary = sort_models(summary)
test_summary = sort_models(test_summary)
comparisons = sort_models(comparisons)
pareto = sort_models(pareto)


# ==========================================
# 4. Table I: Model architectures
# ==========================================

architecture_info = {
    "distilbert": {
        "Layers": 6,
        "Hidden dimension": 768,
        "Attention heads": 12
    },
    "bert": {
        "Layers": 12,
        "Hidden dimension": 768,
        "Attention heads": 12
    },
    "roberta": {
        "Layers": 12,
        "Hidden dimension": 768,
        "Attention heads": 12
    }
}

rows = []

for model in MODEL_ORDER:

    parameters = experiments.loc[
        experiments["model_key"] == model,
        "parameters"
    ].unique()

    assert len(parameters) == 1

    rows.append({
        "Model": MODEL_NAMES[model],
        **architecture_info[model],
        "Parameters (M)": (
            f"{parameters[0] / 1e6:.2f}"
        )
    })

save_table(
    pd.DataFrame(rows),
    "table_01_architectures",
    "Model Architecture Comparison"
)


# ==========================================
# 5. Table II: Experimental settings
# ==========================================

settings = pd.DataFrame([
    ["Task", "Binary sentiment classification"],
    ["Dataset", "Amazon Polarity"],
    ["Training sizes", "1000, 2500, 5000"],
    ["Validation samples", "1000"],
    ["Independent test samples", "1000"],
    ["Class distribution", "Balanced (50/50)"],
    ["Epochs", "2"],
    ["Batch size", "4"],
    ["Maximum sequence length", "256"],
    ["Learning rate", "2e-5"],
    ["Optimizer", "AdamW"],
    ["Random seeds", "42, 123, 2026, 777, 2027"],
    ["Main experiments", "45"],
    ["Test evaluations", "15"],
    ["Device", "Apple MPS"],
    ["Energy sampling interval", "500 ms"]
], columns=["Setting", "Value"])

save_table(
    settings,
    "table_02_settings",
    "Experimental Settings"
)


# ==========================================
# 6. Table III: Validation performance
# ==========================================

rows = []

for _, row in summary.iterrows():

    rows.append({
        "Model": MODEL_NAMES[row["model_key"]],
        "N": int(row["train_size"]),

        "Accuracy (%)": mean_std(
            row, "accuracy", multiplier=100
        ),

        "Precision (%)": mean_std(
            row, "precision_macro", multiplier=100
        ),

        "Recall (%)": mean_std(
            row, "recall_macro", multiplier=100
        ),

        "Macro F1 (%)": mean_std(
            row, "f1_macro", multiplier=100
        ),

        "Loss": mean_std(
            row, "validation_loss", decimals=4
        )
    })

save_table(
    pd.DataFrame(rows),
    "table_03_validation",
    "Validation Classification Performance"
)


# ==========================================
# 7. Table IV: Training costs
# ==========================================

rows = []

for _, row in summary.iterrows():

    rows.append({
        "Model": MODEL_NAMES[row["model_key"]],
        "N": int(row["train_size"]),

        "Time (s)": mean_std(
            row, "training_time_seconds"
        ),

        "Energy (J)": mean_std(
            row,
            "training_combined_energy_j",
            decimals=1
        ),

        "Peak RSS (GiB)": mean_std(
            row,
            "training_peak_ram_gib",
            decimals=3
        ),

        "Peak MPS (GiB)": mean_std(
            row,
            "training_observed_peak_mps_gib",
            decimals=3
        ),

        "Power (W)": mean_std(
            row,
            "training_average_power_w"
        )
    })

save_table(
    pd.DataFrame(rows),
    "table_04_training_costs",
    "Training Computational Costs"
)


# ==========================================
# 8. Table V: Inference costs
# ==========================================

rows = []

for _, row in summary.iterrows():

    rows.append({
        "Model": MODEL_NAMES[row["model_key"]],
        "N": int(row["train_size"]),

        "Time (s)": mean_std(
            row,
            "inference_time_seconds"
        ),

        "Time/sample (ms)": mean_std(
            row,
            "inference_ms_per_sample"
        ),

        "Energy (J)": mean_std(
            row,
            "inference_combined_energy_j"
        ),

        "Peak RSS (GiB)": mean_std(
            row,
            "inference_peak_ram_gib",
            decimals=3
        ),

        "Peak MPS (GiB)": mean_std(
            row,
            "inference_observed_peak_mps_gib",
            decimals=3
        )
    })

save_table(
    pd.DataFrame(rows),
    "table_05_inference_costs",
    "Validation Inference Computational Costs"
)


# ==========================================
# 9. Table VI: Independent test performance
# ==========================================

rows = []

for _, row in test_summary.iterrows():

    rows.append({
        "Model": MODEL_NAMES[row["model_key"]],
        "N": int(row["train_size"]),

        "Accuracy (%)": mean_std(
            row, "accuracy", multiplier=100
        ),

        "Precision (%)": mean_std(
            row, "precision_macro", multiplier=100
        ),

        "Recall (%)": mean_std(
            row, "recall_macro", multiplier=100
        ),

        "Macro F1 (%)": mean_std(
            row, "f1_macro", multiplier=100
        ),

        "Loss": mean_std(
            row, "loss", decimals=4
        ),

        "Time/sample (ms)": mean_std(
            row, "inference_ms_per_sample"
        )
    })

save_table(
    pd.DataFrame(rows),
    "table_06_test_performance",
    "Independent Test Performance"
)


# ==========================================
# 10. Table VII: Empirical complexity
# ==========================================

metric_names = {
    "training_time_seconds": "Training time",
    "inference_time_seconds": "Inference time",
    "training_combined_energy_j": "Training energy",
    "inference_combined_energy_j": "Inference energy",
    "training_peak_ram_gib": "Training RSS",
    "training_observed_peak_mps_gib": "Training MPS",
    "inference_peak_ram_gib": "Inference RSS",
    "inference_observed_peak_mps_gib": "Inference MPS"
}

rows = []

for metric, name in metric_names.items():

    result = {"Metric": name}

    for model in MODEL_ORDER:

        row = scaling[
            (scaling["metric"] == metric)
            & (scaling["model_key"] == model)
        ].iloc[0]

        result[MODEL_NAMES[model]] = (
            format_exponent(row["exponent_b"])
        )

    rows.append(result)

save_table(
    pd.DataFrame(rows),
    "table_07_complexity",
    "Empirical Power-Law Scaling Exponents"
)


# ==========================================
# 11. Table VIII: Same-size trade-offs
# ==========================================

rows = []

for _, row in comparisons.iterrows():

    rows.append({
        "Model": MODEL_NAMES[row["model_key"]],
        "N": int(row["train_size"]),

        "Time ratio": (
            f"{row['training_time_ratio']:.3f}"
        ),

        "Energy ratio": (
            f"{row['training_energy_ratio']:.3f}"
        ),

        "MPS ratio": (
            f"{row['training_mps_memory_ratio']:.3f}"
        ),

        "Inference ratio": (
            f"{row['inference_time_ratio']:.3f}"
        ),

        "F1 difference (pp)": (
            f"{row['f1_difference_percentage_points']:+.3f}"
        )
    })

save_table(
    pd.DataFrame(rows),
    "table_08_tradeoffs",
    "Same-Size Comparisons Relative to DistilBERT"
)


# ==========================================
# 12. Table IX: Pareto efficiency
# ==========================================

rows = []

for _, row in pareto.iterrows():

    rows.append({
        "Model": MODEL_NAMES[row["model_key"]],
        "N": int(row["train_size"]),

        "Macro F1 (%)": (
            f"{row['f1_macro_mean'] * 100:.2f}"
        ),

        "Energy (J)": (
            f"{row['training_combined_energy_j_mean']:.1f}"
        ),

        "Time (s)": (
            f"{row['training_time_seconds_mean']:.2f}"
        ),

        "Energy efficient": (
            "Yes"
            if row["energy_pareto_efficient"]
            else "No"
        ),

        "Time efficient": (
            "Yes"
            if row["time_pareto_efficient"]
            else "No"
        ),

        "Multi-cost efficient": (
            "Yes"
            if row["multi_cost_pareto_efficient"]
            else "No"
        )
    })

save_table(
    pd.DataFrame(rows),
    "table_09_pareto",
    "Pareto Efficiency of Model Configurations"
)


# ==========================================
# 13. Combined readable report
# ==========================================

report_lines = [
    "FINAL PUBLICATION TABLES",
    "=" * 80,
    "",
    "All performance and cost uncertainties",
    "are reported as mean ± sample standard deviation.",
    "",
    "Main experiments: 45",
    "Independent test evaluations: 15",
    ""
]

for filename, table in tables.items():

    report_lines.extend([
        "=" * 80,
        table["title"],
        "=" * 80,
        table["dataframe"].to_string(index=False),
        ""
    ])

report_lines.extend([
    "METHODOLOGICAL NOTES",
    "=" * 80,

    "1. Error terms represent standard deviations "
    "across five random seeds.",

    "2. Inference workload is fixed at 1000 samples.",

    "3. Energy represents sampled system-level "
    "CPU, GPU and ANE energy, not wall-socket energy.",

    "4. MPS memory represents observed allocated "
    "memory on a unified-memory architecture.",

    "5. Empirical exponents are estimated from "
    "three training dataset sizes.",

    "6. Pareto efficiency is based on mean values, "
    "not statistical significance.",

    "7. Six main experiments were repeated "
    "to obtain corresponding trained checkpoints.",

    "8. Original measurements were archived.",

    "9. Independent test evaluation was performed "
    "only on validation-selected configurations.",

    "10. Test inference timing was collected "
    "without the main energy-monitoring procedure.",
    "11. The same 1000 test examples are evaluated by five checkpoints per selected configuration; these are not 5000 unique examples.",
    "12. Average power is energy divided by sampled duration for each run; the reported power mean is an unweighted mean across seeds."
])

report_path = OUTPUT_DIR / "publication_summary.txt"

report_path.write_text(
    "\n".join(report_lines),
    encoding="utf-8"
)


# ==========================================
# 14. Final validation
# ==========================================

assert len(tables) == 9

print("\n===== PUBLICATION SUMMARY =====")

print("Main experiments:", len(experiments))
print("Seeds per configuration:", len(SEEDS))
print("Independent test evaluations:", len(test_runs))
print("Tables generated:", len(tables))

print(
    "CSV files:",
    len(list(OUTPUT_DIR.glob("*.csv")))
)

print(
    "LaTeX files:",
    len(list(OUTPUT_DIR.glob("*.tex")))
)

print("Combined report:", report_path)

print("Output directory:", OUTPUT_DIR.resolve())

print("\nPublication tables completed successfully.")
print("No model training was performed.")
