# Experimental Analysis of Transformer Models

## Project Overview

This project investigates the time, space, energy, and classification performance of Transformer-based models for binary sentiment classification.

The study was conducted as a term project for the CSE303 Algorithm Analysis course at Istanbul Health and Technology University.

## Research Objectives

- Compare the computational costs of three Transformer architectures.
- Investigate the effect of training dataset size on model performance.
- Measure training and inference time, memory usage, and energy consumption separately.
- Compare theoretical computational complexity with empirical measurements.
- Analyze performance–cost trade-offs using Pareto efficiency.

## Models

| Model | Encoder Layers | Hidden Dimension | Attention Heads | Parameters |
|---|---:|---:|---:|---:|
| DistilBERT | 6 | 768 | 12 | 66.96M |
| BERT | 12 | 768 | 12 | 109.48M |
| RoBERTa | 12 | 768 | 12 | 124.65M |

## Dataset

The Amazon Polarity dataset was obtained from Hugging Face:

https://huggingface.co/datasets/fancyzhx/amazon_polarity

The task is binary sentiment classification, where:

- Label 0: Negative sentiment
- Label 1: Positive sentiment

Balanced training subsets containing 1,000, 2,500, and 5,000 examples were constructed. Separate validation and test sets contain 1,000 examples each.

Exact normalized-text overlap checks were performed between dataset partitions.

The generated dataset files are excluded from this repository and can be recreated using the provided preprocessing scripts.

## Experimental Configuration

| Setting | Value |
|---|---|
| Training dataset sizes | 1,000 / 2,500 / 5,000 |
| Validation samples | 1,000 |
| Independent test samples | 1,000 |
| Epochs | 2 |
| Batch size | 4 |
| Maximum sequence length | 256 |
| Learning rate | 2e-5 |
| Optimizer | AdamW |
| Random seeds | 42, 123, 2026, 777, 2027 |
| Main experiments | 45 |
| Independent test evaluations | 15 |
| Energy sampling interval | 500 ms |

Results are reported as mean ± sample standard deviation across five random seeds.

## Hardware and Software

Experiments were conducted on the following platform:

- MacBook Pro with Apple M2 Pro
- 10-core CPU
- 16-core GPU
- 16 GB unified memory
- macOS 27.2.1
- Python 3.13.7
- PyTorch 2.15.0
- Transformers 5.24.0
- Apple Metal Performance Shaders (MPS)

The software environment was documented after the initial experiments and before the additional runs. Exact package versions are provided in `requirements.txt`.

## Installation

Clone the repository and navigate to its root directory.

Create a Python virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The original profiling implementation requires macOS, Apple Silicon, MPS support, and access to the `powermetrics` utility.

## Reproducing the Experiments

### Step 1: Dataset preparation

Run the preprocessing scripts in the following order:

```bash
python 1.py
python 2.py
python 3.py
python 4.py
python 5.py
python 15.py
```

### Step 2: Model training

The main experiment script is `13.py`.

Example:

```bash
sudo -v
python 13.py --model distilbert --size 1000 --seed 42
```

Supported model arguments:

- `distilbert`
- `bert`
- `roberta`

Supported training sizes:

- `1000`
- `2500`
- `5000`

Each configuration is evaluated using all five random seeds.

For a complete reproduction, execute all 45 model, dataset-size, and seed combinations.

Use a separate working copy when reproducing training experiments to avoid overwriting the original experimental records.

### Step 3: Statistical analysis

```bash
python 18.py
```

This script validates experimental records, calculates summary statistics, and selects the best training configuration for each model using mean validation macro F1.

### Step 4: Independent test evaluation

```bash
python 20.py
```

The five checkpoints corresponding to each validation-selected configuration are evaluated on the same independent test dataset.

Model checkpoints are not distributed with this repository due to their size. They must be generated through model training before test evaluation.

The test output directory must not contain previous test CSV files when running a new evaluation.

### Step 5: Visualization and complexity analysis

```bash
python 21.py
python 22.py
python 23.py
```

These scripts generate academic figures, empirical scaling estimates, normalized computational costs, Pareto analysis, and publication-ready tables.

## Main Experimental Results

### Independent Test Performance

| Model | Training Size | Accuracy (%) | Macro F1 (%) | Inference Time (ms/sample) |
|---|---:|---:|---:|---:|
| DistilBERT | 5000 | 91.28 ± 1.18 | 91.26 ± 1.21 | 6.927 |
| BERT | 2500 | 92.70 ± 0.96 | 92.70 ± 0.96 | 13.071 |
| RoBERTa | 2500 | 93.68 ± 0.87 | 93.68 ± 0.87 | 12.881 |

### Key Findings

- RoBERTa achieves the highest mean validation and independent test macro F1 among the selected configurations.
- DistilBERT requires less training time, energy, and observed MPS memory at equal training sizes.
- Training time and energy exhibit approximately linear scaling within the investigated dataset-size range.
- Observed accelerator memory remains approximately constant when batch size and sequence length are fixed.
- Increasing the training dataset size does not necessarily improve classification performance.
- Pareto analysis identifies favorable performance–cost configurations.

## Energy Measurement Methodology

Energy consumption is estimated using Apple's `powermetrics` utility.

Combined CPU, GPU, and ANE power measurements are integrated over the actual sampling intervals.

Average sampled power is calculated by dividing accumulated energy by the total sampled duration.

These measurements represent estimated system-level component energy rather than process-exclusive or wall-socket energy consumption.

## Repository Structure

```text
NLP_Proje/
├── 1.py - 23.py
├── energy_monitor.py
├── checkpoint_manager.py
├── test_evaluator.py
├── sudo_keepalive.py
├── requirements.txt
├── experiment_results/
├── energy_logs/
├── analysis_results/
├── test_results/
├── complexity_results/
├── publication_tables/
├── figures/
├── report/
├── .gitignore
└── README.md
```

The numbered scripts include data preparation, pilot experiments, measurement utilities, the main experimental workflow, and result analysis.

## Limitations

- Experiments were conducted on a single hardware platform.
- Only three training dataset sizes were investigated.
- Energy estimates may include background system activity.
- Observed memory measurements may miss transient allocation peaks.
- Empirical scaling estimates are descriptive and do not constitute mathematical proof of asymptotic complexity.
- Pareto comparisons are based on mean measurements rather than statistical significance.

## Academic Report

The accompanying research paper is available in the `report/` directory.

## Contributors

- Zeynep Sümeyra Altın
- Hüseyin Gürses
- Mehmet Çolaker

Department of Software Engineering  
Istanbul Health and Technology University

CSE303 — Algorithm Analysis  
Academic Year 2026–2027