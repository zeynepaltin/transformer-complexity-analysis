
import os
import time
import random
import argparse
import psutil
import numpy as np
import pandas as pd
import torch
from checkpoint_manager import save_checkpoint
import subprocess

from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from energy_monitor import EnergyMonitor

# =========================
# 1. EXPERIMENT ARGUMENTS
# =========================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--model",
    choices=["distilbert", "bert", "roberta"],
    required=True
)

parser.add_argument(
    "--size",
    type=int,
    choices=[1000, 2500, 5000],
    required=True
)

parser.add_argument(
    "--seed",
    type=int,
    default=42
)

args = parser.parse_args()

MODELS = {
    "distilbert": "distilbert-base-uncased",
    "bert": "bert-base-uncased",
    "roberta": "roberta-base"
}

MODEL_NAME = MODELS[args.model]
TRAIN_FILE = f"train_{args.size}.csv"
SEED = args.seed

MAX_LENGTH = 256
BATCH_SIZE = 4
EPOCHS = 2
LEARNING_RATE = 2e-5

RUN_ID = f"{args.model}_{args.size}_{SEED}"

Path("energy_logs").mkdir(exist_ok=True)
Path("experiment_results").mkdir(exist_ok=True)

RESULT_FILE = Path(
    f"experiment_results/{RUN_ID}.csv"
)

if RESULT_FILE.exists():
    raise FileExistsError(
        f"Experiment already exists: {RESULT_FILE}"
    )

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if not torch.backends.mps.is_available():
    raise RuntimeError("MPS is not available.")

device = torch.device("mps")

print("Device:", device)
print("Experiment:", RUN_ID)

# =========================
# 2. DATASET
# =========================

train_df = pd.read_csv(TRAIN_FILE)
val_df = pd.read_csv("validation.csv")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

class ReviewDataset(Dataset):

    def __init__(self, dataframe):

        self.texts = (
            dataframe["text"].fillna("").tolist()
        )

        self.labels = (
            dataframe["label"].astype(int).tolist()
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):

        encoded = tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=MAX_LENGTH,
            padding="max_length",
            return_tensors="pt"
        )

        return {
            "input_ids":
                encoded["input_ids"].squeeze(0),

            "attention_mask":
                encoded["attention_mask"].squeeze(0),

            "labels":
                torch.tensor(
                    self.labels[idx],
                    dtype=torch.long
                )
        }

train_loader = DataLoader(
    ReviewDataset(train_df),
    batch_size=BATCH_SIZE,
    shuffle=True,
    generator=torch.Generator().manual_seed(SEED)
)

val_loader = DataLoader(
    ReviewDataset(val_df),
    batch_size=BATCH_SIZE,
    shuffle=False
)

# =========================
# 3. MODEL
# =========================

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
).to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

parameter_count = sum(
    p.numel() for p in model.parameters()
)

process = psutil.Process(os.getpid())

def synchronize():
    torch.mps.synchronize()

def memory_snapshot():

    return {
        "ram": process.memory_info().rss,
        "mps": torch.mps.current_allocated_memory(),
        "driver": torch.mps.driver_allocated_memory()
    }

def update_peak(peak):

    current = memory_snapshot()

    for key in peak:
        peak[key] = max(
            peak[key], current[key]
        )

# =========================
# 4. TRAINING
# =========================

train_monitor = EnergyMonitor(
    f"energy_logs/{RUN_ID}_training.txt"
)

train_peak = memory_snapshot()
epoch_losses = []

print("\nTraining started...")

synchronize()
train_monitor.start()
train_start = time.perf_counter()

try:

    for epoch in range(EPOCHS):

        model.train()
        total_loss = 0

        for batch in train_loader:

            batch = {
                k: v.to(device)
                for k, v in batch.items()
            }

            optimizer.zero_grad(set_to_none=True)

            outputs = model(**batch)
            loss = outputs.loss

            update_peak(train_peak)

            loss.backward()

            update_peak(train_peak)

            optimizer.step()

            total_loss += loss.item()

            update_peak(train_peak)

        epoch_loss = total_loss / len(train_loader)
        epoch_losses.append(epoch_loss)

        print(
            f"Epoch {epoch + 1}/{EPOCHS} "
            f"- Loss: {epoch_loss:.4f}"
        )

    synchronize()
    training_time = time.perf_counter() - train_start

finally:

    train_energy = train_monitor.stop()

# Release training-only memory

del optimizer, outputs, loss, batch

model.zero_grad(set_to_none=True)

torch.mps.empty_cache()

# =========================
# 5. VALIDATION / INFERENCE
# =========================

model.eval()

predictions = []
true_labels = []
validation_loss = 0

inference_peak = memory_snapshot()

inference_monitor = EnergyMonitor(
    f"energy_logs/{RUN_ID}_inference.txt"
)

print("\nValidation started...")

synchronize()
subprocess.run(["sudo", "-v"], check=True)
inference_monitor.start()
inference_start = time.perf_counter()

try:

    with torch.inference_mode():

        for batch in val_loader:

            batch = {
                k: v.to(device)
                for k, v in batch.items()
            }

            outputs = model(**batch)

            validation_loss += outputs.loss.item()

            predictions.extend(
                torch.argmax(
                    outputs.logits, dim=1
                ).cpu().tolist()
            )

            true_labels.extend(
                batch["labels"].cpu().tolist()
            )

            update_peak(inference_peak)

    synchronize()

    inference_time = (
        time.perf_counter() - inference_start
    )

finally:

    inference_energy = inference_monitor.stop()

validation_loss /= len(val_loader)

# =========================
# 6. RESULTS
# =========================

results = {

    "run_id": RUN_ID,
    "model": MODEL_NAME,
    "device": str(device),

    "train_size": len(train_df),
    "validation_size": len(val_df),

    "seed": SEED,
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "max_length": MAX_LENGTH,
    "learning_rate": LEARNING_RATE,

    "parameters": parameter_count,

    "epoch_1_loss": epoch_losses[0],
    "epoch_2_loss": epoch_losses[1],
    "validation_loss": validation_loss,

    "accuracy": accuracy_score(
        true_labels, predictions
    ),

    "precision_macro": precision_score(
        true_labels, predictions,
        average="macro", zero_division=0
    ),

    "recall_macro": recall_score(
        true_labels, predictions,
        average="macro", zero_division=0
    ),

    "f1_macro": f1_score(
        true_labels, predictions,
        average="macro", zero_division=0
    ),

    "training_time_seconds": training_time,

    "inference_time_seconds": inference_time,

    "inference_ms_per_sample":
        inference_time / len(val_df) * 1000,

    "training_peak_ram_gib":
        train_peak["ram"] / 1024**3,

    "training_observed_peak_mps_gib":
        train_peak["mps"] / 1024**3,

    "training_observed_peak_driver_gib":
        train_peak["driver"] / 1024**3,

    "inference_peak_ram_gib":
        inference_peak["ram"] / 1024**3,

    "inference_observed_peak_mps_gib":
        inference_peak["mps"] / 1024**3,

    "inference_observed_peak_driver_gib":
        inference_peak["driver"] / 1024**3
}

for prefix, energy in [
    ("training", train_energy),
    ("inference", inference_energy)
]:

    for key, value in energy.items():
        results[f"{prefix}_{key}"] = value

print("\n===== FINAL EXPERIMENT RESULTS =====")

for key, value in results.items():
    print(f"{key}: {value}")

pd.DataFrame([results]).to_csv(
    RESULT_FILE,
    index=False
)

print(f"\nResults saved to {RESULT_FILE}")

checkpoint_results = save_checkpoint(
    model,
    tokenizer,
    RUN_ID
)

results.update(checkpoint_results)

pd.DataFrame([results]).to_csv(
    RESULT_FILE,
    index=False
)

print("\nExperiment and checkpoint saved successfully.")
