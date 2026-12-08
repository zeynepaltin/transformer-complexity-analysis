
import os
import time
import random
import psutil
import numpy as np
import pandas as pd
import torch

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

# =========================
# 1. EXPERIMENT SETTINGS
# =========================

SEED = 42
MODEL_NAME = "roberta-base"
TRAIN_FILE = "train_1000.csv"
VAL_FILE = "validation.csv"

MAX_LENGTH = 256
BATCH_SIZE = 4
EPOCHS = 2
LEARNING_RATE = 2e-5

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

print("Device:", device)

# =========================
# 2. LOAD DATA
# =========================

train_df = pd.read_csv(TRAIN_FILE)
val_df = pd.read_csv(VAL_FILE)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

class ReviewDataset(Dataset):
    def __init__(self, dataframe):
        self.texts = dataframe["text"].fillna("").tolist()
        self.labels = dataframe["label"].astype(int).tolist()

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
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "labels": torch.tensor(
                self.labels[idx],
                dtype=torch.long
            )
        }

train_loader = DataLoader(
    ReviewDataset(train_df),
    batch_size=BATCH_SIZE,
    shuffle=True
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
peak_process_ram = process.memory_info().rss

def synchronize():
    if device.type == "mps":
        torch.mps.synchronize()

def update_memory():
    global peak_process_ram
    peak_process_ram = max(
        peak_process_ram,
        process.memory_info().rss
    )

def mps_memory():
    if device.type == "mps":
        return torch.mps.current_allocated_memory()
    return 0

# =========================
# 4. TRAINING
# =========================

print("\nTraining started...")

synchronize()
train_start = time.perf_counter()

epoch_losses = []
peak_mps_memory = mps_memory()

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

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        update_memory()
        peak_mps_memory = max(
            peak_mps_memory,
            mps_memory()
        )

    epoch_loss = total_loss / len(train_loader)
    epoch_losses.append(epoch_loss)

    print(
        f"Epoch {epoch + 1}/{EPOCHS} "
        f"- Train Loss: {epoch_loss:.4f}"
    )

synchronize()
training_time = time.perf_counter() - train_start

# =========================
# 5. VALIDATION
# =========================

print("\nValidation started...")

model.eval()
predictions = []
true_labels = []
validation_loss = 0

synchronize()
inference_start = time.perf_counter()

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

        update_memory()
        peak_mps_memory = max(
            peak_mps_memory,
            mps_memory()
        )

synchronize()
inference_time = time.perf_counter() - inference_start

validation_loss /= len(val_loader)

# =========================
# 6. METRICS
# =========================

accuracy = accuracy_score(true_labels, predictions)
precision = precision_score(
    true_labels, predictions, average="macro", zero_division=0
)
recall = recall_score(
    true_labels, predictions, average="macro", zero_division=0
)
f1 = f1_score(
    true_labels, predictions, average="macro", zero_division=0
)

results = {
    "model": MODEL_NAME,
    "train_size": len(train_df),
    "validation_size": len(val_df),
    "seed": SEED,
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "max_length": MAX_LENGTH,
    "learning_rate": LEARNING_RATE,
    "parameters": parameter_count,
    "training_time_seconds": training_time,
    "inference_time_seconds": inference_time,
    "accuracy": accuracy,
    "precision_macro": precision,
    "recall_macro": recall,
    "f1_macro": f1,
    "validation_loss": validation_loss,
    "peak_process_ram_gib": peak_process_ram / 1024**3,
    "observed_peak_mps_allocated_gib": (
        peak_mps_memory / 1024**3
    )
}

print("\n===== EXPERIMENT RESULTS =====")

for key, value in results.items():
    print(f"{key}: {value}")

# =========================
# 7. SAVE RESULTS
# =========================

results_df = pd.DataFrame([results])

results_df.to_csv(
    "roberta_pilot_results.csv",
    index=False
)

print("\nResults saved to roberta_pilot_results.csv")
