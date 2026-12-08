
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
from sklearn.metrics import accuracy_score, f1_score

SEED = 42
MODEL_NAME = "distilbert-base-uncased"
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

train_df = pd.read_csv("train_1000.csv")
val_df = pd.read_csv("validation.csv")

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
                self.labels[idx], dtype=torch.long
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

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
).to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

process = psutil.Process(os.getpid())
peak_ram = process.memory_info().rss

def update_peak_ram():
    global peak_ram
    peak_ram = max(
        peak_ram,
        process.memory_info().rss
    )

def synchronize():
    if device.type == "mps":
        torch.mps.synchronize()

print("\nTraining started...")
synchronize()
start_time = time.perf_counter()

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for batch in train_loader:
        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        optimizer.zero_grad(set_to_none=True)

        outputs = model(**batch)
        loss = outputs.loss

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        update_peak_ram()

    print(
        f"Epoch {epoch + 1}/{EPOCHS} "
        f"- Loss: {total_loss / len(train_loader):.4f}"
    )

synchronize()
training_time = time.perf_counter() - start_time

print("\nValidation started...")

model.eval()
predictions = []
true_labels = []

synchronize()
inference_start = time.perf_counter()

with torch.inference_mode():
    for batch in val_loader:
        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        outputs = model(**batch)

        predictions.extend(
            torch.argmax(outputs.logits, dim=1)
            .cpu().tolist()
        )

        true_labels.extend(
            batch["labels"].cpu().tolist()
        )

        update_peak_ram()

synchronize()
inference_time = time.perf_counter() - inference_start

accuracy = accuracy_score(true_labels, predictions)
f1 = f1_score(true_labels, predictions, average="macro")

print("\n===== PILOT RESULTS =====")
print(f"Training time: {training_time:.2f} seconds")
print(f"Inference time: {inference_time:.2f} seconds")
print(f"Accuracy: {accuracy:.4f}")
print(f"Macro F1: {f1:.4f}")
print(f"Observed peak process RAM: {peak_ram / 1024**3:.2f} GiB")
print("Note: Process RAM is not total Apple unified GPU memory.")
