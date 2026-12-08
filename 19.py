
import argparse
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from torch.utils.data import Dataset, DataLoader

from checkpoint_manager import save_checkpoint
from test_evaluator import evaluate_checkpoint


# ==========================================
# 1. Experiment configuration
# ==========================================

MODELS = {
    "distilbert": "distilbert-base-uncased",
    "bert": "bert-base-uncased",
    "roberta": "roberta-base"
}

SEEDS = [42, 123, 2026]

EPOCHS = 2
BATCH_SIZE = 4
MAX_LENGTH = 256
LEARNING_RATE = 2e-5

OUTPUT_DIR = Path("reconstruction_results")
OUTPUT_DIR.mkdir(exist_ok=True)

parser = argparse.ArgumentParser()

parser.add_argument(
    "--model",
    choices=list(MODELS),
    required=True
)

parser.add_argument(
    "--seed",
    type=int,
    choices=SEEDS,
    required=True
)

args = parser.parse_args()

MODEL_KEY = args.model
MODEL_NAME = MODELS[MODEL_KEY]
SEED = args.seed


# ==========================================
# 2. Read selected configuration
# ==========================================

best = pd.read_csv(
    "analysis_results/best_configurations.csv"
)

selected = best[
    best["model_key"] == MODEL_KEY
]

if len(selected) != 1:
    raise ValueError("Invalid model selection.")

TRAIN_SIZE = int(
    selected.iloc[0]["train_size"]
)

RUN_ID = f"{MODEL_KEY}_{TRAIN_SIZE}_{SEED}"

CHECKPOINT_PATH = Path("checkpoints") / RUN_ID

RESULT_FILE = OUTPUT_DIR / f"{RUN_ID}.csv"

if CHECKPOINT_PATH.exists():
    raise FileExistsError(
        f"Checkpoint already exists: {CHECKPOINT_PATH}"
    )

if RESULT_FILE.exists():
    raise FileExistsError(
        f"Reconstruction already exists: {RESULT_FILE}"
    )


# ==========================================
# 3. Reproducibility and device
# ==========================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if not torch.backends.mps.is_available():
    raise RuntimeError("MPS is not available.")

device = torch.device("mps")

print("===== CHECKPOINT RECONSTRUCTION =====")
print("Device:", device)
print("Model:", MODEL_NAME)
print("Training size:", TRAIN_SIZE)
print("Seed:", SEED)
print("Run ID:", RUN_ID)


# ==========================================
# 4. Load training data
# ==========================================

train_df = pd.read_csv(
    f"train_{TRAIN_SIZE}.csv"
)

if len(train_df) != TRAIN_SIZE:
    raise ValueError("Training size mismatch.")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)


class ReviewDataset(Dataset):

    def __init__(self, dataframe):

        self.texts = (
            dataframe["text"]
            .fillna("")
            .tolist()
        )

        self.labels = (
            dataframe["label"]
            .astype(int)
            .tolist()
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):

        encoded = tokenizer(
            self.texts[index],
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

        return {
            "input_ids":
                encoded["input_ids"].squeeze(0),

            "attention_mask":
                encoded["attention_mask"].squeeze(0),

            "labels":
                torch.tensor(
                    self.labels[index],
                    dtype=torch.long
                )
        }


train_loader = DataLoader(
    ReviewDataset(train_df),
    batch_size=BATCH_SIZE,
    shuffle=True,
    generator=torch.Generator().manual_seed(SEED)
)


# ==========================================
# 5. Load model and optimizer
# ==========================================

model = (
    AutoModelForSequenceClassification
    .from_pretrained(
        MODEL_NAME,
        num_labels=2
    )
    .to(device)
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

parameter_count = sum(
    p.numel() for p in model.parameters()
)


# ==========================================
# 6. Reconstruct trained model
# ==========================================

epoch_losses = []

print("\nTraining started...")

torch.mps.synchronize()
start_time = time.perf_counter()

for epoch in range(EPOCHS):

    model.train()
    total_loss = 0.0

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

    epoch_loss = total_loss / len(train_loader)

    epoch_losses.append(epoch_loss)

    print(
        f"Epoch {epoch + 1}/{EPOCHS}"
        f" - Loss: {epoch_loss:.4f}"
    )

torch.mps.synchronize()

training_time = time.perf_counter() - start_time


# ==========================================
# 7. Save reconstructed checkpoint
# ==========================================

model.eval()

checkpoint_info = save_checkpoint(
    model,
    tokenizer,
    RUN_ID
)

del optimizer, outputs, loss, batch
del model

torch.mps.empty_cache()


# ==========================================
# 8. Evaluate on validation data
# ==========================================

print("\nValidation started...")

validation = evaluate_checkpoint(
    checkpoint_path=CHECKPOINT_PATH,
    dataset_path="validation.csv",
    batch_size=BATCH_SIZE,
    max_length=MAX_LENGTH
)


# ==========================================
# 9. Compare with original experiment
# ==========================================

original = pd.read_csv(
    f"experiment_results/{RUN_ID}.csv"
).iloc[0]

accuracy_difference = (
    validation["accuracy"]
    - original["accuracy"]
)

f1_difference = (
    validation["f1_macro"]
    - original["f1_macro"]
)

results = {
    "run_id": RUN_ID,
    "model": MODEL_NAME,
    "train_size": TRAIN_SIZE,
    "seed": SEED,
    "device": str(device),
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "max_length": MAX_LENGTH,
    "learning_rate": LEARNING_RATE,
    "parameters": parameter_count,

    "checkpoint_source": "retrained",

    "epoch_1_loss": epoch_losses[0],
    "epoch_2_loss": epoch_losses[1],

    "reconstruction_training_time_seconds":
        training_time,

    "original_accuracy":
        original["accuracy"],

    "reconstructed_accuracy":
        validation["accuracy"],

    "accuracy_difference":
        accuracy_difference,

    "original_f1_macro":
        original["f1_macro"],

    "reconstructed_f1_macro":
        validation["f1_macro"],

    "f1_difference":
        f1_difference,

    "original_validation_loss":
        original["validation_loss"],

    "reconstructed_validation_loss":
        validation["loss"],

    "reconstructed_precision_macro":
        validation["precision_macro"],

    "reconstructed_recall_macro":
        validation["recall_macro"]
}

results.update(checkpoint_info)


# ==========================================
# 10. Save reconstruction results separately
# ==========================================

pd.DataFrame([results]).to_csv(
    RESULT_FILE,
    index=False
)

print("\n===== RECONSTRUCTION RESULTS =====")

for key, value in results.items():
    print(f"{key}: {value}")

print(f"\nResults saved to {RESULT_FILE}")

print("\nOriginal experiment files unchanged.")
print("Independent test dataset not used.")
print("Checkpoint reconstruction completed.")
