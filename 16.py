
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from checkpoint_manager import save_checkpoint

MODEL_NAME = "distilbert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
)

results = save_checkpoint(
    model,
    tokenizer,
    "checkpoint_test"
)

print(results)

print("\n===== LOADING CHECKPOINT =====")

loaded_model = AutoModelForSequenceClassification.from_pretrained(
    results["checkpoint_path"]
)

loaded_tokenizer = AutoTokenizer.from_pretrained(
    results["checkpoint_path"]
)

print("Model loaded successfully.")
print("Tokenizer loaded successfully.")

original_parameters = sum(
    p.numel() for p in model.parameters()
)

loaded_parameters = sum(
    p.numel() for p in loaded_model.parameters()
)

print(f"Original parameters: {original_parameters}")
print(f"Loaded parameters: {loaded_parameters}")

assert original_parameters == loaded_parameters

print("Checkpoint test successful.")
