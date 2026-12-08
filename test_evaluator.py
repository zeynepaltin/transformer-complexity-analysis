
import time
import torch
import pandas as pd

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


class EvaluationDataset(Dataset):

    def __init__(self, dataframe, tokenizer, max_length):

        self.texts = dataframe["text"].fillna("").tolist()
        self.labels = dataframe["label"].astype(int).tolist()

        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):

        return len(self.labels)

    def __getitem__(self, index):

        encoded = self.tokenizer(
            self.texts[index],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )

        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "labels": torch.tensor(
                self.labels[index],
                dtype=torch.long
            )
        }


def evaluate_checkpoint(
    checkpoint_path,
    dataset_path,
    batch_size=4,
    max_length=256
):

    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not available.")

    device = torch.device("mps")

    dataframe = pd.read_csv(dataset_path)

    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint_path
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint_path
    ).to(device)

    dataset = EvaluationDataset(
        dataframe,
        tokenizer,
        max_length
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False
    )

    model.eval()

    predictions = []
    true_labels = []
    total_loss = 0.0

    torch.mps.synchronize()

    start_time = time.perf_counter()

    with torch.inference_mode():

        for batch in loader:

            batch = {
                key: value.to(device)
                for key, value in batch.items()
            }

            outputs = model(**batch)

            total_loss += (
                outputs.loss.item()
                * batch["labels"].size(0)
            )

            predicted = torch.argmax(
                outputs.logits,
                dim=1
            )

            predictions.extend(
                predicted.cpu().tolist()
            )

            true_labels.extend(
                batch["labels"].cpu().tolist()
            )

    torch.mps.synchronize()

    inference_time = time.perf_counter() - start_time

    tn, fp, fn, tp = confusion_matrix(
        true_labels,
        predictions,
        labels=[0, 1]
    ).ravel()

    results = {
        "checkpoint_path": str(checkpoint_path),
        "dataset_path": str(dataset_path),
        "samples": len(dataframe),

        "accuracy": accuracy_score(
            true_labels, predictions
        ),

        "precision_macro": precision_score(
            true_labels,
            predictions,
            average="macro",
            zero_division=0
        ),

        "recall_macro": recall_score(
            true_labels,
            predictions,
            average="macro",
            zero_division=0
        ),

        "f1_macro": f1_score(
            true_labels,
            predictions,
            average="macro",
            zero_division=0
        ),

        "loss": total_loss / len(dataframe),

        "inference_time_seconds": inference_time,

        "inference_ms_per_sample":
            inference_time / len(dataframe) * 1000,

        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp)
    }

    return results
