
import pandas as pd
import unicodedata

train = pd.read_csv("train.csv")
validation = pd.read_csv("validation.csv")
test = pd.read_csv("test.csv")


def normalize_text(text):

    text = unicodedata.normalize("NFKC", str(text))
    text = text.casefold()
    text = " ".join(text.split())

    return text


datasets = {
    "Train": train,
    "Validation": validation,
    "Test": test
}

text_sets = {}

print("===== DATASET CHECK =====")

for name, df in datasets.items():

    normalized = df["text"].fillna("").apply(normalize_text)

    text_sets[name] = set(normalized)

    print(f"\n{name}")
    print(f"Total samples: {len(df)}")
    print(f"Unique texts: {normalized.nunique()}")
    print(f"Duplicate texts: {normalized.duplicated().sum()}")
    print(f"Empty texts: {(normalized == '').sum()}")
    print(f"Missing labels: {df['label'].isna().sum()}")
    print("Class distribution:")
    print(df["label"].value_counts())


print("\n===== DATA LEAKAGE CHECK =====")

pairs = [
    ("Train", "Validation"),
    ("Train", "Test"),
    ("Validation", "Test")
]

total_overlap = 0

for first, second in pairs:

    overlap = text_sets[first] & text_sets[second]

    total_overlap += len(overlap)

    print(f"{first} - {second}: {len(overlap)} common texts")


if total_overlap == 0:

    print("\nNo exact text overlap detected after normalization.")

else:

    print("\nWARNING: Potential data leakage detected.")
