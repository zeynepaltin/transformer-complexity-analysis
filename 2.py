from datasets import load_dataset
import pandas as pd
import random

SEED = 42
random.seed(SEED)

dataset = load_dataset(
    "fancyzhx/amazon_polarity",
    streaming=True
)

# Streaming veri setini karıştır
shuffled = dataset["train"].shuffle(
    seed=SEED,
    buffer_size=10000
)

# Her sınıftan 3000 örnek seç
samples = {0: [], 1: []}

for example in shuffled:
    label = example["label"]

    if len(samples[label]) < 3000:
        samples[label].append(example)

    if all(len(v) == 3000 for v in samples.values()):
        break

df = pd.DataFrame(samples[0] + samples[1])

# Son kez karıştır
df = df.sample(
    frac=1,
    random_state=SEED
).reset_index(drop=True)

# Metin oluştur
df["text"] = (
    df["title"].fillna("") + " " +
    df["content"].fillna("")
)

print("Dataset shape:", df.shape)
print("\nClass distribution:")
print(df["label"].value_counts())

# Kaydet
df.to_csv("amazon_balanced_6000.csv", index=False)