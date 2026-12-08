from datasets import load_dataset
import pandas as pd

SEED = 42
SAMPLES_PER_CLASS = 500

# Amazon Polarity'nin bağımsız test bölümü
dataset = load_dataset(
    "fancyzhx/amazon_polarity",
    split="test",
    streaming=True
)

# Streaming verisini karıştır
shuffled = dataset.shuffle(
    seed=SEED,
    buffer_size=10000
)

# Her sınıftan 500 yorum seç
samples = {0: [], 1: []}

for example in shuffled:
    label = example["label"]

    if len(samples[label]) < SAMPLES_PER_CLASS:
        samples[label].append(example)

    if all(
        len(v) == SAMPLES_PER_CLASS
        for v in samples.values()
    ):
        break

# DataFrame oluştur
test_df = pd.DataFrame(
    samples[0] + samples[1]
)

# Veriyi karıştır
test_df = test_df.sample(
    frac=1,
    random_state=SEED
).reset_index(drop=True)

# Başlık ve içerik birleştirme
test_df["text"] = (
    test_df["title"].fillna("") + " " +
    test_df["content"].fillna("")
)

# Kontroller
print("Test shape:", test_df.shape)

print("\nTest class distribution:")
print(test_df["label"].value_counts())

print("\nMissing values:")
print(test_df.isnull().sum())

# CSV dosyasına kaydet
test_df.to_csv(
    "test.csv",
    index=False
)

print("\nTest dataset saved successfully!")