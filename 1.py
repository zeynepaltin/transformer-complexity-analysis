from datasets import load_dataset
import pandas as pd

dataset = load_dataset(
    "fancyzhx/amazon_polarity",
    streaming=True
)

samples = list(dataset["train"].take(1000))

df = pd.DataFrame(samples)

print("Dataset shape:", df.shape)
print("\nColumns:", df.columns.tolist())

print("\nClass distribution:")
print(df["label"].value_counts())

print("\nFirst 5 rows:")
print(df.head().to_string())

# Eksik değer kontrolü
print("\nMissing values:")
print(df.isnull().sum())

# Yorum uzunlukları (kelime sayısı)
df["word_count"] = df["content"].fillna("").str.split().str.len()

print("\nReview length statistics:")
print(df["word_count"].describe())

# En uzun yorum
print("\nLongest review:")
print(df.loc[df["word_count"].idxmax(), "content"][:500])


from transformers import AutoTokenizer

# DistilBERT tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    "distilbert-base-uncased"
)

# Başlık ve yorum içeriğini birleştir
df["text"] = (
    df["title"].fillna("") + " " +
    df["content"].fillna("")
)

# Token uzunluklarını hesapla
df["token_count"] = df["text"].apply(
    lambda text: len(
        tokenizer.encode(
            text,
            add_special_tokens=True,
            truncation=False
        )
    )
)

print("\nToken length statistics:")
print(df["token_count"].describe())

# 128 ve 256 token sınırlarını aşan yorumlar
for max_length in [128, 256, 512]:
    count = (df["token_count"] > max_length).sum()

    percentage = count / len(df) * 100

    print(
        f"Over {max_length} tokens: "
        f"{count} reviews ({percentage:.2f}%)"
    )