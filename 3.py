import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42

# Daha önce oluşturduğumuz veri setini yükle
df = pd.read_csv("amazon_balanced_6000.csv")

# Training ve Validation ayrımı
train_df, val_df = train_test_split(
    df,
    test_size=1000,
    random_state=SEED,
    stratify=df["label"]
)

# Dosyaları kaydet
train_df.to_csv("train.csv", index=False)
val_df.to_csv("validation.csv", index=False)

print("Training shape:", train_df.shape)
print("Validation shape:", val_df.shape)

print("\nTraining class distribution:")
print(train_df["label"].value_counts())

print("\nValidation class distribution:")
print(val_df["label"].value_counts())

# Eğitim ve doğrulama verileri çakışıyor mu?
overlap = set(train_df.index) & set(val_df.index)
print("\nOverlapping row indices:", len(overlap))