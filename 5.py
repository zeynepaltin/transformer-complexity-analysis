import pandas as pd

SEED = 42

# Eğitim verisini yükle
df = pd.read_csv("train.csv")

# Her sınıfı ayrı ayrı karıştır
negative = df[df["label"] == 0].sample(
    frac=1, random_state=SEED
).reset_index(drop=True)

positive = df[df["label"] == 1].sample(
    frac=1, random_state=SEED
).reset_index(drop=True)

# İç içe geçmiş, dengeli alt kümeler
for size in [1000, 2500, 5000]:
    per_class = size // 2

    subset = pd.concat([
        negative.iloc[:per_class],
        positive.iloc[:per_class]
    ])

    subset = subset.sample(
        frac=1, random_state=SEED
    ).reset_index(drop=True)

    filename = f"train_{size}.csv"
    subset.to_csv(filename, index=False)

    print(f"\n{filename}")
    print("Shape:", subset.shape)
    print(subset["label"].value_counts())

print("\nAll training subsets created!")