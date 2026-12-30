
import json
import time
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score

from train import load_imdb


def main():
    print("Loading Kaggle dataset...")

    df = load_imdb(Path("../data/train_data.txt"))

    X = df["plot"].astype(str)
    encoder = LabelEncoder()
    y = encoder.fit_transform(df["genre"].str.strip().str.lower())

    indices = np.arange(len(X))

    train_idx, val_idx = train_test_split(
        indices,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("Extracting TF-IDF features...")

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=30000,
        min_df=2,
        sublinear_tf=True,
        norm="l2",
        lowercase=True,
        token_pattern=r"(?u)\b\w\w+\b"
    )

    X_train = vectorizer.fit_transform(X.iloc[train_idx])
    X_val = vectorizer.transform(X.iloc[val_idx])

    results = []

    for C in [0.25, 0.5, 1.0, 2.0, 4.0]:

        print(f"\nTesting SVM C={C}...")

        model = LinearSVC(
            C=C,
            class_weight="balanced",
            max_iter=5000,
            random_state=42
        )

        start = time.perf_counter()
        model.fit(X_train, y[train_idx])
        elapsed = time.perf_counter() - start

        predictions = model.predict(X_val)

        result = {
            "C": C,
            "accuracy": float(
                accuracy_score(y[val_idx], predictions)
            ),
            "macro_f1": float(
                f1_score(
                    y[val_idx],
                    predictions,
                    average="macro",
                    zero_division=0
                )
            ),
            "weighted_f1": float(
                f1_score(
                    y[val_idx],
                    predictions,
                    average="weighted",
                    zero_division=0
                )
            ),
            "training_seconds": round(elapsed, 2)
        }

        results.append(result)
        print(json.dumps(result, indent=2))

    results.sort(
        key=lambda x: x["macro_f1"],
        reverse=True
    )

    Path("../results").mkdir(exist_ok=True)

    Path("../results/svm_tuning.json").write_text(
        json.dumps(results, indent=2),
        encoding="utf-8"
    )

    print("\nSVM OPTIMIZATION RESULTS")
    print(pd.DataFrame(results).to_string(index=False))

    print("\nBest configuration:")
    print(json.dumps(results[0], indent=2))


if __name__ == "__main__":
    main()
