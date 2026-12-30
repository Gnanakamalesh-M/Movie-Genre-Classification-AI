
import time
import json
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
from sklearn.metrics import accuracy_score, f1_score

from train import load_imdb


def main():
    print("Loading Kaggle training dataset...")

    df = load_imdb(Path("../data/train_data.txt"))

    X = df["plot"].astype(str)
    encoder = LabelEncoder()
    y = encoder.fit_transform(
        df["genre"].str.strip().str.lower()
    )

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

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            solver="lbfgs"
        ),

        "Linear SVM": LinearSVC(
            C=1.0,
            class_weight="balanced",
            max_iter=5000,
            random_state=42
        ),

        "Complement Naive Bayes": ComplementNB(
            alpha=0.5
        )
    }

    results = []

    for name, model in models.items():
        print(f"\nTraining {name}...")

        start = time.perf_counter()
        model.fit(X_train, y[train_idx])
        fit_time = time.perf_counter() - start

        start = time.perf_counter()
        predictions = model.predict(X_val)
        predict_time = time.perf_counter() - start

        result = {
            "model": name,
            "accuracy": float(
                accuracy_score(y[val_idx], predictions)
            ),
            "macro_f1": float(
                f1_score(
                    y[val_idx], predictions,
                    average="macro",
                    zero_division=0
                )
            ),
            "weighted_f1": float(
                f1_score(
                    y[val_idx], predictions,
                    average="weighted",
                    zero_division=0
                )
            ),
            "training_seconds": round(fit_time, 2),
            "prediction_seconds": round(predict_time, 2)
        }

        results.append(result)
        print(json.dumps(result, indent=2))

    results.sort(
        key=lambda x: x["macro_f1"],
        reverse=True
    )

    Path("../results").mkdir(exist_ok=True)

    Path("../results/benchmark.json").write_text(
        json.dumps(results, indent=2),
        encoding="utf-8"
    )

    print("\nFINAL MODEL RANKING")
    print(pd.DataFrame(results).to_string(index=False))
    print("\nSaved to ../results/benchmark.json")


if __name__ == "__main__":
    main()
