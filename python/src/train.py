import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC


def load_imdb(path: Path):
    rows = []
    with path.open(encoding="utf-8", errors="replace") as file:
        for line in file:
            parts = line.rstrip("\n").split(" ::: ", 3)
            if len(parts) == 4:
                _, title, genre, plot = parts
                if genre.strip() and plot.strip():
                    rows.append(
                        (title.strip(), genre.strip().lower(), plot.strip())
                    )

    if not rows:
        raise ValueError(f"No valid records found: {path}")

    return pd.DataFrame(rows, columns=["title", "genre", "plot"])


def make_power_class_weights(y_train, number_of_classes, exponent):
    counts = np.bincount(y_train, minlength=number_of_classes)
    total = len(y_train)
    weights = {}
    for class_index, count in enumerate(counts):
        if count:
            weights[class_index] = float(
                (total / (number_of_classes * int(count))) ** exponent
            )
    return weights, counts


def main():
    parser = argparse.ArgumentParser(
        description="V7 movie genre classifier: title + plot, word + character TF-IDF"
    )
    parser.add_argument("--data", default="../data/train_data.txt")
    parser.add_argument("--model", default="../models/model_svm_v7.json")
    parser.add_argument("--metrics", default="../results/metrics_svm_v7.json")
    parser.add_argument("--word-features", type=int, default=60000)
    parser.add_argument("--char-features", type=int, default=40000)
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--weight-exponent", type=float, default=0.75)
    parser.add_argument(
        "--char-ngram-min", type=int, default=3,
        help="Minimum character n-gram length."
    )
    parser.add_argument(
        "--char-ngram-max", type=int, default=5,
        help="Maximum character n-gram length."
    )
    args = parser.parse_args()

    if args.word_features < 1 or args.char_features < 1:
        parser.error("Feature limits must be greater than zero.")
    if args.C <= 0:
        parser.error("--C must be greater than zero.")
    if not 0 <= args.weight_exponent <= 1:
        parser.error("--weight-exponent must be between 0 and 1.")
    if args.char_ngram_min < 1 or args.char_ngram_max < args.char_ngram_min:
        parser.error("Invalid character n-gram range.")

    started = time.time()
    print("\nLOADING DATASET...")
    df = load_imdb(Path(args.data))
    # Keep the V6 input design: title and plot together.
    X = df["title"].astype(str) + " " + df["plot"].astype(str)
    encoder = LabelEncoder()
    y = encoder.fit_transform(df["genre"].str.strip().str.lower())
    classes = list(encoder.classes_)
    print(f"Records: {len(df)} | Genres: {len(classes)}")

    print("\nCREATING THE SAME VALIDATION SPLIT...")
    indices = np.arange(len(df))
    train_idx, valid_idx, y_train, y_valid = train_test_split(
        indices,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )
    train_text = X.iloc[train_idx]
    valid_text = X.iloc[valid_idx]

    print("\nFITTING WORD TF-IDF...")
    word_vectorizer = TfidfVectorizer(
        analyzer="word",
        stop_words="english",
        ngram_range=(1, 3),
        max_features=args.word_features,
        min_df=2,
        sublinear_tf=True,
        norm="l2",
        lowercase=True,
        token_pattern=r"(?u)\b\w\w+\b",
    )
    Xw_train = word_vectorizer.fit_transform(train_text)
    Xw_valid = word_vectorizer.transform(valid_text)

    print("\nFITTING CHARACTER TF-IDF...")
    char_vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(args.char_ngram_min, args.char_ngram_max),
        max_features=args.char_features,
        min_df=2,
        sublinear_tf=True,
        norm="l2",
        lowercase=True,
    )
    Xc_train = char_vectorizer.fit_transform(train_text)
    Xc_valid = char_vectorizer.transform(valid_text)

    # Each block is normalized independently by its vectorizer.
    # Scale each block equally before concatenating so one block does not
    # dominate merely because it has more features.
    X_train = hstack([Xw_train * 0.5, Xc_train * 0.5], format="csr")
    X_valid = hstack([Xw_valid * 0.5, Xc_valid * 0.5], format="csr")

    print(f"Word features: {Xw_train.shape[1]}")
    print(f"Character features: {Xc_train.shape[1]}")
    print(f"Combined features: {X_train.shape[1]}")
    print("\nCOMPUTING POWER-BASED CLASS WEIGHTS...")
    class_weight, counts = make_power_class_weights(
        y_train, len(classes), args.weight_exponent
    )
    for index, genre in enumerate(classes):
        print(
            f"{genre:20} train_count={counts[index]:6} "
            f"weight={class_weight[index]:.4f}"
        )

    print("\nTRAINING V7...")
    model = LinearSVC(
        C=args.C,
        class_weight=class_weight,
        max_iter=10000,
        random_state=42,
    )
    train_start = time.time()
    model.fit(X_train, y_train)
    train_seconds = time.time() - train_start

    print("\nVALIDATING V7...")
    prediction_start = time.time()
    predictions = model.predict(X_valid)
    prediction_seconds = time.time() - prediction_start

    report = classification_report(
        y_valid,
        predictions,
        labels=np.arange(len(classes)),
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    metrics = {
        "model_version": "V7",
        "input": "movie title + plot",
        "features": {
            "word": int(Xw_train.shape[1]),
            "character": int(Xc_train.shape[1]),
            "combined": int(X_train.shape[1]),
        },
        "accuracy": float(accuracy_score(y_valid, predictions)),
        "macro_precision": float(
            precision_score(y_valid, predictions, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_valid, predictions, average="macro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y_valid, predictions, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(y_valid, predictions, average="weighted", zero_division=0)
        ),
        "rows": int(len(df)),
        "training_rows": int(len(train_idx)),
        "validation_rows": int(len(valid_idx)),
        "C": args.C,
        "weight_exponent": args.weight_exponent,
        "word_ngram_range": [1, 3],
        "char_ngram_range": [args.char_ngram_min, args.char_ngram_max],
        "random_state": 42,
        "training_seconds": round(train_seconds, 3),
        "prediction_seconds": round(prediction_seconds, 3),
        "total_seconds": round(time.time() - started, 3),
        "genre_performance": report,
    }

    bundle = {
        "format_version": 2,
        "model_version": "V7",
        "task": "single_label",
        "input": "title_plus_plot",
        "vectorizers": {
            "word": {
                "vocabulary": {
                    str(k): int(v)
                    for k, v in word_vectorizer.vocabulary_.items()
                },
                "idf": word_vectorizer.idf_.tolist(),
                "analyzer": "word",
                "ngram_range": [1, 3],
                "token_pattern": r"(?u)\b\w\w+\b",
                "stop_words": "english",
                "sublinear_tf": True,
                "norm": "l2",
                "scale": 0.5,
            },
            "char": {
                "vocabulary": {
                    str(k): int(v)
                    for k, v in char_vectorizer.vocabulary_.items()
                },
                "idf": char_vectorizer.idf_.tolist(),
                "analyzer": "char",
                "ngram_range": [args.char_ngram_min, args.char_ngram_max],
                "sublinear_tf": True,
                "norm": "l2",
                "scale": 0.5,
            },
        },
        "classes": [str(item) for item in classes],
        "weights": model.coef_.tolist(),
        "intercepts": [float(item) for item in model.intercept_],
    }

    model_path = Path(args.model)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")

    metrics_path = Path(args.metrics)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\n" + "=" * 52)
    print("V7 TRAINING COMPLETE")
    print("=" * 52)
    print(
        f"Accuracy: {metrics['accuracy'] * 100:.2f}%\n"
        f"Macro F1: {metrics['macro_f1'] * 100:.2f}%\n"
        f"Weighted F1: {metrics['weighted_f1'] * 100:.2f}%"
    )
    print(f"\nModel saved to: {model_path}")
    print(f"Metrics saved to: {metrics_path}")


if __name__ == "__main__":
    main()
