import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix

from predict import predict


DATA_PATH = Path("../data/train_data.txt")
MODEL_PATH = Path("../models/model_svm_v5.json")
OUTPUT_PATH = Path("../results/rare_genre_diagnostics_v5.json")

FOCUS_GENRES = ["biography", "history", "mystery", "fantasy", "musical", "romance"]


def load_dataset(path):
    rows = []
    with path.open(encoding="utf-8", errors="replace") as file:
        for line in file:
            parts = line.rstrip("\n").split(" ::: ", 3)
            if len(parts) == 4:
                movie_id, title, genre, plot = parts
                if genre.strip() and plot.strip():
                    rows.append({
                        "id": movie_id.strip(),
                        "title": title.strip(),
                        "genre": genre.strip().lower(),
                        "plot": plot.strip(),
                    })

    if not rows:
        raise ValueError(f"No valid records found: {path}")
    return pd.DataFrame(rows)


def main():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"V5 model not found: {MODEL_PATH}")

    print("Loading training dataset and V5 model...")
    df = load_dataset(DATA_PATH)
    bundle = json.loads(MODEL_PATH.read_text(encoding="utf-8"))

    labels = df["genre"].str.strip().str.lower()
    encoder = LabelEncoder()
    y = encoder.fit_transform(labels)
    classes = list(encoder.classes_)

    # Recreate the exact V5 validation split.
    counts = pd.Series(y).value_counts()
    stratify = y if counts.min() >= 2 else None
    indices = np.arange(len(df))
    train_idx, valid_idx, _, _ = train_test_split(
        indices,
        y,
        test_size=0.20,
        random_state=42,
        stratify=stratify,
    )

    actual = []
    predicted = []
    validation_rows = []

    print(f"Training rows: {len(train_idx)}")
    print(f"Validation rows: {len(valid_idx)}")
    print("Predicting validation rows (this may take a little while)...")

    for position, row_index in enumerate(valid_idx, start=1):
        row = df.iloc[row_index]
        result = predict(row["plot"], bundle, top_k=3)
        if not result:
            raise ValueError(f"No prediction returned for row {row_index}")

        true_genre = row["genre"]
        predicted_genre = result[0][0]
        actual.append(true_genre)
        predicted.append(predicted_genre)

        validation_rows.append({
            "id": row["id"],
            "title": row["title"],
            "actual": true_genre,
            "predicted": predicted_genre,
            "top3": [
                {"genre": genre, "decision_score": float(score)}
                for genre, score in result
            ],
            "plot": row["plot"],
        })

        if position % 2000 == 0 or position == len(valid_idx):
            print(f"Processed {position}/{len(valid_idx)}")

    report = classification_report(
        actual,
        predicted,
        labels=classes,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(actual, predicted, labels=classes)

    focus = {}
    for genre in FOCUS_GENRES:
        if genre not in classes:
            continue

        class_index = classes.index(genre)
        support_train = int((labels.iloc[train_idx] == genre).sum())
        support_valid = int((labels.iloc[valid_idx] == genre).sum())

        # Most common labels predicted instead of this true genre.
        row = matrix[class_index].copy()
        row[class_index] = 0
        confusion_order = np.argsort(row)[::-1]
        common_confusions = [
            {"predicted_as": classes[j], "count": int(row[j])}
            for j in confusion_order[:5]
            if row[j] > 0
        ]

        false_negative_examples = [
            item for item in validation_rows
            if item["actual"] == genre and item["predicted"] != genre
        ][:8]

        true_positive_examples = [
            item for item in validation_rows
            if item["actual"] == genre and item["predicted"] == genre
        ][:5]

        focus[genre] = {
            "training_support": support_train,
            "validation_support": support_valid,
            "precision": report[genre]["precision"],
            "recall": report[genre]["recall"],
            "f1": report[genre]["f1-score"],
            "most_common_confusions": common_confusions,
            "false_negative_examples": false_negative_examples,
            "correct_examples": true_positive_examples,
        }

    output = {
        "model": str(MODEL_PATH),
        "dataset": str(DATA_PATH),
        "split": {
            "test_size": 0.20,
            "random_state": 42,
            "stratified": stratify is not None,
            "training_rows": len(train_idx),
            "validation_rows": len(valid_idx),
        },
        "focus_genres": focus,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(output, indent=2), encoding="utf-8")

    print("\nRARE-GENRE DIAGNOSTICS")
    print("=" * 72)
    for genre, details in focus.items():
        print(f"\n{genre.upper()}")
        print(
            f"Train support: {details['training_support']} | "
            f"Validation support: {details['validation_support']}"
        )
        print(
            f"Precision: {details['precision']:.3f} | "
            f"Recall: {details['recall']:.3f} | "
            f"F1: {details['f1']:.3f}"
        )
        print("Most common confusions:")
        if details["most_common_confusions"]:
            for item in details["most_common_confusions"]:
                print(f"  -> {item['predicted_as']}: {item['count']}")
        else:
            print("  None recorded")

        print("Misclassified examples:")
        if details["false_negative_examples"]:
            for item in details["false_negative_examples"][:5]:
                print(f"  [{item['actual']} -> {item['predicted']}] {item['title']}")
        else:
            print("  No misclassified examples in this validation split")

    print(f"\nFull diagnostic report saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
