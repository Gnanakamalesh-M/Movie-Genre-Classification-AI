import argparse
import json
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from predict import predict


def load_dataset(path):
    rows = []

    with open(path, encoding="utf-8", errors="replace") as file:
        for line in file:
            parts = line.rstrip("\n").split(" ::: ", 3)

            if len(parts) == 4:
                movie_id, title, genre, plot = parts

                if genre.strip() and plot.strip():
                    # V7 was trained using both title and plot.
                    combined_text = f"{title.strip()} {plot.strip()}".strip()

                    rows.append({
                        "genre": genre.strip().lower(),
                        "text": combined_text,
                    })

    if not rows:
        raise ValueError(f"No valid records found: {path}")

    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a saved movie-genre classification model."
    )
    parser.add_argument(
        "--model",
        default="../models/model_svm_v7.json",
        help="Model JSON path (default: ../models/model_svm_v7.json)",
    )
    parser.add_argument(
        "--data",
        default="../data/test_data_solution.txt",
        help="Dataset path (default: ../data/test_data_solution.txt)",
    )
    parser.add_argument(
        "--output",
        default="../results/test_metrics_svm_v7.json",
        help="Metrics output path (default: ../results/test_metrics_svm_v7.json)",
    )
    args = parser.parse_args()

    data_path = Path(args.data)
    model_path = Path(args.model)
    result_path = Path(args.output)

    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {data_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    print(f"Loading dataset: {data_path}")
    dataset = load_dataset(data_path)
    print(f"Loaded {len(dataset)} test records.")

    print(f"Loading model: {model_path}")
    bundle = json.loads(model_path.read_text(encoding="utf-8"))

    if bundle.get("task") != "single_label":
        raise ValueError("Expected a single-label model.")

    actual = []
    predicted = []
    top3_correct = 0

    print("Evaluating predictions...")

    for i, row in enumerate(dataset):
        results = predict(row["text"], bundle, top_k=3)

        if not results:
            raise ValueError("Prediction returned no genres.")

        actual.append(row["genre"])
        predicted.append(results[0][0])

        top3_genres = [genre for genre, score in results[:3]]
        if row["genre"] in top3_genres:
            top3_correct += 1

        if (i + 1) % 5000 == 0 or (i + 1) == len(dataset):
            print(f"Processed {i + 1}/{len(dataset)}")

    metrics = {
        "model": str(model_path),
        "dataset": str(data_path),
        "test_records": len(dataset),
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_precision": float(
            precision_score(actual, predicted, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(actual, predicted, average="macro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(actual, predicted, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(actual, predicted, average="weighted", zero_division=0)
        ),
        "top3_accuracy": float(top3_correct / len(dataset)),
    }

    metrics["genre_performance"] = classification_report(
        actual,
        predicted,
        output_dict=True,
        zero_division=0,
    )

    genres = sorted(set(actual) | set(predicted))
    matrix = confusion_matrix(actual, predicted, labels=genres)

    metrics["confusion_matrix"] = {
        "genres": genres,
        "matrix": matrix.tolist(),
    }

    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    print("\nOFFICIAL TEST RESULTS")
    print(json.dumps(metrics, indent=2))
    print(f"\nResults saved to {result_path}")


if __name__ == "__main__":
    main()
