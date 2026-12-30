import json
from pathlib import Path

path = Path("../results/test_metrics_svm_optimized.json")

data = json.loads(path.read_text(encoding="utf-8"))

report = data["genre_performance"]
cm_data = data["confusion_matrix"]

genres = cm_data["genres"]
matrix = cm_data["matrix"]

print("\nGENRE SUPPORT AND PERFORMANCE")
print("-" * 65)

for genre in genres:
    stats = report.get(genre, {})

    if "support" in stats:
        print(
            f"{genre:20} "
            f"Support: {stats['support']:6.0f} "
            f"F1: {stats['f1-score']:.4f}"
        )

print("\nMOST COMMON GENRE CONFUSIONS")
print("-" * 65)

errors = []

for i, actual in enumerate(genres):
    for j, predicted in enumerate(genres):
        if i != j and matrix[i][j] > 0:
            errors.append(
                (matrix[i][j], actual, predicted)
            )

errors.sort(reverse=True)

for count, actual, predicted in errors[:20]:
    print(
        f"{actual:20} predicted as "
        f"{predicted:20} : {count}"
    )