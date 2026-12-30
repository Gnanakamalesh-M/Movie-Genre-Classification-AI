
import json
from pathlib import Path

files = {
    "V1 - Previous": Path("../results/test_metrics_svm_optimized.json"),
    "V2 - Balanced": Path("../results/test_metrics_svm_v2.json")
}

print("\nMODEL COMPARISON")
print("-" * 85)

print(
    "{:<20} {:<12} {:<12} {:<14} {:<12}".format(
        "MODEL", "ACCURACY", "MACRO F1", "WEIGHTED F1", "TOP 3"
    )
)

for name, path in files.items():

    if not path.exists():
        print(f"\nMissing file: {path}")
        continue

    with path.open(encoding="utf-8") as file:
        data = json.load(file)

    print(
        "{:<20} {:<12.4%} {:<12.4%} {:<14.4%} {:<12.4%}".format(
            name,
            data.get("accuracy", 0),
            data.get("macro_f1", 0),
            data.get("weighted_f1", 0),
            data.get("top3_accuracy", 0)
        )
    )

print("-" * 85)
