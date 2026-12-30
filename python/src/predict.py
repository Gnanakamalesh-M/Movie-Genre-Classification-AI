import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


TOKEN_PATTERN = re.compile(r"(?u)\b\w\w+\b")


def _tfidf_block(text, cfg, offset=0):
    vocabulary = cfg["vocabulary"]
    idf = cfg["idf"]
    analyzer = cfg.get("analyzer", "word")
    ngram_min, ngram_max = cfg.get("ngram_range", [1, 2])
    scale = float(cfg.get("scale", 1.0))

    lowered = text.lower()

    if analyzer == "word":
        tokens = TOKEN_PATTERN.findall(lowered)
        if cfg.get("stop_words") == "english":
            tokens = [token for token in tokens if token not in ENGLISH_STOP_WORDS]
        terms = []
        for n in range(ngram_min, ngram_max + 1):
            terms.extend(
                " ".join(tokens[i:i + n])
                for i in range(len(tokens) - n + 1)
            )
    elif analyzer == "char":
        terms = []
        for n in range(ngram_min, ngram_max + 1):
            terms.extend(
                lowered[i:i + n]
                for i in range(len(lowered) - n + 1)
            )
    else:
        raise ValueError(f"Unsupported analyzer: {analyzer}")

    counts = Counter(term for term in terms if term in vocabulary)
    values = {}
    for term, count in counts.items():
        index = int(vocabulary[term])
        tf = 1.0 + math.log(count) if cfg.get("sublinear_tf", True) else float(count)
        values[offset + index] = tf * float(idf[index])

    norm = math.sqrt(sum(value * value for value in values.values())) or 1.0
    return {index: (value / norm) * scale for index, value in values.items()}


def vectorize(text, bundle):
    # V7 stores separate word and character TF-IDF spaces.
    if "vectorizers" in bundle:
        word_cfg = bundle["vectorizers"]["word"]
        char_cfg = bundle["vectorizers"]["char"]
        word_size = len(word_cfg["idf"])
        word_values = _tfidf_block(text, word_cfg, offset=0)
        char_values = _tfidf_block(text, char_cfg, offset=word_size)
        return {**word_values, **char_values}

    # Backward compatibility for V1-V6 single-vectorizer model bundles.
    cfg = bundle["vectorizer"]
    legacy_cfg = dict(cfg)
    legacy_cfg.setdefault("analyzer", "word")
    legacy_cfg.setdefault("stop_words", "english")
    return _tfidf_block(text, legacy_cfg, offset=0)


def predict(text, bundle, top_k=3):
    x = vectorize(text, bundle)
    scores = []

    for label, weights, bias in zip(
        bundle["classes"], bundle["weights"], bundle["intercepts"]
    ):
        score = float(bias)
        for index, value in x.items():
            if index < len(weights):
                score += float(weights[index]) * value
        scores.append((label, score))

    return sorted(scores, key=lambda item: item[1], reverse=True)[:top_k]


def main():
    parser = argparse.ArgumentParser(description="Movie genre prediction")
    parser.add_argument("--model", default="../models/model_svm_v7.json")
    parser.add_argument("--text")
    args = parser.parse_args()

    model_path = Path(args.model)
    bundle = json.loads(model_path.read_text(encoding="utf-8"))
    movie_text = args.text or input("Enter movie title and plot: ")

    results = predict(movie_text, bundle, top_k=3)
    print(f"\nModel: {model_path}")
    print("Top predicted genres:")
    for genre, score in results:
        print(f"{genre}: {score:.4f}")

    print("\nNote: LinearSVC scores are decision scores, not probabilities.")


if __name__ == "__main__":
    main()
