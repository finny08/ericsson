"""Train + evaluate against the corpus with a fixed train/test split.

    python evaluate.py            # train, evaluate, save model + report
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

from corpus import load_corpus
from features import extract
from model import LogisticModel

REPORT = Path(__file__).parent / "data" / "eval_report.json"
SEED = 42
TEST_FRACTION = 0.3
MIN_PER_CLASS = 10
FOLDS = 5


def split(samples: list[dict]) -> tuple[list[dict], list[dict]]:
    rng = random.Random(SEED)
    train, test = [], []
    for label in ("human", "ai"):
        subset = [s for s in samples if s["label"] == label]
        rng.shuffle(subset)
        k = max(1, int(len(subset) * TEST_FRACTION))
        test += subset[:k]
        train += subset[k:]
    return train, test


def source_folds(samples: list[dict], k: int = FOLDS) -> list[int]:
    """Assign each sample a fold so that no source is split across folds.

    A random split puts chunks of the same book in both train and test, which
    lets the model score well by recognising the author.
    """
    rng = random.Random(SEED)
    fold_of: dict[str, int] = {}
    for label in ("human", "ai"):
        sources = sorted({s["source"] for s in samples if s["label"] == label})
        rng.shuffle(sources)
        fold_of.update({src: i % k for i, src in enumerate(sources)})
    return [fold_of[s["source"]] for s in samples]


def cross_validate(samples: list[dict]) -> dict:
    """Metrics over the whole corpus, each sample scored by a model that never
    saw its source."""
    folds = source_folds(samples)
    probs = [0.0] * len(samples)
    for k in sorted(set(folds)):
        train = [s for s, f in zip(samples, folds, strict=True) if f != k]
        model = LogisticModel.train(
            np.array([extract(s["text"]) for s in train]),
            np.array([1.0 if s["label"] == "ai" else 0.0 for s in train]))
        for i, f in enumerate(folds):
            if f == k:
                probs[i] = model.predict_proba(samples[i]["text"])
    return score(samples, probs)


def metrics(model: LogisticModel, samples: list[dict]) -> dict:
    return score(samples, [model.predict_proba(s["text"]) for s in samples])


def score(samples: list[dict], probs: list[float]) -> dict:
    tp = fp = tn = fn = 0
    errors = []
    for s, p in zip(samples, probs, strict=True):
        pred = "ai" if p >= 0.5 else "human"
        if pred == s["label"]:
            tp += pred == "ai"
            tn += pred == "human"
        else:
            fp += pred == "ai"
            fn += pred == "human"
            errors.append({"id": s["id"], "true": s["label"],
                           "predicted": pred, "p_ai": round(p, 3),
                           "source": s["source"]})
    n = len(samples)
    return {
        "n": n,
        "accuracy": round((tp + tn) / n, 3) if n else None,
        "ai_precision": round(tp / (tp + fp), 3) if tp + fp else None,
        "ai_recall": round(tp / (tp + fn), 3) if tp + fn else None,
        "errors": errors,
    }


def main() -> int:
    samples = load_corpus()
    counts = {lb: sum(s["label"] == lb for s in samples) for lb in ("human", "ai")}
    if min(counts.values()) < MIN_PER_CLASS:
        print(f"Not enough data to train honestly: {counts} "
              f"(need >= {MIN_PER_CLASS} per class). Add samples first.")
        return 1

    train, test = split(samples)
    X = np.array([extract(s["text"]) for s in train])
    y = np.array([1.0 if s["label"] == "ai" else 0.0 for s in train])
    model = LogisticModel.train(X, y)
    model.save()

    report = {
        "corpus": counts,
        "train_size": len(train),
        "test_size": len(test),
        "train": metrics(model, train),
        "test": metrics(model, test),
        "unseen_sources": cross_validate(samples),  # <- the numbers to quote
    }
    REPORT.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    gap = (report["train"]["accuracy"] or 0) - (report["test"]["accuracy"] or 0)
    if gap > 0.15:
        print(f"\nWARNING: train/test gap {gap:.2f} — likely overfitting. "
              "Get more/varied data before trusting this model.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
