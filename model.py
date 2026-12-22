"""Logistic regression from scratch (numpy) — sklearn-free by design.
Label convention: 1 = AI, 0 = human."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from features import FEATURE_NAMES, extract

MODEL_PATH = Path(__file__).parent / "data" / "model.json"


class LogisticModel:
    def __init__(self, weights: np.ndarray, bias: float,
                 mean: np.ndarray, std: np.ndarray):
        self.w, self.b, self.mean, self.std = weights, bias, mean, std

    # --- training ---
    @classmethod
    def train(cls, X: np.ndarray, y: np.ndarray,
              lr: float = 0.1, epochs: int = 2000, l2: float = 0.01) -> LogisticModel:
        mean, std = X.mean(axis=0), X.std(axis=0)
        std[std == 0] = 1.0
        Xn = (X - mean) / std
        w = np.zeros(Xn.shape[1])
        b = 0.0
        n = len(y)
        # class weights: an imbalanced (e.g. 11:1 human-heavy) corpus otherwise
        # teaches the model that answering "human" is nearly always safe,
        # which is exactly the missed-AI failure mode observed in the wild
        n_pos, n_neg = max(float(y.sum()), 1.0), max(float(n - y.sum()), 1.0)
        sw = np.where(y == 1, n / (2 * n_pos), n / (2 * n_neg))
        for _ in range(epochs):
            p = 1 / (1 + np.exp(-(Xn @ w + b)))
            err = (p - y) * sw
            grad_w = Xn.T @ err / n + l2 * w
            grad_b = float(np.mean(err))
            w -= lr * grad_w
            b -= lr * grad_b
        return cls(w, b, mean, std)

    # --- inference ---
    def predict_proba(self, text: str) -> float:
        x = (np.array(extract(text)) - self.mean) / self.std
        return float(1 / (1 + np.exp(-(x @ self.w + self.b))))

    def explain(self, text: str, top: int = 5) -> list[dict]:
        """Per-feature contribution to the logit, largest |impact| first."""
        x = (np.array(extract(text)) - self.mean) / self.std
        contrib = x * self.w
        order = np.argsort(-np.abs(contrib))[:top]
        return [
            {"feature": FEATURE_NAMES[i], "value": round(float(extract(text)[i]), 3),
             "pushes": "ai" if contrib[i] > 0 else "human",
             "impact": round(float(abs(contrib[i])), 3)}
            for i in order
        ]

    # --- persistence ---
    def save(self, path: Path = MODEL_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "weights": self.w.tolist(), "bias": self.b,
            "mean": self.mean.tolist(), "std": self.std.tolist(),
            "features": FEATURE_NAMES,
        }, indent=2))

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> LogisticModel:
        d = json.loads(path.read_text())
        if "weights" not in d:
            raise FileNotFoundError("no trained model — run: python evaluate.py")
        return cls(np.array(d["weights"]), d["bias"],
                   np.array(d["mean"]), np.array(d["std"]))
