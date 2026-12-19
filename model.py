"""Small, transparent logistic-regression baseline using Python's stdlib."""
from __future__ import annotations

import csv
import math
import random
from pathlib import Path

ROOT = Path(__file__).parent
FEATURES = ["annual_income", "debt_to_income", "credit_score", "late_payments", "loan_amount"]


def load_rows(path: Path | None = None) -> tuple[list[list[float]], list[int]]:
    if path is None:
        path = ROOT / "data" / "borrowers.csv"
    if not path.exists():
        from generate_data import write_csv
        write_csv(path)
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    x = [[float(row[name]) for name in FEATURES] for row in rows]
    y = [int(row["defaulted"]) for row in rows]
    return x, y


def _sigmoid(value: float) -> float:
    value = max(-30.0, min(30.0, value))
    return 1 / (1 + math.exp(-value))


def _standardize(rows: list[list[float]], means: list[float], scales: list[float]) -> list[list[float]]:
    return [[(value - means[i]) / scales[i] for i, value in enumerate(row)] for row in rows]


def _fit_logistic(x: list[list[float]], y: list[int], steps: int = 1000, learning_rate: float = 0.08):
    means = [sum(row[i] for row in x) / len(x) for i in range(len(FEATURES))]
    scales = []
    for i, mean in enumerate(means):
        variance = sum((row[i] - mean) ** 2 for row in x) / len(x)
        scales.append(math.sqrt(variance) or 1.0)
    standardized = _standardize(x, means, scales)
    weights = [0.0] * (len(FEATURES) + 1)
    for _ in range(steps):
        gradients = [0.0] * len(weights)
        for row, target in zip(standardized, y):
            probability = _sigmoid(weights[0] + sum(weight * value for weight, value in zip(weights[1:], row)))
            error = probability - target
            gradients[0] += error
            for index, value in enumerate(row, start=1):
                gradients[index] += error * value
        rate = learning_rate / len(y)
        weights = [weight - rate * gradient for weight, gradient in zip(weights, gradients)]
    return weights, means, scales


def evaluate(seed: int = 7) -> dict[str, float]:
    x, y = load_rows()
    indices = list(range(len(y)))
    random.Random(seed).shuffle(indices)
    split = int(len(indices) * 0.8)
    train, test = indices[:split], indices[split:]
    train_x = [x[i] for i in train]
    train_y = [y[i] for i in train]
    test_x = [x[i] for i in test]
    test_y = [y[i] for i in test]
    weights, means, scales = _fit_logistic(train_x, train_y)
    standardized = _standardize(test_x, means, scales)
    probability = [_sigmoid(weights[0] + sum(weight * value for weight, value in zip(weights[1:], row))) for row in standardized]
    prediction = [value >= 0.5 for value in probability]
    actual = [bool(value) for value in test_y]
    tp = sum(pred and truth for pred, truth in zip(prediction, actual))
    fp = sum(pred and not truth for pred, truth in zip(prediction, actual))
    fn = sum(not pred and truth for pred, truth in zip(prediction, actual))
    accuracy = sum(pred == truth for pred, truth in zip(prediction, actual)) / len(actual)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"accuracy": accuracy, "precision": precision, "recall": recall,
            "test_rows": float(len(test)), "positive_rate": sum(actual) / len(actual)}


if __name__ == "__main__":
    print(evaluate())
