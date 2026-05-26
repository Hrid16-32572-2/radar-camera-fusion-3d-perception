from __future__ import annotations

import json
import random
from pathlib import Path

from data import make_synthetic_fusion_dataset
from evaluate import regression_metrics


class LinearRegressor:
    def __init__(self, learning_rate: float = 0.035, epochs: int = 650) -> None:
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights: list[float] = []
        self.means: list[float] = []
        self.scales: list[float] = []
        self.target_mean = 0.0
        self.target_scale = 1.0

    def fit(self, x: list[list[float]], y: list[float]) -> None:
        self.means = [sum(row[column] for row in x) / len(x) for column in range(len(x[0]))]
        self.scales = []
        for column, mean in enumerate(self.means):
            variance = sum((row[column] - mean) ** 2 for row in x) / len(x)
            self.scales.append(variance**0.5 or 1.0)
        self.target_mean = sum(y) / len(y)
        target_variance = sum((value - self.target_mean) ** 2 for value in y) / len(y)
        self.target_scale = target_variance**0.5 or 1.0

        x_scaled = [self._scale_row(row) for row in x]
        y_scaled = [(value - self.target_mean) / self.target_scale for value in y]
        self.weights = [0.0 for _ in range(len(x[0]) + 1)]

        for _ in range(self.epochs):
            gradients = [0.0 for _ in self.weights]
            for row, target in zip(x_scaled, y_scaled):
                prediction = self.weights[0] + sum(weight * value for weight, value in zip(self.weights[1:], row))
                error = prediction - target
                gradients[0] += error
                for index, value in enumerate(row, start=1):
                    gradients[index] += error * value
            n = len(x_scaled)
            self.weights = [weight - self.learning_rate * gradient / n for weight, gradient in zip(self.weights, gradients)]

    def predict(self, x: list[list[float]]) -> list[float]:
        predictions = []
        for row in x:
            scaled = self._scale_row(row)
            normalized = self.weights[0] + sum(weight * value for weight, value in zip(self.weights[1:], scaled))
            predictions.append(normalized * self.target_scale + self.target_mean)
        return predictions

    def _scale_row(self, row: list[float]) -> list[float]:
        return [(value - mean) / scale for value, mean, scale in zip(row, self.means, self.scales)]


def train_test_split(x: list[list[float]], y: list[float], seed: int = 7):
    indices = list(range(len(y)))
    random.Random(seed).shuffle(indices)
    split = int(len(indices) * 0.75)
    train_idx = indices[:split]
    test_idx = indices[split:]
    return [x[i] for i in train_idx], [x[i] for i in test_idx], [y[i] for i in train_idx], [y[i] for i in test_idx]


def fit_and_score(name: str, x: list[list[float]], y: list[float]) -> dict[str, float | str]:
    x_train, x_test, y_train, y_test = train_test_split(x, y)
    model = LinearRegressor()
    model.fit(x_train, y_train)
    metrics = regression_metrics(y_test, model.predict(x_test))
    return {"model": name, **metrics}


def main() -> None:
    dataset = make_synthetic_fusion_dataset()
    results = [
        fit_and_score("camera_only", dataset.camera, dataset.depth),
        fit_and_score("radar_only", dataset.radar, dataset.depth),
        fit_and_score("fusion", dataset.fusion, dataset.depth),
    ]

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)
    (output_dir / "fusion_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    for row in results:
        print(f"{row['model']}: MAE={row['mae']:.3f}, RMSE={row['rmse']:.3f}, R2={row['r2']:.3f}")


if __name__ == "__main__":
    main()
