from __future__ import annotations

import math


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    errors = [actual - predicted for actual, predicted in zip(y_true, y_pred)]
    mean_y = sum(y_true) / len(y_true)
    ss_res = sum(error * error for error in errors)
    ss_tot = sum((actual - mean_y) ** 2 for actual in y_true)
    return {
        "mae": sum(abs(error) for error in errors) / len(errors),
        "rmse": math.sqrt(ss_res / len(errors)),
        "r2": 1.0 - ss_res / ss_tot if ss_tot else 0.0,
    }
