from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def save_model_comparison(metrics: dict[str, dict[str, float]], output_path: Path) -> None:
    rows = [{"model": model_name, **values} for model_name, values in metrics.items()]
    frame = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(frame["model"], frame["mae"], color=["#4C78A8", "#F58518", "#54A24B"])
    ax.set_ylabel("MAE (meters)")
    ax.set_title("Depth Estimation Error by Model")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def prediction_frame(y_true, y_pred, metadata: pd.DataFrame, model_name: str) -> pd.DataFrame:
    frame = metadata.copy().reset_index(drop=True)
    frame["model"] = model_name
    frame["depth_true_m"] = list(y_true)
    frame["depth_pred_m"] = list(y_pred)
    frame["abs_error_m"] = (frame["depth_true_m"] - frame["depth_pred_m"]).abs()
    frame["distance_bin"] = pd.cut(
        frame["depth_true_m"],
        bins=[0, 20, 40, 60, 80, 120, float("inf")],
        labels=["0-20", "20-40", "40-60", "60-80", "80-120", "120+"],
        include_lowest=True,
    )
    return frame


def save_error_tables(predictions: pd.DataFrame, output_dir: Path) -> None:
    distance = (
        predictions.groupby(["model", "distance_bin"], observed=False)["abs_error_m"]
        .agg(["count", "mean", "median", "std"])
        .reset_index()
    )
    distance.to_csv(output_dir / "error_by_distance.csv", index=False)

    if "category_name" in predictions.columns:
        category = (
            predictions.groupby(["model", "category_name"])["abs_error_m"]
            .agg(["count", "mean", "median", "std"])
            .sort_values("mean", ascending=False)
            .reset_index()
        )
        category.to_csv(output_dir / "error_by_category.csv", index=False)


def save_distance_plot(predictions: pd.DataFrame, output_path: Path) -> None:
    distance = (
        predictions.groupby(["model", "distance_bin"], observed=False)["abs_error_m"]
        .mean()
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for model_name, group in distance.groupby("model"):
        ax.plot(group["distance_bin"].astype(str), group["abs_error_m"], marker="o", label=model_name)
    ax.set_xlabel("True depth range (m)")
    ax.set_ylabel("Mean absolute error (m)")
    ax.set_title("Depth Error by Distance Range")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)

