from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from real_fusion_pipeline import build_preprocessor, load_fusion_table, split_modalities


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(mean_squared_error(y_true, y_pred, squared=False)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def fit_model(name: str, x, y):
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=22)
    regressor = (
        RandomForestRegressor(n_estimators=350, random_state=22, min_samples_leaf=2)
        if name == "fusion"
        else GradientBoostingRegressor(random_state=22)
    )
    model = Pipeline(
        [
            ("preprocessor", build_preprocessor(x_train)),
            ("regressor", regressor),
        ]
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    return model, regression_metrics(y_test, predictions)


def save_feature_importance(model: Pipeline, output_path: Path) -> None:
    regressor = model.named_steps["regressor"]
    preprocessor = model.named_steps["preprocessor"]
    if not hasattr(regressor, "feature_importances_"):
        return
    importance = pd.DataFrame(
        {
            "feature": preprocessor.get_feature_names_out(),
            "importance": regressor.feature_importances_,
        }
    )
    importance.sort_values("importance", ascending=False).to_csv(output_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train camera, radar, and fusion depth regressors from a real fusion CSV.")
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--output-dir", default="outputs/nuscenes_real")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = load_fusion_table(args.data_path)
    camera_x, radar_x, fusion_x, y = split_modalities(frame)

    results = {}
    models = {}
    for name, x in {"camera_only": camera_x, "radar_only": radar_x, "fusion": fusion_x}.items():
        model, metrics = fit_model(name, x, y)
        models[name] = model
        results[name] = metrics
        print(f"{name}: {metrics}")

    best_name = min(results, key=lambda key: results[key]["mae"])
    joblib.dump(models[best_name], output_dir / "best_fusion_model.joblib")
    save_feature_importance(models[best_name], output_dir / "feature_importance.csv")
    (output_dir / "metrics.json").write_text(
        json.dumps({"best_model": best_name, "models": results}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

