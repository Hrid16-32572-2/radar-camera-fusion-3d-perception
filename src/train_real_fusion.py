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

from analysis import prediction_frame, save_distance_plot, save_error_tables, save_model_comparison
from real_fusion_pipeline import build_preprocessor, load_fusion_table, split_modalities


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(mean_squared_error(y_true, y_pred, squared=False)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def fit_model(name: str, x, y, metadata):
    x_train, x_test, y_train, y_test, _, meta_test = train_test_split(
        x,
        y,
        metadata,
        test_size=0.25,
        random_state=22,
    )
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
    return model, regression_metrics(y_test, predictions), prediction_frame(y_test, predictions, meta_test, name)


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
    metadata_columns = [column for column in ["sample_token", "category_name"] if column in frame.columns]
    metadata = frame.loc[y.index, metadata_columns].copy() if metadata_columns else pd.DataFrame(index=y.index)

    results = {}
    models = {}
    prediction_tables = []
    for name, x in {"camera_only": camera_x, "radar_only": radar_x, "fusion": fusion_x}.items():
        model, metrics, predictions = fit_model(name, x, y, metadata)
        models[name] = model
        results[name] = metrics
        prediction_tables.append(predictions)
        print(f"{name}: {metrics}")

    best_name = min(results, key=lambda key: results[key]["mae"])
    all_predictions = pd.concat(prediction_tables, ignore_index=True)
    all_predictions.to_csv(output_dir / "predictions.csv", index=False)
    save_error_tables(all_predictions, output_dir)
    save_model_comparison(results, output_dir / "model_comparison.png")
    save_distance_plot(all_predictions, output_dir / "error_by_distance.png")
    joblib.dump(models[best_name], output_dir / "best_fusion_model.joblib")
    save_feature_importance(models[best_name], output_dir / "feature_importance.csv")
    (output_dir / "metrics.json").write_text(
        json.dumps({"best_model": best_name, "models": results}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
