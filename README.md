# Radar-Camera Fusion for Intelligent 3D Perception and Depth Estimation

This project demonstrates a multimodal perception pipeline that combines camera-derived visual cues with mmWave radar-style range measurements for depth estimation. It supports a fast synthetic smoke test and a real nuScenes export/training workflow.

## Research Goal

Estimate scene depth more robustly by fusing complementary sensing modalities:

- Camera features provide dense visual context but are sensitive to lighting and texture.
- Radar features provide direct range and velocity cues but are sparse and noisy.
- Fusion models can use both sources to improve depth prediction under degraded visual conditions.

## What Is Included

- Synthetic multimodal data generator for quick smoke testing
- nuScenes radar-camera export workflow for real autonomous-driving data
- Camera-only, radar-only, and early-fusion depth regressors
- Evaluation using MAE, RMSE, R2, distance-bin error, and category error
- Saved metrics, predictions, feature importance, plots, and trained model artifacts
- Paper-style manuscript draft and reproducibility notes

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── Makefile
├── paper/
│   └── manuscript.md
├── scripts/
│   ├── export_nuscenes_fusion_table.py
│   ├── prepare_nuscenes.py
│   └── render_markdown_report.py
└── src/
    ├── __init__.py
    ├── analysis.py
    ├── data.py
    ├── real_fusion_pipeline.py
    ├── train_real_fusion.py
    ├── train_fusion.py
    └── evaluate.py
```

## Dataset

The real-data workflow targets nuScenes, a public autonomous-driving dataset with a full sensor suite including 6 cameras, 5 radars, lidar, GPS/IMU, and 3D annotations. The project uses `CAM_FRONT`, `RADAR_FRONT`, and camera-visible 3D annotations to create a tabular depth-estimation dataset.

Primary references:

- nuScenes official site: https://www.nuscenes.org/
- nuScenes paper: https://arxiv.org/abs/1903.11027
- nuScenes devkit: https://github.com/nutonomy/nuscenes-devkit

The raw nuScenes data is large and is not committed to this repository. Use the nuScenes mini split for a manageable local experiment.

## Quick Start: Synthetic Smoke Test

```bash
pip install -r requirements.txt
python src/train_fusion.py
```

The script writes results to `outputs/fusion_metrics.json`.

## Real nuScenes Workflow

Install the optional devkit and download nuScenes mini from the official site:

```bash
pip install nuscenes-devkit
python scripts/prepare_nuscenes.py --dataroot data/nuscenes
```

After placing nuScenes mini under `data/nuscenes`, export a fusion table:

```bash
python scripts/export_nuscenes_fusion_table.py \
  --dataroot data/nuscenes \
  --version v1.0-mini \
  --output data/nuscenes/radar_camera_depth.csv
```

Then train and compare depth regressors:

```bash
python src/train_real_fusion.py \
  --data-path data/nuscenes/radar_camera_depth.csv \
  --output-dir outputs/nuscenes_real
```

The training script writes:

- `metrics.json`
- `feature_importance.csv`
- `predictions.csv`
- `error_by_distance.csv`
- `error_by_category.csv`
- `model_comparison.png`
- `error_by_distance.png`
- `best_fusion_model.joblib`

## Research Question

The central experimental question is:

> Does radar-camera early fusion improve object-level depth estimation compared with camera-only and radar-only baselines on synchronized autonomous-driving sensor data?

The project evaluates this question with three model families:

1. Camera-only regression from projected 3D box and object-category features.
2. Radar-only regression from radar point statistics.
3. Early-fusion regression from camera and radar features together.

## Paper Draft

A paper-style manuscript draft is included at `paper/manuscript.md`. After running the real nuScenes experiments, update the result placeholders with generated tables from `outputs/nuscenes_real/`.

To render a simple HTML version:

```bash
make paper
```

## Methodology

The synthetic path approximates four kinds of signals:

- Visual object scale and texture strength
- Lighting and occlusion indicators
- Radar range, radial velocity, and reflected energy
- Ground-truth depth derived from a latent scene model

Three model families are compared:

- Camera-only depth model
- Radar-only depth model
- Early-fusion camera-radar model

The real path exports camera-derived 3D box geometry, radar point statistics, and object depth from nuScenes. It compares:

- camera-only regression
- radar-only regression
- early-fusion radar-camera regression

## Limitations

The tabular nuScenes workflow is a practical research baseline, not a dense pixel-wise depth network. It estimates object-level depth from exported annotation/radar-camera features. A production system should add image backbones, temporal radar accumulation, calibration-aware radar projection, and dense depth supervision.

## Publication Roadmap

1. Run nuScenes mini and verify the full pipeline.
2. Expand to a larger nuScenes subset.
3. Add temporal radar accumulation and stronger baselines.
4. Write final results in `paper/manuscript.md`.
5. Release the GitHub repository with reproducible outputs and submit to a student research venue, workshop, or preprint server.
