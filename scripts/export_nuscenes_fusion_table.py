from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path


def radar_statistics(radar_path: Path) -> dict[str, float]:
    from nuscenes.utils.data_classes import RadarPointCloud

    if not radar_path.exists():
        return empty_radar_stats()
    points = RadarPointCloud.from_file(str(radar_path)).points
    if points.shape[1] == 0:
        return empty_radar_stats()
    xs = points[0, :]
    ys = points[1, :]
    ranges = (xs**2 + ys**2) ** 0.5
    rcs = points[5, :] if points.shape[0] > 5 else ranges * 0
    vx = points[8, :] if points.shape[0] > 8 else ranges * 0
    vy = points[9, :] if points.shape[0] > 9 else ranges * 0
    speeds = (vx**2 + vy**2) ** 0.5
    return {
        "radar_point_count": float(points.shape[1]),
        "radar_range_min": float(ranges.min()),
        "radar_range_mean": float(ranges.mean()),
        "radar_range_std": float(ranges.std()),
        "radar_rcs_mean": float(rcs.mean()),
        "radar_velocity_mean": float(speeds.mean()),
    }


def empty_radar_stats() -> dict[str, float]:
    return {
        "radar_point_count": 0.0,
        "radar_range_min": 0.0,
        "radar_range_mean": 0.0,
        "radar_range_std": 0.0,
        "radar_rcs_mean": 0.0,
        "radar_velocity_mean": 0.0,
    }


def projected_box_features(box, intrinsic) -> dict[str, float]:
    import numpy as np
    from nuscenes.utils.geometry_utils import view_points

    corners_3d = box.corners()
    corners_2d = view_points(corners_3d, intrinsic, normalize=True)[:2, :]
    width = float(np.max(corners_2d[0]) - np.min(corners_2d[0]))
    height = float(np.max(corners_2d[1]) - np.min(corners_2d[1]))
    center_x = float(np.mean(corners_2d[0]))
    center_y = float(np.mean(corners_2d[1]))
    return {
        "camera_bbox_width": max(width, 0.0),
        "camera_bbox_height": max(height, 0.0),
        "camera_bbox_area": max(width, 0.0) * max(height, 0.0),
        "camera_center_x": center_x,
        "camera_center_y": center_y,
        "camera_box_width_m": float(box.wlh[0]),
        "camera_box_length_m": float(box.wlh[1]),
        "camera_box_height_m": float(box.wlh[2]),
    }


def export_table(dataroot: Path, version: str, output: Path, max_samples: int | None = None) -> None:
    from nuscenes import NuScenes
    from nuscenes.utils.geometry_utils import BoxVisibility

    nusc = NuScenes(version=version, dataroot=str(dataroot), verbose=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []

    for sample_index, sample in enumerate(nusc.sample):
        if max_samples is not None and sample_index >= max_samples:
            break
        if "CAM_FRONT" not in sample["data"] or "RADAR_FRONT" not in sample["data"]:
            continue
        cam_token = sample["data"]["CAM_FRONT"]
        radar_token = sample["data"]["RADAR_FRONT"]
        _, boxes, camera_intrinsic = nusc.get_sample_data(cam_token, box_vis_level=BoxVisibility.ANY)
        radar_sd = nusc.get("sample_data", radar_token)
        radar_stats = radar_statistics(dataroot / radar_sd["filename"])

        for box in boxes:
            depth_m = float(box.center[2])
            if not math.isfinite(depth_m) or depth_m <= 0:
                continue
            row = {
                "sample_token": sample["token"],
                "category_name": box.name,
                "depth_m": depth_m,
            }
            row.update(projected_box_features(box, camera_intrinsic))
            row.update(radar_stats)
            rows.append(row)

    if not rows:
        raise RuntimeError("No rows were exported. Check nuScenes dataroot/version and sensor files.")

    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Exported {len(rows)} radar-camera depth rows to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a nuScenes CAM_FRONT/RADAR_FRONT depth table.")
    parser.add_argument("--dataroot", default="data/nuscenes")
    parser.add_argument("--version", default="v1.0-mini")
    parser.add_argument("--output", default="data/nuscenes/radar_camera_depth.csv")
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()
    export_table(Path(args.dataroot), args.version, Path(args.output), args.max_samples)


if __name__ == "__main__":
    main()
