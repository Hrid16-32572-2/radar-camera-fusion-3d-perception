from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass
class FusionDataset:
    camera: list[list[float]]
    radar: list[list[float]]
    fusion: list[list[float]]
    depth: list[float]


def make_synthetic_fusion_dataset(n_samples: int = 2500, seed: int = 42) -> FusionDataset:
    """Create synthetic paired camera and radar features for depth estimation."""
    rng = random.Random(seed)
    camera: list[list[float]] = []
    radar: list[list[float]] = []
    fusion: list[list[float]] = []
    depth: list[float] = []

    for _ in range(n_samples):
        true_depth = rng.uniform(2.0, 80.0)
        object_height = rng.uniform(1.2, 4.5)
        lighting = rng.betavariate(4.0, 2.0)
        occlusion = rng.betavariate(1.5, 6.0)
        texture = rng.betavariate(3.0, 3.0)

        apparent_scale = object_height / true_depth + rng.gauss(0, 0.012)
        edge_density = texture * lighting * (1.0 - 0.55 * occlusion) + rng.gauss(0, 0.05)
        blur = min(1.0, max(0.0, true_depth / 95.0 + occlusion * 0.35 + rng.gauss(0, 0.04)))
        camera_confidence = min(1.0, max(0.0, lighting * (1.0 - occlusion)))

        radar_range = true_depth + rng.gauss(0, 1.6 + 2.2 * occlusion)
        radial_velocity = rng.gauss(0, 9.0)
        reflected_power = 1.0 / math.pow(true_depth, 2) * rng.uniform(80, 160)
        radar_snr = min(1.0, max(0.0, rng.gauss(0.75, 0.12) - 0.25 * occlusion))

        camera_row = [apparent_scale, edge_density, blur, lighting, texture, camera_confidence]
        radar_row = [radar_range, radial_velocity, reflected_power, radar_snr]
        camera.append(camera_row)
        radar.append(radar_row)
        fusion.append(camera_row + radar_row)
        depth.append(true_depth)

    return FusionDataset(camera=camera, radar=radar, fusion=fusion, depth=depth)
