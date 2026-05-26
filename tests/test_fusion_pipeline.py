import sys
import unittest
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data import make_synthetic_fusion_dataset
from evaluate import regression_metrics


class FusionPipelineTest(unittest.TestCase):
    def test_dataset_shapes_are_consistent(self):
        dataset = make_synthetic_fusion_dataset(n_samples=25, seed=1)
        self.assertEqual(len(dataset.camera), 25)
        self.assertEqual(len(dataset.radar), 25)
        self.assertEqual(len(dataset.fusion), 25)
        self.assertEqual(len(dataset.depth), 25)
        self.assertEqual(len(dataset.fusion[0]), len(dataset.camera[0]) + len(dataset.radar[0]))

    def test_regression_metrics_are_valid(self):
        metrics = regression_metrics([1.0, 2.0, 3.0], [1.0, 2.5, 2.5])
        self.assertGreaterEqual(metrics["mae"], 0.0)
        self.assertGreaterEqual(metrics["rmse"], 0.0)


@unittest.skipIf(importlib.util.find_spec("pandas") is None, "pandas is not installed")
class RealFusionPipelineTest(unittest.TestCase):
    def test_split_modalities_uses_expected_prefixes(self):
        import pandas as pd
        from real_fusion_pipeline import split_modalities

        frame = pd.DataFrame(
            {
                "camera_bbox_width": [20.0, 30.0],
                "radar_range_mean": [18.5, 25.0],
                "category_name": ["vehicle.car", "human.pedestrian"],
                "depth_m": [19.0, 26.0],
            }
        )
        camera_x, radar_x, fusion_x, y = split_modalities(frame)
        self.assertEqual(len(camera_x.columns), 2)
        self.assertEqual(len(radar_x.columns), 1)
        self.assertEqual(len(fusion_x.columns), 3)
        self.assertEqual(y.tolist(), [19.0, 26.0])

    def test_prediction_frame_adds_error_columns(self):
        import pandas as pd
        from analysis import prediction_frame

        metadata = pd.DataFrame({"category_name": ["vehicle.car", "vehicle.truck"]})
        frame = prediction_frame([10.0, 30.0], [12.0, 27.0], metadata, "fusion")
        self.assertIn("abs_error_m", frame.columns)
        self.assertEqual(frame["model"].tolist(), ["fusion", "fusion"])


if __name__ == "__main__":
    unittest.main()
