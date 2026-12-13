import tempfile
import unittest
from pathlib import Path

from obb_detection.dataset import DOTAOBBDataset

DATA_ROOT = Path(__file__).resolve().parents[1] / "data" / "dota-demo"
CLASS_NAMES = ["harbor", "large-vehicle", "plane", "ship", "small-vehicle"]


class DOTAOBBDatasetBoundaryTests(unittest.TestCase):
    def make_dataset(self, split):
        return DOTAOBBDataset(
            DATA_ROOT / split / "images",
            DATA_ROOT / split / "labels",
            CLASS_NAMES,
        )

    def test_all_supplied_samples_load(self):
        split_counts = {}
        loaded = 0
        for split in ("train", "valid", "test"):
            dataset = self.make_dataset(split)
            split_counts[split] = len(dataset)
            for index in range(len(dataset)):
                dataset[index]
                loaded += 1

        self.assertEqual(split_counts, {"train": 40, "valid": 12, "test": 6})
        self.assertEqual(loaded, 58)

    def test_slight_boundary_overshoot_is_preserved(self):
        dataset = self.make_dataset("train")
        label_path = (
            DATA_ROOT / "train" / "labels" / "P0032_png.rf.f45fa819c992aaec83b56e6c705dd8da.txt"
        )

        annotations = dataset.load_obb_annotations(label_path, 640, 640)
        normalized_minimum = min(annotations[6]["obb_coords"])
        pixel_minimum = min(annotations[6]["pixel_coords"][0::2])

        self.assertAlmostEqual(normalized_minimum, -0.017790338, places=6)
        self.assertAlmostEqual(pixel_minimum, normalized_minimum * 640, places=4)

    def test_coordinate_beyond_tolerance_is_rejected(self):
        dataset = self.make_dataset("test")
        with tempfile.TemporaryDirectory() as temp_dir:
            label_path = Path(temp_dir) / "invalid.txt"
            label_path.write_text(
                "0 -0.051 0.1 0.2 0.1 0.2 0.2 0.1 0.2\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, r"\[-0\.05, 1\.05\]"):
                dataset.load_obb_annotations(label_path, 640, 640)


if __name__ == "__main__":
    unittest.main()
