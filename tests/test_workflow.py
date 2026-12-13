import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from obb_detection.cli import main
from obb_detection.workflow import collect_metrics


class WorkflowTests(unittest.TestCase):
    def test_absent_classes_and_zero_detections(self):
        box = SimpleNamespace(mp=0, mr=0, map50=0, map=0, ap_class_index=[1], ap=[0])
        metrics = collect_metrics(box, ["ship", "plane"])
        self.assertEqual(metrics["f1"], 0)
        self.assertTrue(math.isnan(metrics["per_class_map50_95"]["ship"]))
        self.assertEqual(metrics["per_class_map50_95"]["plane"], 0)

    @patch("obb_detection.cli.inspect_data")
    @patch("obb_detection.workflow.train", return_value=["yolo11n-obb"])
    @patch("obb_detection.workflow.evaluate")
    def test_run_only_evaluates_successful_models(self, evaluate, train, inspect_data):
        status = main(["run", "--models", "yolo11n-obb", "yolo8n-obb"])
        self.assertEqual(status, 1)
        self.assertEqual(evaluate.call_args.args[0], ["yolo11n-obb"])
