# OBB Detection

Train and compare YOLO11n, YOLOv8n and YOLOv8m detectors on aerial imagery using oriented bounding boxes.

## Installation

Use Python 3.10 or later. Run these commands from the repository root.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
obb --help
```

## Dataset

The repository includes [DOTA Demo v1](data/dota-demo/README.md) with 40 training, 12 validation and 6 test images. A clone includes all images and labels. No Roboflow account or dataset download is required.

## Quick start

Inspect the DOTA Demo dataset, then train and evaluate one model for a single epoch.

```sh
obb inspect
obb train --models yolo11n-obb --epochs 1 --output runs/trial
obb evaluate --models yolo11n-obb --output runs/trial
```

Run `obb run` to inspect the dataset, train all three models and evaluate them on the test split. You can also invoke the CLI with `python -m obb_detection`.

## Configuration

| Option | Default | Purpose |
| --- | --- | --- |
| `--data` | `data/dota-demo` | Dataset directory containing `data.yaml` |
| `--weights` | `.` | Pretrained weights directory |
| `--output` | `runs/obb` | Training runs and evaluation reports |
| `--checkpoints` | Same as `--output` | Model directories used by `evaluate` |
| `--models` | All three | One or more of `yolo11n-obb`, `yolo8n-obb`, `yolo8m-obb` |
| `--epochs` | 50 | Training epochs |
| `--batch` | 8 | Images per batch |
| `--imgsz` | 640 | Input image size in pixels |

Ultralytics downloads missing pretrained weights. Trained checkpoints are excluded from Git. To evaluate existing checkpoints, pass their parent directory with `obb evaluate --checkpoints PATH`. Each model directory must contain `weights/best.pt`.

## Results

Choose a new output directory for each experiment to avoid overwriting results. Evaluation writes `summary.csv` ranked by mAP50–95, `per_class.csv` with per-class scores, and PNG charts and prediction overlays.

## Optional dataset download

To download a separate copy of DOTA Demo, set the `ROBOFLOW_API_KEY` environment variable and choose a new directory.

```sh
python -m pip install -e '.[download]'
obb download --data data/dota
obb inspect --data data/dota
```

## Tests

```sh
python -m unittest -v
```
