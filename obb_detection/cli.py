import argparse
import os
from pathlib import Path


def download(root):
    if root.exists():
        raise FileExistsError(f"Choose an unused --data directory: {root}")
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        raise ValueError("Set ROBOFLOW_API_KEY to download DOTA Demo.")
    import yaml
    from roboflow import Roboflow

    project = Roboflow(api_key=key).workspace("rotated-object-detection").project("dota-demo")
    project.version(1).download("yolov8-obb", location=str(root))
    path = root / "data.yaml"
    config = yaml.safe_load(path.read_text())
    config.pop("path", None)
    config.update(train="train/images", val="valid/images", test="test/images")
    path.write_text(yaml.safe_dump(config, sort_keys=False))


def inspect_data(data, output):
    from .dataset import load_split
    from .plots import save_figure

    for split in ("train", "valid", "test"):
        dataset = load_split(data, split)
        print(f"{split}: {len(dataset)} pairs, {dataset.skipped_images} missing labels")
        if split == "train":
            for index in range(min(3, len(dataset))):
                figure, _ = dataset.visualize_sample(index)
                save_figure(figure, output / f"sample_{index}.png")


def main(argv=None):
    parser = argparse.ArgumentParser(description="DOTA Demo oriented YOLO workflow")
    parser.add_argument("command", choices=["download", "inspect", "train", "evaluate", "run"])
    parser.add_argument("--data", type=Path, default=Path("data/dota-demo"))
    parser.add_argument("--output", type=Path, default=Path("runs/obb"))
    parser.add_argument(
        "--weights", type=Path, default=Path("."), help="Pretrained weights directory"
    )
    parser.add_argument(
        "--checkpoints", type=Path, help="Training runs to evaluate (default: --output)"
    )
    parser.add_argument("--models", nargs="+", help="Model keys (default: all three)")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args(argv)
    data, output = args.data.resolve(), args.output.resolve()
    if args.command == "download":
        download(data)
        return 0

    import matplotlib

    matplotlib.use("Agg")
    output.mkdir(parents=True, exist_ok=True)
    if args.command in ("inspect", "run"):
        inspect_data(data, output)
        if args.command == "inspect":
            return 0

    from .workflow import MODELS, evaluate, train

    names = args.models or list(MODELS)
    if set(names).difference(MODELS):
        parser.error(f"Choose models from {', '.join(MODELS)}")
    selected = names
    if args.command in ("train", "run"):
        selected = train(names, data, args.weights, output, args.epochs, args.batch, args.imgsz)
    if selected and args.command in ("evaluate", "run"):
        checkpoints = args.checkpoints if args.command == "evaluate" else None
        evaluate(selected, data, (checkpoints or output).resolve(), output, args.batch, args.imgsz)
    return int(len(selected) != len(names))
