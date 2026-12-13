from time import perf_counter

import pandas as pd
from ultralytics import YOLO

from .dataset import load_split
from .plots import save_reports

MODELS = {
    "yolo11n-obb": "yolo11n-obb.pt",
    "yolo8n-obb": "yolov8n-obb.pt",
    "yolo8m-obb": "yolov8m-obb.pt",
}


def train(names, data, weights, output, epochs, batch, imgsz):
    """Keep successful runs available if another model fails."""
    trained = []
    for name in names:
        try:
            source = weights / MODELS[name]
            model = YOLO(str(source) if source.exists() else MODELS[name])
            start = perf_counter()
            model.train(
                data=str(data / "data.yaml"),
                epochs=epochs,
                batch=batch,
                imgsz=imgsz,
                task="obb",
                project=str(output),
                name=name,
                exist_ok=True,
                plots=True,
                seed=42,
                workers=0,
            )
            elapsed = perf_counter() - start
            if not model.trainer.best.is_file():
                raise FileNotFoundError(model.trainer.best)
            (output / name / "training_seconds.txt").write_text(str(elapsed))
            print(f"Trained {name} in {elapsed:.1f}s. Best weights at {model.trainer.best}")
            trained.append(name)
        except Exception as exc:
            print(f"Training failed for {name}: {exc}")
    return trained


def collect_metrics(box, class_names):
    precision, recall = float(box.mp), float(box.mr)
    total = precision + recall
    per_class = dict.fromkeys(class_names, float("nan"))
    for index, class_id in enumerate(box.ap_class_index):
        per_class[class_names[int(class_id)]] = float(box.ap[index])
    return {
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / total if total else 0.0,
        "map50": float(box.map50),
        "map50_95": float(box.map),
        "per_class_map50_95": per_class,
    }


def evaluate(names, data, checkpoints, output, batch, imgsz):
    dataset = load_split(data, "test")
    models, results, rows = {}, {}, []
    for name in names:
        run = checkpoints / name
        weights = run / "weights" / "best.pt"
        if not weights.is_file():
            raise FileNotFoundError(f"Missing {weights}. Train first or specify --checkpoints.")
        models[name] = YOLO(str(weights))
        start = perf_counter()
        result = models[name].val(
            data=str(data / "data.yaml"),
            split="test",
            batch=batch,
            imgsz=imgsz,
            task="obb",
            project=str(output),
            name=f"{name}_test",
            exist_ok=True,
            plots=True,
            workers=0,
        )
        elapsed = perf_counter() - start
        metrics = collect_metrics(result.box, dataset.class_names)
        results[name] = metrics
        timing = run / "training_seconds.txt"
        rows.append(
            {
                "model": name,
                **{k: v for k, v in metrics.items() if k != "per_class_map50_95"},
                "training_seconds": float(timing.read_text()) if timing.exists() else None,
                "evaluation_seconds": elapsed,
                "inference_ms_per_image": result.speed.get("inference"),
                "best_weights": str(weights),
            }
        )
    summary = pd.DataFrame(rows).sort_values("map50_95", ascending=False)
    summary.to_csv(output / "summary.csv", index=False)
    print(summary.to_string(index=False))
    save_reports(results, models, dataset, output, imgsz)
