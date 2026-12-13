from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Polygon


def save_figure(figure, path):
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def save_reports(evaluation_results, models, dataset, output, imgsz):
    sns.set_theme(style="whitegrid")
    class_names = dataset.class_names
    metric_definitions = [
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1 Score"),
        ("map50", "mAP@0.5"),
        ("map50_95", "mAP@0.5:0.95"),
    ]
    model_labels = list(evaluation_results)
    model_colors = sns.color_palette("Set2", n_colors=len(model_labels))
    comparison_figure, comparison_axes = plt.subplots(2, 3, figsize=(18, 10))
    comparison_axes = comparison_axes.ravel()

    for axis, (metric_key, metric_title) in zip(comparison_axes, metric_definitions):
        values = [evaluation_results[model_key][metric_key] for model_key in model_labels]
        bars = axis.bar(model_labels, values, color=model_colors)
        axis.bar_label(bars, fmt="%.3f", padding=3)
        axis.set_title(metric_title)
        axis.set_ylabel("Score")
        axis.set_ylim(0.0, max(1.0, max(values, default=0.0) * 1.15))
        axis.tick_params(axis="x", rotation=20)
    comparison_figure.delaxes(comparison_axes[-1])
    comparison_figure.suptitle("Oriented YOLO Model Performance", fontsize=16)
    comparison_figure.tight_layout()
    save_figure(comparison_figure, output / "comparison.png")

    per_class_performance = pd.DataFrame(
        {
            model_key: metrics["per_class_map50_95"]
            for model_key, metrics in evaluation_results.items()
        }
    ).reindex(class_names)
    heatmap_figure, heatmap_axis = plt.subplots(figsize=(10, max(6, 0.45 * len(class_names))))
    sns.heatmap(
        per_class_performance,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        vmin=0,
        vmax=1,
        linewidths=0.4,
        cbar_kws={"label": "mAP@0.5:0.95"},
        ax=heatmap_axis,
    )
    heatmap_axis.set_title("Per-Class OBB Performance")
    heatmap_axis.set_xlabel("Model")
    heatmap_axis.set_ylabel("Class")
    heatmap_figure.tight_layout()
    save_figure(heatmap_figure, output / "per_class.png")
    per_class_performance.to_csv(output / "per_class.csv")
    radar, _ = create_radar_chart(evaluation_results)
    save_figure(radar, output / "radar.png")
    predictions, _ = plot_predictions_comparison(models, dataset, imgsz=imgsz)
    save_figure(predictions, output / "predictions.png")


def create_radar_chart(results):
    """
    Plot normalized evaluation metrics for multiple models on a radar chart.

    Args:
        results: Mapping from model names to metric dictionaries containing
            ``precision``, ``recall``, ``f1``, ``map50``, and ``map50_95``.

    Returns:
        A ``(figure, axis)`` tuple containing the Matplotlib polar chart.
    """

    if not results:
        raise ValueError("results cannot be empty.")
    radar_metrics = [
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1"),
        ("map50", "mAP50"),
        ("map50_95", "mAP50-95"),
    ]
    angles = np.linspace(0, 2 * np.pi, len(radar_metrics), endpoint=False).tolist()
    closed_angles = angles + angles[:1]
    figure, axis = plt.subplots(figsize=(9, 9), subplot_kw={"polar": True})
    colors = sns.color_palette("Set2", n_colors=len(results))
    for color, (model_key, metrics) in zip(colors, results.items()):
        values = [metrics[metric_key] for metric_key, _ in radar_metrics]
        closed_values = values + values[:1]
        axis.plot(closed_angles, closed_values, linewidth=2, label=model_key, color=color)
        axis.fill(closed_angles, closed_values, alpha=0.12, color=color)
    axis.set_xticks(angles)
    axis.set_xticklabels([label for _, label in radar_metrics])
    axis.set_ylim(0, 1)
    axis.set_title("Normalized OBB Model Comparison", pad=24)
    axis.legend(loc="upper right", bbox_to_anchor=(1.25, 1.12))
    figure.tight_layout()
    return figure, axis


def plot_predictions_comparison(models, dataset, image_indices=None, confidence=0.25, imgsz=640):
    """
    Compare ground-truth boxes with predictions from several YOLO models.

    Args:
        models: Mapping from display names to loaded YOLO model instances.
        dataset: Dataset yielding images, paths, and oriented-box annotations.
        image_indices: Optional sample indices; default set to the first three images.
        confidence: Minimum confidence passed to each model's prediction call.

    Returns:
        A ``(figure, axes)`` tuple containing the comparison grid.
    """

    if not models:
        raise ValueError("models cannot be empty.")
    if image_indices is None:
        image_indices = list(range(min(3, len(dataset))))
    image_indices = list(image_indices)
    if not image_indices:
        raise ValueError("At least one image index is required.")
    if any(index < 0 or index >= len(dataset) for index in image_indices):
        raise IndexError("An image index is outside the dataset range.")

    column_count = len(models) + 1
    figure, axes = plt.subplots(
        len(image_indices),
        column_count,
        figsize=(6 * column_count, 5 * len(image_indices)),
        squeeze=False,
    )
    for row_index, sample_index in enumerate(image_indices):
        sample = dataset[sample_index]
        axes[row_index, 0].imshow(sample["image"])
        for annotation in sample["annotations"]:
            points = np.asarray(annotation["pixel_coords"]).reshape(4, 2)
            axes[row_index, 0].add_patch(
                Polygon(points, closed=True, fill=False, edgecolor="red", linewidth=2)
            )
        axes[row_index, 0].set_title(f"Ground truth: {Path(sample['image_path']).name}")
        axes[row_index, 0].axis("off")

        for column_index, (model_key, model) in enumerate(models.items(), start=1):
            prediction = model.predict(
                source=sample["image_path"], conf=confidence, imgsz=imgsz, verbose=False
            )[0]
            rendered_prediction = cv2.cvtColor(prediction.plot(), cv2.COLOR_BGR2RGB)
            axes[row_index, column_index].imshow(rendered_prediction)
            for annotation in sample["annotations"]:
                points = np.asarray(annotation["pixel_coords"]).reshape(4, 2)
                axes[row_index, column_index].add_patch(
                    Polygon(
                        points,
                        closed=True,
                        fill=False,
                        edgecolor="red",
                        linewidth=1.5,
                        linestyle="--",
                    )
                )
            axes[row_index, column_index].set_title(
                f"{model_key} predictions; red dashed = ground truth"
            )
            axes[row_index, column_index].axis("off")
    figure.tight_layout()
    return figure, axes
