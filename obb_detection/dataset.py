from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from matplotlib.patches import Polygon
from torch.utils.data import Dataset


def read_names(root):
    names = yaml.safe_load((root / "data.yaml").read_text())["names"]
    if isinstance(names, dict):
        return [names[key] for key in sorted(names, key=int)]
    return list(names)


def load_split(root, split):
    return DOTAOBBDataset(root / split / "images", root / split / "labels", read_names(root))


class DOTAOBBDataset(Dataset):
    """
    Load paired images and DOTA style oriented bounding box labels.

    Each label row contains a class ID followed by four normalized (x, y)
    corner coordinates. Small boundary overshoots caused by rotation or cropping
    are preserved. Images without a matching label file are filtered out.
    """

    NORMALIZED_COORDINATE_TOLERANCE = 0.05

    def __init__(
        self, images_dir: str | Path, labels_dir: str | Path, class_names: list[str], transform=None
    ):
        """
        Initialize the dataset from image and label directories.

        Args:
            images_dir: Directory containing ``.jpg``, ``.jpeg``, or ``.png`` images.
            labels_dir: Directory containing same-stem DOTA label text files.
            class_names: Ordered class names indexed by annotation class IDs.
            transform: Optional callable applied to each RGB image after loading.
        """

        super().__init__()
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.class_names = list(class_names)
        self.num_classes = len(self.class_names)
        self.transform = transform

        if not self.images_dir.is_dir():
            raise FileNotFoundError(f"Images directory was not found: {self.images_dir}")
        if not self.labels_dir.is_dir():
            raise FileNotFoundError(f"Labels directory was not found: {self.labels_dir}")
        if not self.class_names:
            raise ValueError("class_names cannot be empty.")

        supported_extensions = {".jpg", ".jpeg", ".png"}
        image_files = sorted(
            path
            for path in self.images_dir.iterdir()
            if path.is_file() and path.suffix.lower() in supported_extensions
        )
        self.valid_samples = [
            (image_file, self.labels_dir / f"{image_file.stem}.txt")
            for image_file in image_files
            if (self.labels_dir / f"{image_file.stem}.txt").is_file()
        ]
        self.skipped_images = len(image_files) - len(self.valid_samples)
        if not self.valid_samples:
            raise ValueError(
                f"No image/label pairs were found in {self.images_dir} and {self.labels_dir}."
            )

    def __len__(self):
        """Returns the number of images that have matching label files."""

        return len(self.valid_samples)

    def __getitem__(self, idx):
        """
        Load one RGB image and its oriented bounding-box annotations.

        Args:
            idx: Zero-based index into the paired image-label samples.

        Returns:
            A dictionary containing the transformed ``image``, parsed ``annotations``,
            source ``image_path``, and original ``image_size`` as ``(height, width)``.
        """

        image_path, label_path = self.valid_samples[idx]
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise ValueError(f"OpenCV could not read image: {image_path}")
        image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        img_h, img_w = image.shape[:2]
        annotations = self.load_obb_annotations(label_path, img_w, img_h)
        if self.transform is not None:
            image = self.transform(image)
        return {
            "image": image,
            "annotations": annotations,
            "image_path": str(image_path),
            "image_size": (img_h, img_w),
        }

    def load_obb_annotations(self, label_path: Path, img_w: int, img_h: int):
        """
        Parse normalized DOTA labels and convert their corners to pixels.

        Corners may extend slightly beyond an image after rotation or cropping.
        Values within the configured tolerance are preserved without clipping.

        Args:
            label_path: Text file with one oriented bounding box per line.
            img_w: Image width in pixels.
            img_h: Image height in pixels.

        Returns:
            Annotation dictionaries with the class ID, class name, normalized
            ``obb_coords``, and image-space ``pixel_coords``.
        """

        annotations = []
        with Path(label_path).open("r", encoding="utf-8") as label_file:
            for line_number, line in enumerate(label_file, start=1):
                if not line.strip():
                    continue
                parts = line.split()
                if len(parts) != 9:
                    raise ValueError(
                        f"{label_path}:{line_number} must contain one class ID and eight coordinates."
                    )
                try:
                    class_id = int(parts[0])
                    coordinates = np.asarray(parts[1:9], dtype=np.float32)
                except ValueError as exc:
                    raise ValueError(f"Invalid annotation at {label_path}:{line_number}.") from exc
                if not 0 <= class_id < self.num_classes:
                    raise ValueError(
                        f"Class ID {class_id} is out of range at {label_path}:{line_number}."
                    )
                if not np.isfinite(coordinates).all():
                    raise ValueError(f"Coordinates must be finite at {label_path}:{line_number}.")
                coordinate_min = -self.NORMALIZED_COORDINATE_TOLERANCE
                coordinate_max = 1.0 + self.NORMALIZED_COORDINATE_TOLERANCE
                if ((coordinates < coordinate_min) | (coordinates > coordinate_max)).any():
                    raise ValueError(
                        f"Coordinates must be normalized within "
                        f"[{coordinate_min:.2f}, {coordinate_max:.2f}] "
                        f"at {label_path}:{line_number}."
                    )
                pixel_coordinates = coordinates.copy()
                pixel_coordinates[0::2] *= img_w
                pixel_coordinates[1::2] *= img_h
                annotations.append(
                    {
                        "class_id": class_id,
                        "class_name": self.class_names[class_id],
                        "obb_coords": coordinates.tolist(),
                        "pixel_coords": pixel_coordinates.tolist(),
                    }
                )
        return annotations

    def visualize_sample(self, idx: int, figsize=(12, 8)):
        """
        Plot a dataset image with its labeled oriented bounding boxes.

        Args:
            idx: Index of the sample to display.
            figsize: Matplotlib figure size in inches as ``(width, height)``.

        Returns:
            A ``(figure, axis)`` tuple for customization or display.
        """

        sample = self[idx]
        image = sample["image"]
        if torch.is_tensor(image):
            image = image.detach().cpu().numpy()
            if image.ndim == 3 and image.shape[0] in (1, 3, 4):
                image = np.transpose(image, (1, 2, 0))
        image = np.asarray(image)
        figure, axis = plt.subplots(figsize=figsize)
        axis.imshow(image.squeeze() if image.ndim == 3 and image.shape[-1] == 1 else image)
        color_map = plt.get_cmap("tab20", max(self.num_classes, 1))
        for annotation in sample["annotations"]:
            points = np.asarray(annotation["pixel_coords"], dtype=float).reshape(4, 2)
            closed_points = np.vstack((points, points[0]))
            color = color_map(annotation["class_id"])
            axis.plot(closed_points[:, 0], closed_points[:, 1], color=color, linewidth=2)
            axis.add_patch(
                Polygon(points, closed=True, facecolor=color, edgecolor="none", alpha=0.18)
            )
            center_x, center_y = points.mean(axis=0)
            axis.text(
                center_x,
                center_y,
                annotation["class_name"],
                color="white",
                fontsize=9,
                ha="center",
                va="center",
                bbox={"facecolor": color, "alpha": 0.8, "pad": 2},
            )
        axis.set_title(f"Sample {idx}: {Path(sample['image_path']).name}")
        axis.axis("off")
        figure.tight_layout()
        return figure, axis
