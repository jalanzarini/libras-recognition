"""Paired image-and-landmark data and EfficientNet fusion training utilities."""

from __future__ import annotations

import json
import random
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal, Mapping, Sequence

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from src.landmark_svm import FEATURE_COUNT, LETTERS, normalize_landmarks


DEFAULT_IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
InputMode = Literal["image", "landmarks", "multimodal"]
MODEL_TYPES = ("image_only", "landmarks_only", "multimodal")


@dataclass(frozen=True)
class PairedSample:
    """A hand-crop image, its matching landmark sidecar, and folder label."""

    image_path: Path
    landmark_path: Path
    label: str


@dataclass(frozen=True)
class ImageSample:
    """An image-only sample with its path and folder-derived label."""

    image_path: Path
    label: str


def discover_image_samples(
    dataset_dir: Path | str,
    split: str = "training",
    letters: Sequence[str] = LETTERS,
) -> tuple[ImageSample, ...]:
    """Discover labeled image files in a split/class-folder dataset."""
    split_dir = Path(dataset_dir) / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Dataset split directory not found: {split_dir}")

    supported_suffixes = {".jpg", ".jpeg", ".png", ".bmp"}
    samples = []
    for letter in letters:
        class_dir = split_dir / letter
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Class directory not found: {class_dir}")

        images = sorted(
            path
            for path in class_dir.iterdir()
            if path.is_file() and path.suffix.lower() in supported_suffixes
        )
        if not images:
            raise ValueError(f"No supported images found for class {letter} in {class_dir}")
        samples.extend(ImageSample(image_path, letter) for image_path in images)

    return tuple(samples)


def discover_paired_samples(
    data_dir: Path | str,
    letters: Sequence[str] = LETTERS,
) -> tuple[PairedSample, ...]:
    """Find JPEGs and require a same-basename MediaPipe sidecar for each."""
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    samples = []
    for letter in letters:
        class_dir = data_dir / letter
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Class directory not found: {class_dir}")

        images = sorted(class_dir.glob("*.jpg"))
        if not images:
            raise ValueError(f"No .jpg images found for class {letter} in {class_dir}")

        for image_path in images:
            landmark_path = image_path.with_suffix(".landmarks.json")
            if not landmark_path.is_file():
                raise FileNotFoundError(
                    f"Missing landmark sidecar for image {image_path}: {landmark_path}"
                )
            samples.append(PairedSample(image_path, landmark_path, letter))

    return tuple(samples)


def stage_dataset_locally(
    source_dir: Path | str,
    destination_dir: Path | str,
) -> Path:
    """Copy a Drive-mounted dataset to local storage once per runtime."""
    source_dir = Path(source_dir)
    destination_dir = Path(destination_dir)
    marker_name = ".libras_dataset_ready"

    if destination_dir.is_dir():
        if (destination_dir / marker_name).is_file():
            return destination_dir
        raise FileExistsError(
            f"Local dataset destination is incomplete: {destination_dir}"
        )
    if destination_dir.exists():
        raise FileExistsError(
            f"Local dataset destination is not a directory: {destination_dir}"
        )
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Source dataset directory not found: {source_dir}")

    destination_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = destination_dir.with_name(f"{destination_dir.name}.staging")
    if staging_dir.exists():
        raise FileExistsError(f"Incomplete dataset staging path exists: {staging_dir}")

    try:
        shutil.copytree(source_dir, staging_dir)
        (staging_dir / marker_name).write_text("complete\n", encoding="utf-8")
        staging_dir.replace(destination_dir)
    except BaseException:
        if staging_dir.is_dir():
            shutil.rmtree(staging_dir)
        raise

    return destination_dir


def stratified_split_samples(
    samples: Sequence[PairedSample],
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
    random_state: int = 42,
) -> tuple[tuple[PairedSample, ...], tuple[PairedSample, ...], tuple[PairedSample, ...]]:
    """Create disjoint stratified train, validation, and final-test partitions."""
    if not samples:
        raise ValueError("At least one paired sample is required")
    if not 0 < validation_fraction < 1 or not 0 < test_fraction < 1:
        raise ValueError("Validation and test fractions must be between 0 and 1")
    if validation_fraction + test_fraction >= 1:
        raise ValueError("Validation and test fractions must sum to less than 1")

    from sklearn.model_selection import train_test_split

    labels = np.asarray([sample.label for sample in samples])
    indices = np.arange(len(samples))
    train_indices, holdout_indices = train_test_split(
        indices,
        test_size=validation_fraction + test_fraction,
        random_state=random_state,
        stratify=labels,
    )
    validation_share = validation_fraction / (validation_fraction + test_fraction)
    validation_indices, test_indices = train_test_split(
        holdout_indices,
        train_size=validation_share,
        random_state=random_state + 1,
        stratify=labels[holdout_indices],
    )

    return tuple(samples[index] for index in train_indices), tuple(
        samples[index] for index in validation_indices
    ), tuple(samples[index] for index in test_indices)


def stratified_train_validation_split(
    samples: Sequence[ImageSample | PairedSample],
    validation_fraction: float = 0.15,
    random_state: int = 42,
) -> tuple[tuple[ImageSample | PairedSample, ...], tuple[ImageSample | PairedSample, ...]]:
    """Split a labeled training partition into disjoint stratified subsets."""
    if not samples:
        raise ValueError("At least one sample is required")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")

    from sklearn.model_selection import train_test_split

    labels = np.asarray([sample.label for sample in samples])
    indices = np.arange(len(samples))
    train_indices, validation_indices = train_test_split(
        indices,
        test_size=validation_fraction,
        random_state=random_state,
        stratify=labels,
    )
    return tuple(samples[index] for index in train_indices), tuple(
        samples[index] for index in validation_indices
    )


def _default_image_tensor(image: Image.Image, image_size: int) -> torch.Tensor:
    """Resize without changing aspect ratio, pad, tensorize, and ImageNet-normalize."""
    contained = ImageOps.contain(
        image.convert("RGB"),
        (image_size, image_size),
        method=Image.Resampling.BILINEAR,
    )
    canvas = Image.new("RGB", (image_size, image_size), (0, 0, 0))
    offset = ((image_size - contained.width) // 2, (image_size - contained.height) // 2)
    canvas.paste(contained, offset)

    pixels = np.asarray(canvas, dtype=np.float32) / 255.0
    image_tensor = torch.from_numpy(pixels.copy()).permute(2, 0, 1)
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32)[:, None, None]
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32)[:, None, None]
    return (image_tensor - mean) / std


def _read_normalized_landmarks(sample: PairedSample) -> np.ndarray:
    try:
        payload = json.loads(Path(sample.landmark_path).read_text(encoding="utf-8"))
        return normalize_landmarks(payload["landmarks"])
    except (OSError, KeyError, json.JSONDecodeError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid landmark sidecar: {sample.landmark_path}") from error


def _label_indices(samples: Sequence[ImageSample | PairedSample]) -> dict[str, int]:
    label_to_index = {label: index for index, label in enumerate(LETTERS)}
    unknown_labels = sorted({sample.label for sample in samples} - label_to_index.keys())
    if unknown_labels:
        raise ValueError(f"Unsupported class labels: {unknown_labels}")
    return label_to_index


class PairedHandDataset(Dataset):
    """Load an RGB crop and wrist-relative landmarks as one supervised sample."""

    def __init__(
        self,
        samples: Sequence[PairedSample],
        image_size: int = DEFAULT_IMAGE_SIZE,
        image_transform: Callable[[Image.Image], torch.Tensor] | None = None,
        augment: bool = False,
        flip_probability: float = 0.5,
    ) -> None:
        if image_size <= 0:
            raise ValueError("image_size must be positive")
        if not 0.0 <= flip_probability <= 1.0:
            raise ValueError("flip_probability must be between 0 and 1")

        self.samples = tuple(samples)
        self.image_size = image_size
        self.image_transform = image_transform
        self.augment = augment
        self.flip_probability = flip_probability
        self.label_to_index = _label_indices(self.samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        sample = self.samples[index]
        features = _read_normalized_landmarks(sample)

        with Image.open(sample.image_path) as source_image:
            image = source_image.convert("RGB")

        if self.augment and random.random() < self.flip_probability:
            image = ImageOps.mirror(image)
            features = features.reshape(21, 3).copy()
            features[:, 0] *= -1.0
            features = features.reshape(FEATURE_COUNT)

        if self.image_transform is None:
            image_tensor = _default_image_tensor(image, self.image_size)
        else:
            image_tensor = self.image_transform(image)
            if not isinstance(image_tensor, torch.Tensor):
                raise TypeError("image_transform must return a torch.Tensor")

        return (
            image_tensor,
            torch.as_tensor(features, dtype=torch.float32),
            self.label_to_index[sample.label],
        )


class ImageOnlyHandDataset(Dataset):
    """Load only crop pixels and folder labels; sidecars are never read."""

    def __init__(
        self,
        samples: Sequence[ImageSample | PairedSample],
        image_size: int = DEFAULT_IMAGE_SIZE,
        image_transform: Callable[[Image.Image], torch.Tensor] | None = None,
        augment: bool = False,
        flip_probability: float = 0.5,
    ) -> None:
        if image_size <= 0:
            raise ValueError("image_size must be positive")
        if not 0.0 <= flip_probability <= 1.0:
            raise ValueError("flip_probability must be between 0 and 1")

        self.samples = tuple(samples)
        self.image_size = image_size
        self.image_transform = image_transform
        self.augment = augment
        self.flip_probability = flip_probability
        self.label_to_index = _label_indices(self.samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        sample = self.samples[index]
        with Image.open(sample.image_path) as source_image:
            image = source_image.convert("RGB")

        if self.augment and random.random() < self.flip_probability:
            image = ImageOps.mirror(image)

        if self.image_transform is None:
            image_tensor = _default_image_tensor(image, self.image_size)
        else:
            image_tensor = self.image_transform(image)
            if not isinstance(image_tensor, torch.Tensor):
                raise TypeError("image_transform must return a torch.Tensor")

        return image_tensor, self.label_to_index[sample.label]


class LandmarkOnlyHandDataset(Dataset):
    """Load only wrist-relative landmark sidecars and folder labels."""

    def __init__(
        self,
        samples: Sequence[PairedSample],
        augment: bool = False,
        flip_probability: float = 0.5,
    ) -> None:
        if not 0.0 <= flip_probability <= 1.0:
            raise ValueError("flip_probability must be between 0 and 1")

        self.samples = tuple(samples)
        self.augment = augment
        self.flip_probability = flip_probability
        self.label_to_index = _label_indices(self.samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        sample = self.samples[index]
        features = _read_normalized_landmarks(sample)
        if self.augment and random.random() < self.flip_probability:
            features = features.reshape(21, 3).copy()
            features[:, 0] *= -1.0
            features = features.reshape(FEATURE_COUNT)
        return torch.as_tensor(features, dtype=torch.float32), self.label_to_index[sample.label]


class ImageOnlyClassifier(nn.Module):
    """Classify a hand crop from EfficientNet image features only."""

    def __init__(
        self,
        image_backbone: nn.Module,
        image_feature_dim: int,
        num_classes: int = len(LETTERS),
    ) -> None:
        super().__init__()
        if image_feature_dim <= 0 or num_classes < 2:
            raise ValueError("image_feature_dim must be positive and num_classes at least 2")
        self.image_backbone = image_backbone
        self.image_feature_dim = image_feature_dim
        self.num_classes = num_classes
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(image_feature_dim, num_classes),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("images must have shape (batch, 3, height, width)")
        image_features = self.image_backbone(images)
        if image_features.ndim > 2:
            image_features = torch.flatten(image_features, start_dim=1)
        if image_features.ndim != 2 or image_features.shape[1] != self.image_feature_dim:
            raise ValueError(
                f"image_backbone must return {self.image_feature_dim} features per sample"
            )
        return self.classifier(image_features)


class LandmarkOnlyClassifier(nn.Module):
    """Classify a sign from 63 wrist-relative landmark values only."""

    def __init__(self, num_classes: int = len(LETTERS)) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError("num_classes must be at least 2")
        self.num_classes = num_classes
        self.landmark_encoder = nn.Sequential(
            nn.Linear(FEATURE_COUNT, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, landmarks: torch.Tensor) -> torch.Tensor:
        if landmarks.ndim != 2 or landmarks.shape[1] != FEATURE_COUNT:
            raise ValueError(f"landmarks must have shape (batch, {FEATURE_COUNT})")
        return self.classifier(self.landmark_encoder(landmarks))


class FusionClassifier(nn.Module):
    """Fuse image-backbone features with an MLP embedding of 63 landmarks."""

    def __init__(
        self,
        image_backbone: nn.Module,
        image_feature_dim: int,
        num_classes: int = len(LETTERS),
        landmark_feature_dim: int = FEATURE_COUNT,
    ) -> None:
        super().__init__()
        if image_feature_dim <= 0 or num_classes < 2:
            raise ValueError("image_feature_dim must be positive and num_classes at least 2")
        if landmark_feature_dim != FEATURE_COUNT:
            raise ValueError(f"landmark_feature_dim must be {FEATURE_COUNT}")

        self.image_backbone = image_backbone
        self.image_feature_dim = image_feature_dim
        self.num_classes = num_classes
        self.landmark_encoder = nn.Sequential(
            nn.Linear(landmark_feature_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Linear(image_feature_dim + 64, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, images: torch.Tensor, landmarks: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("images must have shape (batch, 3, height, width)")
        if landmarks.ndim != 2 or landmarks.shape[1] != FEATURE_COUNT:
            raise ValueError(f"landmarks must have shape (batch, {FEATURE_COUNT})")
        if images.shape[0] != landmarks.shape[0]:
            raise ValueError("image and landmark batch sizes must match")

        image_features = self.image_backbone(images)
        if image_features.ndim > 2:
            image_features = torch.flatten(image_features, start_dim=1)
        if image_features.ndim != 2 or image_features.shape[1] != self.image_feature_dim:
            raise ValueError(
                f"image_backbone must return {self.image_feature_dim} features per sample"
            )

        landmark_features = self.landmark_encoder(landmarks)
        fused_features = torch.cat((image_features, landmark_features), dim=1)
        return self.classifier(fused_features)


def build_efficientnet_b0_fusion(
    num_classes: int = len(LETTERS),
    pretrained: bool = True,
) -> FusionClassifier:
    """Build an EfficientNet-B0 image branch with a fused landmark branch."""
    from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
    backbone = efficientnet_b0(weights=weights)
    image_feature_dim = backbone.classifier[1].in_features
    backbone.classifier = nn.Identity()
    return FusionClassifier(backbone, image_feature_dim, num_classes=num_classes)


def build_efficientnet_b0_image_classifier(
    num_classes: int = len(LETTERS),
    pretrained: bool = True,
) -> ImageOnlyClassifier:
    """Build an EfficientNet-B0 classifier that receives image pixels only."""
    from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
    backbone = efficientnet_b0(weights=weights)
    image_feature_dim = backbone.classifier[1].in_features
    backbone.classifier = nn.Identity()
    return ImageOnlyClassifier(backbone, image_feature_dim, num_classes=num_classes)


def efficientnet_b0_image_transform(
    image_size: int = DEFAULT_IMAGE_SIZE,
    pretrained: bool = True,
) -> Callable[[Image.Image], torch.Tensor]:
    """Return torchvision preprocessing compatible with EfficientNet-B0 weights."""
    from torchvision.models import EfficientNet_B0_Weights
    from torchvision.transforms import (
        CenterCrop,
        Compose,
        InterpolationMode,
        Normalize,
        Resize,
        ToTensor,
    )

    if pretrained and image_size == DEFAULT_IMAGE_SIZE:
        return EfficientNet_B0_Weights.DEFAULT.transforms()

    resize_size = int(round(image_size * 256 / 224))
    return Compose(
        [
            Resize(resize_size, interpolation=InterpolationMode.BICUBIC),
            CenterCrop(image_size),
            ToTensor(),
            Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def _train_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    input_mode: InputMode,
) -> float:
    model.train()
    total_loss = 0.0
    total_samples = 0
    for batch in data_loader:
        inputs, labels = _prepare_batch(batch, input_mode, device)

        optimizer.zero_grad(set_to_none=True)
        logits = _forward_for_mode(model, inputs, input_mode)
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    if not total_samples:
        raise ValueError("Training data loader is empty")
    return total_loss / total_samples


def _prepare_batch(
    batch: Sequence[torch.Tensor],
    input_mode: InputMode,
    device: torch.device,
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
    if input_mode not in ("image", "landmarks", "multimodal"):
        raise ValueError(f"Unsupported input_mode: {input_mode}")
    if not isinstance(batch, (tuple, list)) or len(batch) not in (2, 3):
        raise ValueError("Batches must contain modality tensors and labels")

    labels = batch[-1].to(device, non_blocking=True)
    if input_mode == "image":
        inputs = (batch[0].to(device, non_blocking=True),)
    elif input_mode == "landmarks":
        landmark_batch = batch[0] if len(batch) == 2 else batch[1]
        inputs = (landmark_batch.to(device, non_blocking=True),)
    else:
        if len(batch) != 3:
            raise ValueError("Multimodal batches must contain images, landmarks, and labels")
        inputs = (
            batch[0].to(device, non_blocking=True),
            batch[1].to(device, non_blocking=True),
        )
    return inputs, labels


def _forward_for_mode(
    model: nn.Module,
    inputs: tuple[torch.Tensor, ...],
    input_mode: InputMode,
) -> torch.Tensor:
    if input_mode == "image":
        return model(inputs[0])
    if input_mode == "landmarks":
        return model(inputs[0])
    if input_mode == "multimodal":
        return model(inputs[0], inputs[1])
    raise ValueError(f"Unsupported input_mode: {input_mode}")


def evaluate_classifier(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device | str,
    input_mode: InputMode,
) -> dict:
    """Return common loss, accuracy, macro scores, and confusion matrix."""
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )

    device = torch.device(device)
    model.eval()
    total_loss = 0.0
    total_samples = 0
    targets_all = []
    predictions_all = []

    with torch.no_grad():
        for batch in data_loader:
            inputs, labels = _prepare_batch(batch, input_mode, device)
            logits = _forward_for_mode(model, inputs, input_mode)
            total_loss += F.cross_entropy(logits, labels, reduction="sum").item()
            total_samples += labels.size(0)
            targets_all.extend(labels.cpu().tolist())
            predictions_all.extend(logits.argmax(dim=1).cpu().tolist())

    if not total_samples:
        raise ValueError("Evaluation data loader is empty")
    class_labels = list(range(model.num_classes))
    common_metric_args = {
        "labels": class_labels,
        "average": "macro",
        "zero_division": 0,
    }
    return {
        "loss": total_loss / total_samples,
        "accuracy": float(accuracy_score(targets_all, predictions_all)),
        "macro_f1": float(
            f1_score(targets_all, predictions_all, **common_metric_args)
        ),
        "macro_precision": float(
            precision_score(targets_all, predictions_all, **common_metric_args)
        ),
        "macro_recall": float(
            recall_score(targets_all, predictions_all, **common_metric_args)
        ),
        "confusion_matrix": confusion_matrix(
            targets_all, predictions_all, labels=class_labels
        ),
    }


def evaluate_fusion_model(
    model: FusionClassifier,
    data_loader: DataLoader,
    device: torch.device | str,
) -> dict:
    """Backward-compatible evaluator for the fused model."""
    return evaluate_classifier(model, data_loader, device, input_mode="multimodal")


def fit_classifier(
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    device: torch.device | str,
    input_mode: InputMode,
    epochs: int = 30,
    patience: int = 6,
    learning_rate: float = 1e-4,
    weight_decay: float = 1e-4,
    progress_callback: Callable[[dict], None] | None = None,
) -> dict:
    """Train one variant, report completed epochs, and restore its best state."""
    if input_mode not in ("image", "landmarks", "multimodal"):
        raise ValueError(f"Unsupported input_mode: {input_mode}")
    if epochs < 1 or patience < 1:
        raise ValueError("epochs and patience must be positive")
    if learning_rate <= 0 or weight_decay < 0:
        raise ValueError("learning_rate must be positive and weight_decay nonnegative")

    device = torch.device(device)
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    history = []
    best_key = None
    best_state = None
    best_epoch = 0
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        epoch_started = time.perf_counter()
        train_loss = _train_epoch(model, train_loader, optimizer, device, input_mode)
        validation = evaluate_classifier(
            model, validation_loader, device, input_mode=input_mode
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation["loss"],
                "validation_accuracy": validation["accuracy"],
                "validation_macro_f1": validation["macro_f1"],
                "validation_macro_precision": validation["macro_precision"],
                "validation_macro_recall": validation["macro_recall"],
            }
        )

        stop_early = False
        score = (validation["macro_f1"], -validation["loss"])
        if best_key is None or score > best_key:
            best_key = score
            best_epoch = epoch
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            stop_early = epochs_without_improvement >= patience

        if progress_callback is not None:
            progress_callback(
                {
                    **history[-1],
                    "total_epochs": epochs,
                    "best_epoch": best_epoch,
                    "is_best": best_epoch == epoch,
                    "epoch_seconds": time.perf_counter() - epoch_started,
                }
            )

        if stop_early:
            break

    model.load_state_dict(best_state)
    return {"epochs": history, "best_epoch": best_epoch}


def fit_fusion_model(
    model: FusionClassifier,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    device: torch.device | str,
    epochs: int = 30,
    patience: int = 6,
    learning_rate: float = 1e-4,
    weight_decay: float = 1e-4,
) -> dict:
    """Backward-compatible trainer for the fused model."""
    return fit_classifier(
        model,
        train_loader,
        validation_loader,
        device,
        input_mode="multimodal",
        epochs=epochs,
        patience=patience,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
    )


def _json_safe(value):
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Path):
        return str(value)
    return value


def plot_model_comparison(
    test_metrics: Mapping[str, Mapping[str, float]],
    path: Path | str,
) -> Path:
    """Plot common classification metrics and test loss for the three variants."""
    import matplotlib.pyplot as plt

    if set(test_metrics) != set(MODEL_TYPES):
        raise ValueError(f"test_metrics must contain exactly {MODEL_TYPES}")
    plotted_metrics = ("accuracy", "macro_f1", "macro_precision", "macro_recall")
    required_metrics = (*plotted_metrics, "loss")
    for model_name, metrics in test_metrics.items():
        missing = set(required_metrics) - metrics.keys()
        if missing:
            raise ValueError(f"Missing metrics for {model_name}: {sorted(missing)}")

    model_names = list(MODEL_TYPES)
    positions = np.arange(len(model_names))
    width = 0.19
    figure, (score_axis, loss_axis) = plt.subplots(1, 2, figsize=(14, 5))
    for metric_index, metric_name in enumerate(plotted_metrics):
        offsets = positions + (metric_index - (len(plotted_metrics) - 1) / 2) * width
        values = [test_metrics[name][metric_name] for name in model_names]
        bars = score_axis.bar(offsets, values, width=width, label=metric_name)
        score_axis.bar_label(bars, fmt="%.3f", padding=2, fontsize=8)

    score_axis.set_xticks(positions, model_names, rotation=12)
    score_axis.set_ylim(0, 1.08)
    score_axis.set_ylabel("Score")
    score_axis.set_title("Held-out test classification scores")
    score_axis.legend()
    score_axis.grid(axis="y", alpha=0.25)

    losses = [test_metrics[name]["loss"] for name in model_names]
    loss_bars = loss_axis.bar(model_names, losses, color="#8172B2")
    loss_axis.bar_label(loss_bars, fmt="%.3f", padding=2)
    loss_axis.set_ylabel("Cross-entropy loss (lower is better)")
    loss_axis.set_title("Held-out test loss")
    loss_axis.tick_params(axis="x", rotation=12)
    loss_axis.grid(axis="y", alpha=0.25)

    figure.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return path


def save_model_comparison(
    results: Mapping[str, Mapping[str, object]],
    output_dir: Path | str,
) -> dict[str, Path]:
    """Write all three variants' metrics to JSON/CSV and plot their test scores."""
    import csv

    if set(results) != set(MODEL_TYPES):
        raise ValueError(f"results must contain exactly {MODEL_TYPES}")

    metric_names = ("loss", "accuracy", "macro_f1", "macro_precision", "macro_recall")
    rows = []
    for model_name in MODEL_TYPES:
        for split_name in ("validation", "test"):
            metrics = results[model_name].get(split_name)
            if not isinstance(metrics, Mapping):
                raise ValueError(f"Missing {split_name} metrics for {model_name}")
            missing = set(metric_names) - metrics.keys()
            if missing:
                raise ValueError(
                    f"Missing metrics for {model_name}/{split_name}: {sorted(missing)}"
                )
            rows.append(
                {"model": model_name, "split": split_name}
                | {name: float(metrics[name]) for name in metric_names}
            )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "model_comparison.json"
    csv_path = output_dir / "model_comparison.csv"
    plot_path = output_dir / "model_comparison.png"
    json_path.write_text(
        json.dumps(_json_safe(results), indent=2, sort_keys=True), encoding="utf-8"
    )
    with csv_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=("model", "split", *metric_names))
        writer.writeheader()
        writer.writerows(rows)
    plot_model_comparison(
        {name: results[name]["test"] for name in MODEL_TYPES}, plot_path
    )
    return {"json": json_path, "csv": csv_path, "plot": plot_path}


def save_classifier_checkpoint(
    model: nn.Module,
    path: Path | str,
    model_type: str,
    classes: Sequence[str] = LETTERS,
    image_size: int = DEFAULT_IMAGE_SIZE,
    metrics: dict | None = None,
) -> Path:
    """Save one image, landmarks, or fused model with its input metadata."""
    if model_type not in MODEL_TYPES:
        raise ValueError(f"model_type must be one of {MODEL_TYPES}")
    classes = tuple(classes)
    if len(classes) != model.num_classes:
        raise ValueError("class count must match model.num_classes")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
    architectures = {
        "image_only": "efficientnet_b0_image_only",
        "landmarks_only": "landmark_mlp_only",
        "multimodal": "efficientnet_b0_landmark_fusion",
    }
    torch.save(
        {
            "architecture": architectures[model_type],
            "model_type": model_type,
            "state_dict": state,
            "classes": classes,
            "image_size": int(image_size) if model_type != "landmarks_only" else None,
            "landmark_feature_count": (
                FEATURE_COUNT if model_type != "image_only" else None
            ),
            "metrics": _json_safe(metrics),
        },
        path,
    )
    return path


def save_fusion_checkpoint(
    model: FusionClassifier,
    path: Path | str,
    classes: Sequence[str] = LETTERS,
    image_size: int = DEFAULT_IMAGE_SIZE,
    metrics: dict | None = None,
) -> Path:
    """Backward-compatible checkpoint writer for the fused model."""
    return save_classifier_checkpoint(
        model,
        path,
        model_type="multimodal",
        classes=classes,
        image_size=image_size,
        metrics=metrics,
    )
