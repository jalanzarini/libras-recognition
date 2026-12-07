"""Create the local-GPU paired-data notebook for the augmented personal split."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "notebooks/03_cnn_efficientnet_local_gpu.ipynb"
DESTINATION = ROOT / "notebooks/03_cnn_efficientnet_augmented_local_gpu.ipynb"


def source_lines(value: str) -> list[str]:
    return value.splitlines(keepends=True)


def main() -> None:
    notebook = json.loads(SOURCE.read_text(encoding="utf-8"))
    cells = notebook["cells"]

    cells[0]["source"] = source_lines(
        """# Phase C: Compare Augmented Personal-Data Models (Local GPU)

This notebook trains image-only EfficientNet-B0, a landmark-only MLP, and a fused model on the augmented personal dataset. The augmentation script splits original captures first, augments training images only, and leaves validation/test images untouched.

Image-only and fused models train on the original plus photometric training variants. The landmark-only MLP uses original training landmarks; the dataset class applies horizontal reflection during training. All three use the same original-level validation and test split.

Select the same local Python interpreter as your fish ROCm/CUDA environment. The notebook reads `data/personal-augmented/{train,validation,test}/<LETTER>/` and writes separate checkpoints, reports, and curves under `models/local_gpu/personal-augmented/`.
"""
    )
    cells[1]["source"] = source_lines(
        '''from pathlib import Path
import sys


def find_project_root(start=Path.cwd()):
    for candidate in (start, *start.parents):
        if (candidate / "src" / "multimodal_cnn.py").is_file():
            return candidate
    raise FileNotFoundError("Open this notebook from the libras-recognition repository.")


PROJECT_ROOT = find_project_root()
DATA_DIR = PROJECT_ROOT / "data" / "personal-augmented"
MODELS_DIR = PROJECT_ROOT / "models"
assert all((DATA_DIR / split).is_dir() for split in ("train", "validation", "test")), (
    f"Expected train/, validation/, and test/ splits at {DATA_DIR}. "
    "Run scripts/augment_personal_dataset.py first."
)
sys.path.insert(0, str(PROJECT_ROOT))
print("Project:", PROJECT_ROOT)
print("Augmented data:", DATA_DIR)
print("Model outputs:", MODELS_DIR)
'''
    )
    cells[2]["source"] = source_lines(
        "".join(cells[2]["source"]).replace("    stratified_split_samples,\n", "")
    )
    cells[3]["source"] = source_lines(
        """## Load the original-level splits

The augmentation script split the 1,050 original pairs before writing variants. The training folder contains originals plus photometric copies; validation and test contain only untouched originals. This prevents variants of one source capture from crossing splits.
"""
    )
    cells[4]["source"] = source_lines(
        '''from collections import Counter

all_train_samples = discover_paired_samples(DATA_DIR / "train")
train_samples = tuple(
    sample for sample in all_train_samples if "__aug_" not in sample.image_path.stem
)
train_image_samples = all_train_samples
validation_samples = discover_paired_samples(DATA_DIR / "validation")
test_samples = discover_paired_samples(DATA_DIR / "test")

assert train_samples, "No original training pairs found"
assert len(train_image_samples) >= len(train_samples)
assert not any("__aug_" in sample.image_path.stem for sample in validation_samples)
assert not any("__aug_" in sample.image_path.stem for sample in test_samples)
print(f"Original training pairs: {len(train_samples)}")
print(f"Image/multimodal training pairs: {len(train_image_samples)}")
print(f"Validation originals: {len(validation_samples)}")
print(f"Test originals: {len(test_samples)}")
print("Original training samples per class:", dict(sorted(Counter(s.label for s in train_samples).items())))
'''
    )
    cells[5]["source"] = source_lines(
        '''image_transform = efficientnet_b0_image_transform(pretrained=True)
dataset_types = {
    "image_only": ImageOnlyHandDataset,
    "landmarks_only": LandmarkOnlyHandDataset,
    "multimodal": PairedHandDataset,
}
train_datasets, validation_datasets, test_datasets = {}, {}, {}
for model_type, dataset_type in dataset_types.items():
    model_train_samples = (
        train_samples if model_type == "landmarks_only" else train_image_samples
    )
    image_options = {"image_transform": image_transform} if model_type != "landmarks_only" else {}
    train_datasets[model_type] = dataset_type(
        model_train_samples, augment=True, flip_probability=0.5, **image_options
    )
    validation_datasets[model_type] = dataset_type(
        validation_samples, **image_options
    )
    test_datasets[model_type] = dataset_type(test_samples, **image_options)

train_loaders, validation_loaders, test_loaders = {}, {}, {}
for model_type in dataset_types:
    train_loaders[model_type] = torch.utils.data.DataLoader(
        train_datasets[model_type], batch_size=32, shuffle=True, num_workers=0, pin_memory=False
    )
    validation_loaders[model_type] = torch.utils.data.DataLoader(
        validation_datasets[model_type], batch_size=32, shuffle=False, num_workers=0, pin_memory=False
    )
    test_loaders[model_type] = torch.utils.data.DataLoader(
        test_datasets[model_type], batch_size=32, shuffle=False, num_workers=0, pin_memory=False
    )
'''
    )
    cells[6]["source"] = source_lines(
        """## Train all three variants and select with validation data

The image models use generated photometric variants, plus the existing random horizontal reflection. Landmarks-only sees each original training landmark sample once and uses random horizontal reflection. Checkpoints are selected on original, unaugmented validation samples.
"""
    )
    training_source = "".join(cells[7]["source"])
    training_source = training_source.replace(
        "efficientnet_b0_image_only_local_gpu.pt",
        "efficientnet_b0_image_only_augmented_local_gpu.pt",
    )
    training_source = training_source.replace(
        "landmark_mlp_only_local_gpu.pt",
        "landmark_mlp_only_augmented_local_gpu.pt",
    )
    training_source = training_source.replace(
        "multimodal_cnn_local_gpu.pt",
        "multimodal_cnn_augmented_local_gpu.pt",
    )
    training_source = training_source.replace(
        "MODELS_DIR / 'local_gpu' / 'personal'",
        "MODELS_DIR / 'local_gpu' / 'personal-augmented'",
    )
    training_source = training_source.replace(
        "'status': 'in_progress', 'device': device_name",
        "'status': 'in_progress', 'dataset': 'personal-augmented', 'device': device_name",
    )
    training_source = training_source.replace(
        "'status': 'validation_complete',\n            'device': device_name,",
        "'status': 'validation_complete',\n            'dataset': 'personal-augmented',\n            'device': device_name,",
    )
    cells[7]["source"] = source_lines(training_source)
    cells[8]["source"] = source_lines(
        """## Compare on the untouched test split

Each variant is evaluated once on the same original-only test images and landmarks. The test split was created before augmentation and was not used for checkpoint selection.
"""
    )
    cells[9]["source"] = source_lines(
        "".join(cells[9]["source"]).replace(
            "'backend': backend_name,\n    }",
            "'backend': backend_name,\n        'dataset': 'personal-augmented',\n    }",
        )
    )
    cells[10]["source"] = source_lines(
        "# Local GPU checkpoints are in models/; comparison reports and training curves are in models/local_gpu/personal-augmented/.\n"
    )

    for cell in cells:
        if cell.get("cell_type") == "code":
            cell["execution_count"] = None
            cell["outputs"] = []

    DESTINATION.write_text(
        json.dumps(notebook, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )
    print(f"Created {DESTINATION.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
