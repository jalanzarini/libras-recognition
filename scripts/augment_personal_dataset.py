"""Create leakage-safe, conservative image augmentations for paired personal data."""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.multimodal_cnn import discover_paired_samples, stratified_split_samples


def augment_image(image: Image.Image, variant: int, rng: random.Random) -> Image.Image:
    """Apply mild photometric changes only; preserve hand geometry and labels."""
    image = image.convert("RGB")
    profile = variant % 3

    if profile == 0:
        image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.92, 1.08))
        image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.92, 1.08))
        image = ImageEnhance.Color(image).enhance(rng.uniform(0.96, 1.04))
    elif profile == 1:
        gamma = rng.uniform(0.95, 1.05)
        pixels = np.asarray(image, dtype=np.float32) / 255.0
        image = Image.fromarray(
            np.uint8(np.clip(np.power(pixels, gamma) * 255.0, 0, 255)), "RGB"
        )
        image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.95, 1.05))
        pixels = np.asarray(image, dtype=np.float32)
        noise = np.random.default_rng(rng.randrange(2**32)).normal(
            0.0, 1.5, size=pixels.shape
        )
        image = Image.fromarray(np.uint8(np.clip(pixels + noise, 0, 255)), "RGB")
    else:
        image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.95, 1.05))
        image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.95, 1.05))
        image = image.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.0, 0.25)))

    return image


def copy_sample(sample, split_dir: Path, source_root: Path, manifest_rows: list[dict]) -> None:
    destination_dir = split_dir / sample.label
    destination_dir.mkdir(parents=True, exist_ok=True)
    image_destination = destination_dir / sample.image_path.name
    landmark_destination = image_destination.with_suffix(".landmarks.json")
    shutil.copy2(sample.image_path, image_destination)
    shutil.copy2(sample.landmark_path, landmark_destination)
    manifest_rows.append(
        {
            "split": split_dir.name,
            "label": sample.label,
            "source_id": sample.image_path.relative_to(source_root).as_posix(),
            "variant": "original",
            "image": image_destination.relative_to(split_dir.parent).as_posix(),
            "landmarks": landmark_destination.relative_to(split_dir.parent).as_posix(),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "data" / "personal",
        help="paired source dataset; expected LETTER/*.jpg and .landmarks.json files",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data" / "personal-augmented",
        help="new split dataset directory; existing output is never overwritten",
    )
    parser.add_argument(
        "--copies-per-image",
        type=int,
        default=3,
        help="photometric training variants generated per original training image",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    source_root = args.input.resolve()
    output_root = args.output.resolve()
    if source_root == output_root or source_root in output_root.parents:
        raise ValueError("Output must be separate from the source dataset")
    if args.copies_per_image < 1:
        raise ValueError("--copies-per-image must be at least 1")
    if output_root.exists():
        raise FileExistsError(
            f"Output already exists; choose a new path to avoid replacing it: {output_root}"
        )

    staging_root = output_root.with_name(f"{output_root.name}.staging")
    if staging_root.exists():
        raise FileExistsError(f"Staging path already exists: {staging_root}")

    samples = discover_paired_samples(source_root)
    train_samples, validation_samples, test_samples = stratified_split_samples(
        samples,
        validation_fraction=0.15,
        test_fraction=0.15,
        random_state=args.seed,
    )
    manifest_rows: list[dict] = []
    staging_root.mkdir(parents=True)
    try:
        for split_name, split_samples in (
            ("train", train_samples),
            ("validation", validation_samples),
            ("test", test_samples),
        ):
            split_dir = staging_root / split_name
            for sample_index, sample in enumerate(split_samples):
                copy_sample(sample, split_dir, source_root, manifest_rows)
                if split_name != "train":
                    continue

                for variant in range(args.copies_per_image):
                    rng = random.Random(
                        args.seed + sample_index * 1009 + variant * 9176
                    )
                    with Image.open(sample.image_path) as source_image:
                        augmented = augment_image(source_image, variant, rng)

                    destination_dir = split_dir / sample.label
                    image_name = f"{sample.image_path.stem}__aug_{variant:02d}.jpg"
                    image_destination = destination_dir / image_name
                    landmark_destination = image_destination.with_suffix(
                        ".landmarks.json"
                    )
                    augmented.save(
                        image_destination,
                        format="JPEG",
                        quality=95,
                        optimize=True,
                    )
                    shutil.copy2(sample.landmark_path, landmark_destination)
                    manifest_rows.append(
                        {
                            "split": "train",
                            "label": sample.label,
                            "source_id": sample.image_path.relative_to(
                                source_root
                            ).as_posix(),
                            "variant": ("color_jitter", "gamma_noise", "mild_blur")[
                                variant % 3
                            ],
                            "image": image_destination.relative_to(
                                staging_root
                            ).as_posix(),
                            "landmarks": landmark_destination.relative_to(
                                staging_root
                            ).as_posix(),
                        }
                    )

        manifest_path = staging_root / "augmentation_manifest.csv"
        with manifest_path.open("w", newline="", encoding="utf-8") as manifest_file:
            writer = csv.DictWriter(
                manifest_file,
                fieldnames=("split", "label", "source_id", "variant", "image", "landmarks"),
            )
            writer.writeheader()
            writer.writerows(manifest_rows)

        summary = {
            "source": str(source_root),
            "seed": args.seed,
            "split": {"train_originals": len(train_samples), "validation": len(validation_samples), "test": len(test_samples)},
            "augmentation": {
                "copies_per_training_image": args.copies_per_image,
                "training_variants": ["mild brightness/contrast/color jitter", "mild gamma and sensor noise", "very slight blur"],
                "geometric_transforms": [],
                "validation_and_test_augmented": False,
                "landmark_sidecars_changed": False,
                "horizontal_flip": "applied online by the training notebook with matching landmark x reflection",
            },
            "training_images_after_augmentation": len(train_samples)
            * (1 + args.copies_per_image),
        }
        (staging_root / "augmentation_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        staging_root.replace(output_root)
    except BaseException:
        shutil.rmtree(staging_root, ignore_errors=True)
        raise

    print(f"Source paired samples: {len(samples)}")
    print(
        "Original-level splits: "
        f"train={len(train_samples)}, validation={len(validation_samples)}, "
        f"test={len(test_samples)}"
    )
    print(
        f"Training variants: {len(train_samples) * args.copies_per_image}; "
        f"train total={len(train_samples) * (1 + args.copies_per_image)}"
    )
    print(f"Augmented dataset: {output_root}")
    print(f"Manifest: {output_root / 'augmentation_manifest.csv'}")


if __name__ == "__main__":
    main()
