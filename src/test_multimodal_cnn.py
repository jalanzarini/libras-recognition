import json
import ast
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.multimodal_cnn import (
    FusionClassifier,
    ImageSample,
    ImageOnlyHandDataset,
    ImageOnlyClassifier,
    LandmarkOnlyHandDataset,
    LandmarkOnlyClassifier,
    PairedHandDataset,
    PairedSample,
    build_efficientnet_b0_fusion,
    build_efficientnet_b0_image_classifier,
    discover_image_samples,
    discover_paired_samples,
    evaluate_classifier,
    fit_classifier,
    fit_fusion_model,
    save_classifier_checkpoint,
    save_model_comparison,
    stage_dataset_locally,
    stratified_train_validation_split,
    stratified_split_samples,
)


def landmark_payload():
    return [[index / 100, index / 200, index / 300] for index in range(21)]


def make_sample(root: Path, label: str, name: str = "frame_0000") -> PairedSample:
    class_dir = root / label
    class_dir.mkdir(parents=True, exist_ok=True)
    image_path = class_dir / f"{name}.jpg"
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    image[:, :2] = (255, 0, 0)
    image[:, 2:] = (0, 0, 255)
    Image.fromarray(image).save(image_path, quality=100, subsampling=0)
    landmark_path = image_path.with_suffix(".landmarks.json")
    landmark_path.write_text(json.dumps({"landmarks": landmark_payload()}))
    return PairedSample(image_path, landmark_path, label)


class PairedSampleDiscoveryTests(unittest.TestCase):
    def test_discovers_matching_images_and_landmark_sidecars(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            make_sample(root, "A")
            make_sample(root, "B")

            samples = discover_paired_samples(root, letters=("A", "B"))

        self.assertEqual([sample.label for sample in samples], ["A", "B"])
        self.assertTrue(all(sample.image_path.with_suffix(".landmarks.json") == sample.landmark_path for sample in samples))

    def test_rejects_an_image_without_its_landmark_sidecar(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            class_dir = Path(temp_dir) / "A"
            class_dir.mkdir()
            Image.new("RGB", (4, 4)).save(class_dir / "orphan.jpg")

            with self.assertRaisesRegex(FileNotFoundError, "landmark sidecar"):
                discover_paired_samples(temp_dir, letters=("A",))


class ImageSampleDiscoveryTests(unittest.TestCase):
    def test_discovers_pngs_from_named_split_and_does_not_require_sidecars(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            for label in ("A", "B"):
                class_dir = root / "training" / label
                class_dir.mkdir(parents=True)
                Image.new("RGB", (4, 4)).save(class_dir / f"{label}.png")

            samples = discover_image_samples(root, split="training", letters=("A", "B"))

        self.assertEqual([sample.label for sample in samples], ["A", "B"])
        self.assertTrue(all(sample.image_path.suffix == ".png" for sample in samples))
        self.assertFalse(hasattr(samples[0], "landmark_path"))

    def test_stratified_train_validation_split_is_disjoint_and_balanced(self):
        samples = []
        for label in ("A", "B"):
            class_dir = Path(label)
            samples.extend(
                ImageSample(class_dir / f"{i}.png", label)
                for i in range(10)
            )

        train, validation = stratified_train_validation_split(
            samples, validation_fraction=0.2, random_state=13
        )

        self.assertFalse({sample.image_path for sample in train} & {sample.image_path for sample in validation})
        self.assertEqual(Counter(sample.label for sample in train), {"A": 8, "B": 8})
        self.assertEqual(Counter(sample.label for sample in validation), {"A": 2, "B": 2})


class PairedDatasetTests(unittest.TestCase):
    def test_returns_normalized_image_landmarks_and_folder_label(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            sample = make_sample(Path(temp_dir), "B")
            dataset = PairedHandDataset((sample,), image_size=4)

            image, landmarks, label = dataset[0]

        self.assertEqual(tuple(image.shape), (3, 4, 4))
        self.assertEqual(tuple(landmarks.shape), (63,))
        self.assertEqual(label, 1)
        np.testing.assert_allclose(landmarks[:6].numpy(), [0, 0, 0, 0.01, 0.005, 1 / 300], atol=1e-6)

    def test_horizontal_flip_mirrors_image_and_landmark_x_together(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            sample = make_sample(Path(temp_dir), "A")
            transform = lambda image: torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1)
            original = PairedHandDataset((sample,), image_transform=transform)[0]
            flipped_dataset = PairedHandDataset(
                (sample,), image_transform=transform, augment=True, flip_probability=0.5
            )
            with patch("src.multimodal_cnn.random.random", return_value=0.0):
                flipped = flipped_dataset[0]

        torch.testing.assert_close(flipped[0], original[0].flip(-1))
        self.assertAlmostEqual(flipped[1][3].item(), -original[1][3].item(), places=6)
        self.assertAlmostEqual(flipped[1][4].item(), original[1][4].item(), places=6)


class SplitTests(unittest.TestCase):
    def test_split_is_disjoint_and_stratified(self):
        samples = []
        for label in ("A", "B", "C"):
            samples.extend(
                PairedSample(Path(f"{label}/{index}.jpg"), Path(f"{label}/{index}.json"), label)
                for index in range(4)
            )

        train, validation, test = stratified_split_samples(
            samples, validation_fraction=0.25, test_fraction=0.25, random_state=7
        )

        path_sets = [{sample.image_path for sample in split} for split in (train, validation, test)]
        self.assertFalse(path_sets[0] & path_sets[1])
        self.assertFalse(path_sets[0] & path_sets[2])
        self.assertFalse(path_sets[1] & path_sets[2])
        self.assertEqual(Counter(sample.label for sample in train), {"A": 2, "B": 2, "C": 2})
        self.assertEqual(Counter(sample.label for sample in validation), {"A": 1, "B": 1, "C": 1})
        self.assertEqual(Counter(sample.label for sample in test), {"A": 1, "B": 1, "C": 1})


class DatasetStagingTests(unittest.TestCase):
    def test_copies_drive_data_to_local_storage_and_reuses_completed_copy(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "drive" / "personal"
            (source / "A").mkdir(parents=True)
            (source / "A" / "frame.jpg").write_bytes(b"image")
            destination = root / "content" / "personal"

            staged = stage_dataset_locally(source, destination)
            (source / "A" / "later.jpg").write_bytes(b"not copied after staging")
            reused = stage_dataset_locally(source, destination)

            self.assertEqual(staged, destination)
            self.assertEqual(reused, destination)
            self.assertTrue((destination / "A" / "frame.jpg").is_file())
            self.assertFalse((destination / "A" / "later.jpg").exists())
            self.assertTrue((destination / ".libras_dataset_ready").is_file())

    def test_rejects_missing_source_and_incomplete_destination(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            with self.assertRaisesRegex(FileNotFoundError, "(?i)source dataset"):
                stage_dataset_locally(root / "missing", root / "local")

            incomplete = root / "partial"
            incomplete.mkdir()
            with self.assertRaisesRegex(FileExistsError, "incomplete"):
                stage_dataset_locally(root / "missing", incomplete)


class FusionTrainingTests(unittest.TestCase):
    def test_builds_efficientnet_image_branch_with_landmark_fusion_head(self):
        model = build_efficientnet_b0_fusion(num_classes=21, pretrained=False)

        self.assertEqual(model.image_feature_dim, 1280)
        self.assertEqual(model.num_classes, 21)
        self.assertIsInstance(model.image_backbone.classifier, nn.Identity)

    def test_fusion_model_and_training_helper_accept_both_modalities(self):
        class TinyImageEncoder(nn.Module):
            def forward(self, images):
                return images.mean(dim=(2, 3))

        model = FusionClassifier(TinyImageEncoder(), image_feature_dim=3, num_classes=2)
        images = torch.rand(8, 3, 4, 4)
        landmarks = torch.rand(8, 63)
        labels = torch.tensor([0, 1] * 4)
        train_loader = DataLoader(TensorDataset(images, landmarks, labels), batch_size=4)
        validation_loader = DataLoader(TensorDataset(images, landmarks, labels), batch_size=4)

        history = fit_fusion_model(
            model,
            train_loader,
            validation_loader,
            device=torch.device("cpu"),
            epochs=2,
            patience=2,
            learning_rate=1e-3,
        )

        self.assertGreaterEqual(history["best_epoch"], 1)
        self.assertLessEqual(history["best_epoch"], 2)
        self.assertEqual(len(history["epochs"]), 2)
        self.assertIn("validation_macro_f1", history["epochs"][0])


class SingleModalityModelTests(unittest.TestCase):
    def test_colab_notebook_trains_and_keeps_all_three_variants(self):
        notebook_path = Path(__file__).resolve().parents[1] / "notebooks" / "03_cnn_efficientnet.ipynb"
        notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
        source = "\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"]
            if cell.get("cell_type") == "code"
        )

        for model_type in ("image_only", "landmarks_only", "multimodal"):
            with self.subTest(model_type=model_type):
                self.assertIn(model_type, source)
        self.assertIn("efficientnet_b0_image_only.pt", source)
        self.assertIn("landmark_mlp_only.pt", source)
        self.assertIn("multimodal_cnn.pt", source)
        self.assertIn("save_model_comparison(comparison_results, models_dir)", source)
        self.assertIn("stage_dataset_locally", source)
        self.assertIn("LOCAL_DATA_DIR = Path(\"/content/libras-personal\")", source)
        self.assertIn("progress_callback=report_epoch_and_checkpoint", source)
        self.assertIn("if progress['is_best']:", source)

    def test_cnn_libras_notebook_downloads_from_kaggle_in_colab(self):
        notebook_path = Path(__file__).resolve().parents[1] / "notebooks" / "04_cnn_libras_colab.ipynb"
        notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
        source = "\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"]
            if cell.get("cell_type") == "code"
        )
        markdown = "\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"]
            if cell.get("cell_type") == "markdown"
        )
        for cell in notebook["cells"]:
            if cell.get("cell_type") == "code":
                ast.parse("".join(cell.get("source", [])))

        self.assertFalse((notebook_path.parent / "04_cnn_local_hardware.ipynb").exists())
        self.assertEqual(notebook["metadata"].get("accelerator"), "GPU")
        self.assertIn("Google Colab", markdown)
        self.assertIn("Colab’s **Secrets**", markdown)
        self.assertIn("You do not need to upload the dataset", markdown)
        self.assertIn('"cnn-libras"', source)
        self.assertIn('split="training"', source)
        self.assertIn('split="test"', source)
        self.assertIn("discover_image_samples", source)
        self.assertIn("from google.colab import drive, userdata", source)
        self.assertIn("drive.mount", source)
        self.assertIn('userdata.get("KAGGLE_API_TOKEN")', source)
        self.assertIn('DATA_DIR = Path("/content/cnn-libras")', source)
        self.assertIn('"williansoliveira/cnn-libras"', source)
        self.assertIn('"--unzip"', source)
        self.assertIn("subprocess.run(", source)
        self.assertIn("capture_output=True", source)
        self.assertIn("download_result.stderr", source)
        self.assertIn("Kaggle dataset download failed", source)
        self.assertNotIn("stage_dataset_locally", source)
        self.assertNotIn("DRIVE_DATA_DIR", source)
        self.assertIn("torch.cuda.is_available()", source)
        self.assertIn('"T4"', source)
        self.assertIn("efficientnet_b0_cnn_libras.pt", source)
        self.assertIn("progress_callback=report_epoch", source)
        self.assertIn('metrics={"status": "in_progress"', source)
        self.assertIn("official test split", markdown)
        self.assertNotIn('torch.device("cpu")', source)

    def test_image_only_dataset_does_not_read_landmark_sidecar(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            sample = make_sample(Path(temp_dir), "A")
            sample.landmark_path.unlink()
            dataset = ImageOnlyHandDataset((sample,), image_size=4)

            image, label = dataset[0]

        self.assertEqual(tuple(image.shape), (3, 4, 4))
        self.assertEqual(label, 0)

    def test_landmark_only_dataset_does_not_read_image(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            sample = make_sample(Path(temp_dir), "B")
            sample.image_path.unlink()
            dataset = LandmarkOnlyHandDataset((sample,), augment=False)

            landmarks, label = dataset[0]

        self.assertEqual(tuple(landmarks.shape), (63,))
        self.assertEqual(label, 1)

    def test_builds_efficientnet_image_only_classifier(self):
        model = build_efficientnet_b0_image_classifier(num_classes=21, pretrained=False)

        self.assertEqual(model.image_feature_dim, 1280)
        self.assertEqual(model.num_classes, 21)
        self.assertIsInstance(model.image_backbone.classifier, nn.Identity)
        self.assertEqual(model.classifier[-1].out_features, 21)

    def test_landmark_only_classifier_returns_class_logits(self):
        model = LandmarkOnlyClassifier(num_classes=3)

        logits = model(torch.rand(5, 63))

        self.assertEqual(tuple(logits.shape), (5, 3))

    def test_shared_training_and_evaluation_support_all_three_input_modes(self):
        class TinyImageEncoder(nn.Module):
            def forward(self, images):
                return images.mean(dim=(2, 3))

        images = torch.rand(8, 3, 4, 4)
        landmarks = torch.rand(8, 63)
        labels = torch.tensor([0, 1] * 4)
        image_loader = DataLoader(TensorDataset(images, labels), batch_size=4)
        landmark_loader = DataLoader(TensorDataset(landmarks, labels), batch_size=4)
        multimodal_loader = DataLoader(
            TensorDataset(images, landmarks, labels), batch_size=4
        )
        model_modes = (
            (ImageOnlyClassifier(TinyImageEncoder(), 3, num_classes=2), "image", image_loader),
            (LandmarkOnlyClassifier(num_classes=2), "landmarks", landmark_loader),
            (
                FusionClassifier(TinyImageEncoder(), 3, num_classes=2),
                "multimodal",
                multimodal_loader,
            ),
        )

        for model, input_mode, loader in model_modes:
            with self.subTest(input_mode=input_mode):
                history = fit_classifier(
                    model,
                    loader,
                    loader,
                    device=torch.device("cpu"),
                    input_mode=input_mode,
                    epochs=2,
                    patience=2,
                    learning_rate=1e-3,
                )
                metrics = evaluate_classifier(
                    model, loader, device="cpu", input_mode=input_mode
                )

                self.assertGreaterEqual(history["best_epoch"], 1)
                self.assertIn("macro_f1", metrics)
                self.assertIn("macro_precision", metrics)
                self.assertIn("macro_recall", metrics)

    def test_training_reports_each_completed_epoch_through_callback(self):
        model = LandmarkOnlyClassifier(num_classes=2)
        features = torch.rand(8, 63)
        labels = torch.tensor([0, 1] * 4)
        loader = DataLoader(TensorDataset(features, labels), batch_size=4)
        progress = []

        fit_classifier(
            model,
            loader,
            loader,
            device="cpu",
            input_mode="landmarks",
            epochs=2,
            patience=2,
            learning_rate=1e-3,
            progress_callback=progress.append,
        )

        self.assertEqual([event["epoch"] for event in progress], [1, 2])
        self.assertTrue(all("validation_macro_f1" in event for event in progress))
        self.assertTrue(all("is_best" in event for event in progress))

    def test_saves_all_variant_metrics_and_comparison_plot(self):
        def metrics(accuracy, macro_f1, loss):
            return {
                "accuracy": accuracy,
                "macro_f1": macro_f1,
                "macro_precision": macro_f1,
                "macro_recall": macro_f1,
                "loss": loss,
            }

        results = {
            "image_only": {"validation": metrics(0.7, 0.68, 0.8), "test": metrics(0.6, 0.58, 0.9)},
            "landmarks_only": {"validation": metrics(0.8, 0.78, 0.6), "test": metrics(0.75, 0.72, 0.7)},
            "multimodal": {"validation": metrics(0.9, 0.88, 0.4), "test": metrics(0.85, 0.83, 0.5)},
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            paths = save_model_comparison(results, temp_dir)

            self.assertTrue(paths["plot"].is_file())
            self.assertGreater(paths["plot"].stat().st_size, 0)
            self.assertTrue(paths["json"].is_file())
            self.assertTrue(paths["csv"].is_file())
            saved_results = json.loads(paths["json"].read_text())

        self.assertEqual(set(saved_results), {"image_only", "landmarks_only", "multimodal"})

    def test_saves_each_variant_with_a_distinct_checkpoint_type(self):
        class TinyImageEncoder(nn.Module):
            def forward(self, images):
                return images.mean(dim=(2, 3))

        models = {
            "image_only": ImageOnlyClassifier(TinyImageEncoder(), 3, num_classes=2),
            "landmarks_only": LandmarkOnlyClassifier(num_classes=2),
            "multimodal": FusionClassifier(TinyImageEncoder(), 3, num_classes=2),
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_types = {}
            for model_type, model in models.items():
                path = Path(temp_dir) / f"{model_type}.pt"
                save_classifier_checkpoint(
                    model,
                    path,
                    model_type=model_type,
                    classes=("A", "B"),
                )
                checkpoint = torch.load(path, map_location="cpu", weights_only=True)
                checkpoint_types[model_type] = checkpoint["model_type"]

        self.assertEqual(checkpoint_types, {name: name for name in models})


if __name__ == "__main__":
    unittest.main()
