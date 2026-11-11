import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

# Initialize MediaPipe before importing NumPy/PyTorch to avoid a native import hang.
from demo import (
    CNNLiveModel,
    available_model_names,
    load_named_model,
    load_cnn_model,
    predict_cnn_sign,
    predict_sign,
    resolve_model_name,
    run_demo,
)
import numpy as np
import torch
from torch import nn
from src.landmark_svm import LETTERS
from src.multimodal_cnn import LandmarkOnlyClassifier, save_classifier_checkpoint


def make_landmarks():
    return [
        SimpleNamespace(x=index / 100, y=index / 200, z=index / 300)
        for index in range(21)
    ]


class PredictionTests(unittest.TestCase):
    def test_predict_sign_uses_wrist_relative_features(self):
        model = Mock()
        model.predict.return_value = np.asarray(["A"])

        prediction = predict_sign(model, make_landmarks())

        self.assertEqual(prediction, "A")
        features = model.predict.call_args.args[0]
        self.assertEqual(features.shape, (1, 63))
        np.testing.assert_allclose(features[0, :6], [0, 0, 0, 0.01, 0.005, 1 / 300])


class CNNCheckpointTests(unittest.TestCase):
    def test_loads_landmark_checkpoint_and_rejects_variant_mismatch(self):
        model = LandmarkOnlyClassifier(num_classes=len(LETTERS))
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "landmark_mlp_only.pt"
            save_classifier_checkpoint(
                model,
                checkpoint_path,
                model_type="landmarks_only",
                classes=LETTERS,
            )

            loaded = load_cnn_model(checkpoint_path, "landmarks_only")
            with self.assertRaisesRegex(ValueError, "does not match"):
                load_cnn_model(checkpoint_path, "image_only")

        self.assertEqual(loaded.model_type, "landmarks_only")
        self.assertEqual(loaded.classes, LETTERS)
        self.assertEqual(str(next(loaded.model.parameters()).device), "cpu")

    def test_loads_checkpoint_type_from_metadata_when_selected_by_name(self):
        model = LandmarkOnlyClassifier(num_classes=len(LETTERS))
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "my_landmark_model.pt"
            save_classifier_checkpoint(
                model,
                checkpoint_path,
                model_type="landmarks_only",
                classes=LETTERS,
            )

            model_type, loaded = load_named_model(checkpoint_path)

        self.assertEqual(model_type, "landmarks_only")
        self.assertEqual(loaded.model_type, "landmarks_only")

    def test_lists_and_resolves_model_filenames_without_accepting_paths(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            models_dir = Path(temp_dir)
            (models_dir / "z_model.pt").touch()
            (models_dir / "svm_model.pkl").touch()
            (models_dir / "model_comparison.json").touch()

            names = available_model_names(models_dir)
            resolved = resolve_model_name("z_model.pt", models_dir)

            with self.assertRaisesRegex(ValueError, "filename"):
                resolve_model_name("../z_model.pt", models_dir)
            with self.assertRaisesRegex(FileNotFoundError, "not found"):
                resolve_model_name("missing.pt", models_dir)

        self.assertEqual(names, ("svm_model.pkl", "z_model.pt"))
        self.assertEqual(resolved, models_dir / "z_model.pt")

    def test_predicts_with_each_cnn_input_mode(self):
        class ConstantLogitModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = nn.Parameter(torch.zeros(()))
                self.received = None

            def forward(self, *inputs):
                self.received = inputs
                logits = torch.zeros((inputs[0].shape[0], len(LETTERS)))
                logits[:, 1] = 5.0
                return logits

        frame = np.zeros((80, 100, 3), dtype=np.uint8)
        landmarks = [
            SimpleNamespace(x=0.3 + (index % 5) * 0.01, y=0.2 + (index // 5) * 0.02, z=0.0)
            for index in range(21)
        ]
        transform_calls = []

        def transform(image):
            transform_calls.append(image.size)
            return torch.zeros((3, 8, 8))

        for model_type in ("image_only", "landmarks_only", "multimodal"):
            with self.subTest(model_type=model_type):
                model = ConstantLogitModel()
                live_model = CNNLiveModel(
                    model=model,
                    model_type=model_type,
                    classes=LETTERS,
                    image_transform=transform,
                )

                prediction = predict_cnn_sign(live_model, landmarks, frame)

                self.assertEqual(prediction[0], "B")
                self.assertGreater(prediction[1], 0.5)
                expected_inputs = 2 if model_type == "multimodal" else 1
                self.assertEqual(len(model.received), expected_inputs)
                if model_type == "landmarks_only":
                    self.assertEqual(tuple(model.received[0].shape), (1, 63))
                else:
                    self.assertEqual(tuple(model.received[0].shape), (1, 3, 8, 8))
                if model_type == "multimodal":
                    self.assertEqual(tuple(model.received[1].shape), (1, 63))

        self.assertEqual(transform_calls, [(64, 52), (64, 52)])


class DemoLoopTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((32, 32, 3), dtype=np.uint8)
        self.capture = Mock()
        self.capture.isOpened.return_value = True
        self.capture.read.return_value = (True, self.frame)
        self.model = Mock()
        self.model.predict.return_value = np.asarray(["B"])
        self.landmarker = Mock()
        self.image = object()

    @patch("demo.cv2.putText")
    @patch("demo.cv2.destroyAllWindows")
    @patch("demo.cv2.waitKey", return_value=ord("q"))
    @patch("demo.cv2.imshow")
    @patch("demo.to_mp_image")
    @patch("demo.create_video_landmarker")
    @patch("demo.load_model")
    @patch("demo.cv2.VideoCapture")
    def test_displays_prediction_and_releases_resources_on_quit(
        self,
        video_capture,
        load_model,
        create_landmarker,
        to_mp_image,
        imshow,
        wait_key,
        destroy_windows,
        put_text,
    ):
        video_capture.return_value = self.capture
        load_model.return_value = self.model
        create_landmarker.return_value = self.landmarker
        to_mp_image.return_value = self.image
        self.landmarker.detect_for_video.return_value = SimpleNamespace(
            hand_landmarks=[make_landmarks()]
        )

        run_demo()

        self.model.predict.assert_called_once()
        self.landmarker.detect_for_video.assert_called_once()
        self.assertTrue(any("B" in args[1] for args, _ in put_text.call_args_list))
        self.capture.release.assert_called_once()
        self.landmarker.close.assert_called_once()
        destroy_windows.assert_called_once()

    @patch("demo.cv2.putText")
    @patch("demo.cv2.destroyAllWindows")
    @patch("demo.cv2.waitKey", return_value=ord("q"))
    @patch("demo.cv2.imshow")
    @patch("demo.to_mp_image")
    @patch("demo.create_video_landmarker")
    @patch("demo.load_model")
    @patch("demo.cv2.VideoCapture")
    def test_no_hand_displays_prompt_without_predicting(
        self,
        video_capture,
        load_model,
        create_landmarker,
        to_mp_image,
        imshow,
        wait_key,
        destroy_windows,
        put_text,
    ):
        video_capture.return_value = self.capture
        load_model.return_value = self.model
        create_landmarker.return_value = self.landmarker
        to_mp_image.return_value = self.image
        self.landmarker.detect_for_video.return_value = SimpleNamespace(hand_landmarks=[])

        run_demo()

        self.model.predict.assert_not_called()
        self.assertTrue(any("No hand" in args[1] for args, _ in put_text.call_args_list))
        self.capture.release.assert_called_once()
        self.landmarker.close.assert_called_once()

    @patch("demo.load_model")
    @patch("demo.cv2.VideoCapture")
    def test_closed_camera_raises_and_releases_capture(self, video_capture, load_model):
        capture = Mock()
        capture.isOpened.return_value = False
        video_capture.return_value = capture
        load_model.return_value = self.model

        with self.assertRaisesRegex(RuntimeError, "camera"):
            run_demo()

        capture.release.assert_called_once()

    @patch("demo.cv2.putText")
    @patch("demo.cv2.destroyAllWindows")
    @patch("demo.cv2.waitKey", return_value=ord("q"))
    @patch("demo.cv2.imshow")
    @patch("demo.to_mp_image")
    @patch("demo.create_video_landmarker")
    @patch("demo.predict_cnn_sign", return_value=("B", 0.92))
    @patch("demo.load_cnn_model")
    @patch("demo.cv2.VideoCapture")
    def test_cnn_live_loop_displays_model_prediction_and_cleans_up(
        self,
        video_capture,
        load_cnn_model,
        predict_cnn,
        create_landmarker,
        to_mp_image,
        imshow,
        wait_key,
        destroy_windows,
        put_text,
    ):
        video_capture.return_value = self.capture
        load_cnn_model.return_value = object()
        create_landmarker.return_value = self.landmarker
        to_mp_image.return_value = self.image
        self.landmarker.detect_for_video.return_value = SimpleNamespace(
            hand_landmarks=[make_landmarks()]
        )

        run_demo(model_type="multimodal")

        load_cnn_model.assert_called_once()
        predict_cnn.assert_called_once()
        self.assertEqual(predict_cnn.call_args.args[1], make_landmarks())
        self.assertEqual(predict_cnn.call_args.args[2].shape, self.frame.shape)
        self.assertTrue(any("B" in args[1] and "92%" in args[1] for args, _ in put_text.call_args_list))
        self.capture.release.assert_called_once()
        self.landmarker.close.assert_called_once()
        destroy_windows.assert_called_once()

    @patch("demo.cv2.putText")
    @patch("demo.cv2.destroyAllWindows")
    @patch("demo.cv2.waitKey", return_value=ord("q"))
    @patch("demo.cv2.imshow")
    @patch("demo.to_mp_image")
    @patch("demo.create_video_landmarker")
    @patch("demo.predict_cnn_sign", return_value=("C", 0.88))
    @patch("demo.load_named_model")
    @patch("demo.resolve_model_name")
    @patch("demo.cv2.VideoCapture")
    def test_live_demo_selects_cnn_checkpoint_by_saved_filename(
        self,
        video_capture,
        resolve_name,
        load_named,
        predict_cnn,
        create_landmarker,
        to_mp_image,
        imshow,
        wait_key,
        destroy_windows,
        put_text,
    ):
        video_capture.return_value = self.capture
        resolve_name.return_value = Path("models/custom_image_model.pt")
        load_named.return_value = (
            "image_only",
            CNNLiveModel(Mock(), "image_only", LETTERS),
        )
        create_landmarker.return_value = self.landmarker
        to_mp_image.return_value = self.image
        self.landmarker.detect_for_video.return_value = SimpleNamespace(
            hand_landmarks=[make_landmarks()]
        )

        run_demo(model_name="custom_image_model.pt")

        resolve_name.assert_called_once_with("custom_image_model.pt", Path("models"))
        load_named.assert_called_once_with(Path("models/custom_image_model.pt"))
        self.assertTrue(any("image_only: C" in args[1] for args, _ in put_text.call_args_list))


if __name__ == "__main__":
    unittest.main()
