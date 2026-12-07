"""Run live static-sign prediction from a webcam."""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import mediapipe as mp
import cv2
import joblib
from PIL import Image

from src.landmark_svm import (
    DEFAULT_HAND_LANDMARKER_MODEL,
    DEFAULT_MODEL_PATH,
    LETTERS,
    normalize_landmarks,
)
from src.hand_crop import get_hand_crop, get_square_hand_crop


CAMERA_INDEX = 0
WINDOW_NAME = "LIBRAS Static Sign Recognition"
MODELS_DIR = Path("models")
CNN_MODEL_PATHS = {
    "image_only": MODELS_DIR / "efficientnet_b0_image_only.pt",
    "landmarks_only": MODELS_DIR / "landmark_mlp_only.pt",
    "multimodal": MODELS_DIR / "multimodal_cnn.pt",
}
MODEL_TYPES = ("svm", *CNN_MODEL_PATHS)
HAND_LANDMARK_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


@dataclass(frozen=True)
class CNNLiveModel:
    """Loaded Phase C checkpoint and the metadata needed for live inference."""

    model: object
    model_type: str
    classes: tuple[str, ...]
    device: str = "cpu"
    image_transform: Callable | None = None
    dataset_name: str | None = None


def load_model(model_path: Path | str = DEFAULT_MODEL_PATH):
    """Load and validate the saved Phase A model artifact."""
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(
            f"SVM model not found at {model_path}; train Phase A first."
        )

    artifact = joblib.load(model_path)
    if not isinstance(artifact, dict) or "model" not in artifact or "classes" not in artifact:
        raise ValueError(f"Invalid SVM model artifact at {model_path}")

    model = artifact["model"]
    saved_classes = tuple(str(label) for label in artifact["classes"])
    model_classes = tuple(str(label) for label in getattr(model, "classes_", ()))
    if not saved_classes or saved_classes != model_classes:
        raise ValueError(f"SVM model classes do not match the artifact at {model_path}")
    return model


def available_model_names(models_dir: Path | str = MODELS_DIR) -> tuple[str, ...]:
    """List saved PyTorch and SVM model filenames in the model directory."""
    models_dir = Path(models_dir)
    if not models_dir.is_dir():
        return ()
    return tuple(
        sorted(
            path.name
            for path in models_dir.iterdir()
            if path.is_file() and path.suffix.lower() in {".pt", ".pkl"}
        )
    )


def resolve_model_name(
    model_name: str,
    models_dir: Path | str = MODELS_DIR,
) -> Path:
    """Resolve a saved model by filename while keeping it inside models/."""
    if not model_name or Path(model_name).name != model_name:
        raise ValueError("Model selection must be a filename, not a path")
    if Path(model_name).suffix.lower() not in {".pt", ".pkl"}:
        raise ValueError("Model filename must end in .pt or .pkl")

    path = Path(models_dir) / model_name
    if not path.is_file():
        available = ", ".join(available_model_names(models_dir)) or "none"
        raise FileNotFoundError(
            f"Model {model_name!r} not found in {models_dir}; available models: {available}"
        )
    return path


def load_cnn_model(
    model_path: Path | str,
    model_type: str | None = None,
) -> CNNLiveModel:
    """Load one Phase C checkpoint for CPU webcam inference."""
    if model_type is not None and model_type not in CNN_MODEL_PATHS:
        raise ValueError(f"Unsupported CNN model type: {model_type}")

    model_path = Path(model_path)
    if not model_path.is_file():
        model_label = model_type or "CNN"
        raise FileNotFoundError(f"{model_label} checkpoint not found at {model_path}")

    import torch

    from src.multimodal_cnn import (
        LandmarkOnlyClassifier,
        build_efficientnet_b0_fusion,
        build_efficientnet_b0_image_classifier,
        efficientnet_b0_image_transform,
    )

    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Invalid CNN checkpoint at {model_path}")
    checkpoint_model_type = checkpoint.get("model_type")
    if model_type is not None and checkpoint_model_type != model_type:
        raise ValueError(
            f"Checkpoint model type {checkpoint_model_type!r} does not match "
            f"requested type {model_type!r}"
        )
    model_type = checkpoint_model_type
    if model_type not in CNN_MODEL_PATHS:
        raise ValueError(f"Unsupported CNN model type in checkpoint: {model_type!r}")

    classes = tuple(str(label) for label in checkpoint.get("classes", ()))
    if not classes or len(set(classes)) != len(classes):
        raise ValueError(f"Invalid class labels in checkpoint at {model_path}")
    expected_architectures = {
        "image_only": "efficientnet_b0_image_only",
        "landmarks_only": "landmark_mlp_only",
        "multimodal": "efficientnet_b0_landmark_fusion",
    }
    if checkpoint.get("architecture") != expected_architectures[model_type]:
        raise ValueError(f"Invalid architecture metadata in checkpoint at {model_path}")

    if model_type == "image_only":
        model = build_efficientnet_b0_image_classifier(
            num_classes=len(classes), pretrained=False
        )
    elif model_type == "landmarks_only":
        if checkpoint.get("landmark_feature_count") != 63:
            raise ValueError(f"Invalid landmark feature count in checkpoint at {model_path}")
        model = LandmarkOnlyClassifier(num_classes=len(classes))
    else:
        if checkpoint.get("landmark_feature_count") != 63:
            raise ValueError(f"Invalid landmark feature count in checkpoint at {model_path}")
        model = build_efficientnet_b0_fusion(
            num_classes=len(classes), pretrained=False
        )

    state_dict = checkpoint.get("state_dict")
    if not isinstance(state_dict, dict):
        raise ValueError(f"Missing model weights in checkpoint at {model_path}")
    model.load_state_dict(state_dict)
    model.to("cpu")
    model.eval()

    image_transform = None
    if model_type != "landmarks_only":
        image_size = checkpoint.get("image_size")
        if not isinstance(image_size, int) or image_size <= 0:
            raise ValueError(f"Invalid image size in checkpoint at {model_path}")
        image_transform = efficientnet_b0_image_transform(
            image_size=image_size, pretrained=True
        )

    checkpoint_metrics = checkpoint.get("metrics")
    dataset_name = (
        checkpoint_metrics.get("dataset")
        if isinstance(checkpoint_metrics, dict)
        else None
    )
    if dataset_name is None and "cnn_libras" in model_path.stem:
        dataset_name = "cnn-libras"

    return CNNLiveModel(
        model,
        model_type,
        classes,
        image_transform=image_transform,
        dataset_name=dataset_name,
    )


def load_named_model(model_path: Path | str):
    """Load an SVM or CNN model and infer its modality from its saved filename/artifact."""
    model_path = Path(model_path)
    if model_path.suffix.lower() == ".pkl":
        return "svm", load_model(model_path)
    if model_path.suffix.lower() == ".pt":
        model = load_cnn_model(model_path)
        return model.model_type, model
    raise ValueError(f"Unsupported model file type: {model_path.suffix}")


def create_video_landmarker(model_path: Path | str = DEFAULT_HAND_LANDMARKER_MODEL):
    """Create a MediaPipe Tasks landmarker configured for webcam video."""
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Hand model not found at {model_path}; run collect_data.py to download it."
        )

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(options)


def to_mp_image(frame_bgr):
    """Convert an OpenCV frame to a MediaPipe SRGB image."""
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)


def predict_sign(model, landmarks) -> str:
    """Predict a sign from one hand's 21 MediaPipe landmarks."""
    features = normalize_landmarks(landmarks).reshape(1, -1)
    return str(model.predict(features)[0])


def predict_cnn_sign(
    live_model: CNNLiveModel,
    landmarks,
    frame=None,
    show_input_crop: bool = False,
) -> tuple[str, float] | None:
    """Predict a class and confidence from the selected CNN input modalities."""
    import torch

    landmark_tensor = torch.from_numpy(normalize_landmarks(landmarks)).unsqueeze(0)
    image_tensor = None
    if live_model.model_type != "landmarks_only":
        if frame is None:
            raise ValueError(f"{live_model.model_type} inference requires a video frame")
        crop = (
            get_square_hand_crop(frame, landmarks)
            if live_model.dataset_name == "cnn-libras"
            else get_hand_crop(frame, landmarks)
        )
        if crop is None:
            return None
        if show_input_crop:
            cv2.imshow("CNN input crop (before resize/normalize)", crop)
        if live_model.image_transform is None:
            raise ValueError(f"{live_model.model_type} model has no image transform")
        image_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        image_tensor = live_model.image_transform(Image.fromarray(image_rgb)).unsqueeze(0)

    model = live_model.model
    with torch.inference_mode():
        if live_model.model_type == "landmarks_only":
            logits = model(landmark_tensor.to(live_model.device))
        elif live_model.model_type == "image_only":
            logits = model(image_tensor.to(live_model.device))
        else:
            logits = model(
                image_tensor.to(live_model.device),
                landmark_tensor.to(live_model.device),
            )
        probabilities = torch.softmax(logits, dim=1)[0]
        class_index = int(probabilities.argmax().item())
        confidence = float(probabilities[class_index].item())
    return live_model.classes[class_index], confidence


def draw_hand_landmarks(
    frame,
    landmarks,
    show_indices: bool = False,
) -> None:
    """Draw MediaPipe's 21-point hand skeleton on the camera frame."""
    height, width = frame.shape[:2]
    points = [
        (
            min(max(int(round(landmark.x * width)), 0), width - 1),
            min(max(int(round(landmark.y * height)), 0), height - 1),
        )
        for landmark in landmarks
    ]
    if len(points) != 21:
        return

    line_thickness = max(2, round(min(height, width) / 240))
    point_radius = max(3, round(min(height, width) / 150))
    for start, end in HAND_LANDMARK_CONNECTIONS:
        cv2.line(
            frame, points[start], points[end], (255, 190, 40),
            line_thickness, cv2.LINE_AA,
        )

    for index, point in enumerate(points):
        color = (0, 170, 255) if index == 0 else (80, 255, 170)
        cv2.circle(frame, point, point_radius, color, -1, cv2.LINE_AA)
        cv2.circle(frame, point, point_radius, (15, 25, 35), 1, cv2.LINE_AA)
        if show_indices:
            cv2.putText(
                frame, str(index), (point[0] + point_radius, point[1] - point_radius),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA,
            )


def run_demo(
    camera_index: int = CAMERA_INDEX,
    model_path: Path | str | None = None,
    hand_landmarker_model_path: Path | str = DEFAULT_HAND_LANDMARKER_MODEL,
    model_type: str = "svm",
    model_name: str | None = None,
    models_dir: Path | str = MODELS_DIR,
    show_landmark_indices: bool = False,
    show_input_crop: bool = False,
) -> None:
    """Show live predictions until q or Escape is pressed."""
    if model_name is not None:
        model_path = resolve_model_name(model_name, models_dir)
        model_type, model = load_named_model(model_path)
    else:
        if model_type not in MODEL_TYPES:
            raise ValueError(f"model_type must be one of {MODEL_TYPES}")
        if model_path is None:
            model_path = DEFAULT_MODEL_PATH if model_type == "svm" else CNN_MODEL_PATHS[model_type]
        model = (
            load_model(model_path)
            if model_type == "svm"
            else load_cnn_model(model_path, model_type)
        )
    dataset_label = f", dataset={model.dataset_name}" if isinstance(model, CNNLiveModel) and model.dataset_name else ""
    print(f"Using model: {model_path} ({model_type}{dataset_label})")
    capture = cv2.VideoCapture(camera_index)
    landmarker = None
    try:
        if not capture.isOpened():
            raise RuntimeError(
                f"Cannot open camera index {camera_index}; check that a camera is connected."
            )

        landmarker = create_video_landmarker(hand_landmarker_model_path)
        last_timestamp_ms = -1

        while True:
            success, frame = capture.read()
            if not success:
                break

            # Match the mirrored signing view used during data collection.
            frame = cv2.flip(frame, 1)
            timestamp_ms = max(int(time.monotonic() * 1000), last_timestamp_ms + 1)
            last_timestamp_ms = timestamp_ms
            result = landmarker.detect_for_video(to_mp_image(frame), timestamp_ms)

            if result.hand_landmarks:
                hand_landmarks = result.hand_landmarks[0]
                if model_type == "svm":
                    label = predict_sign(model, hand_landmarks)
                    message, color = f"LIBRAS: {label}", (0, 220, 0)
                else:
                    prediction = predict_cnn_sign(
                        model, hand_landmarks, frame,
                        show_input_crop=show_input_crop,
                    )
                    if prediction is None:
                        message, color = "Hand crop unavailable", (0, 0, 255)
                    else:
                        label, confidence = prediction
                        message = f"{model_type}: {label} ({confidence:.0%})"
                        color = (0, 220, 0)
                draw_hand_landmarks(
                    frame, hand_landmarks, show_indices=show_landmark_indices
                )
            else:
                message, color = "No hand detected", (0, 0, 255)

            cv2.putText(
                frame,
                message,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                color,
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                "q / Esc: quit",
                (20, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (220, 220, 220),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow(WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        capture.release()
        try:
            if landmarker is not None:
                landmarker.close()
        finally:
            cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run live LIBRAS static-sign recognition.")
    parser.add_argument("--camera", type=int, default=CAMERA_INDEX, help="webcam device index")
    parser.add_argument(
        "--model-type",
        choices=MODEL_TYPES,
        default=None,
        help="classifier variant; used with --model path (default: svm)",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="checkpoint path; defaults to the selected model under models/",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="select a saved .pt or .pkl filename from models/",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="list available filenames under models/ and exit",
    )
    parser.add_argument(
        "--show-landmark-indices",
        action="store_true",
        help="draw each MediaPipe landmark index beside its point",
    )
    parser.add_argument(
        "--show-input-crop",
        action="store_true",
        help="show the clean image crop passed to image-based CNN models",
    )
    parser.add_argument(
        "--hand-model",
        type=Path,
        default=DEFAULT_HAND_LANDMARKER_MODEL,
        help="MediaPipe Hand Landmarker task model",
    )
    args = parser.parse_args()
    if args.list_models:
        names = available_model_names()
        print("\n".join(names) if names else "No saved models found in models/")
        return
    if args.model_name is not None and (args.model is not None or args.model_type is not None):
        parser.error("--model-name cannot be combined with --model or --model-type")
    run_demo(
        camera_index=args.camera,
        model_path=args.model,
        hand_landmarker_model_path=args.hand_model,
        model_type=args.model_type or "svm",
        model_name=args.model_name,
        show_landmark_indices=args.show_landmark_indices,
        show_input_crop=args.show_input_crop,
    )


if __name__ == "__main__":
    main()
