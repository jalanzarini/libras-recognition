# libras-cv — LIBRAS Static Alphabet Recognition

Real-time Brazilian Sign Language (LIBRAS) static alphabet recognizer using Python and computer vision.

## Project Phases

| Phase | Approach | Status |
|---|---|---|
| A | MediaPipe hand landmarks → SVM | Implemented; latest personal-data run reached 96.67% holdout accuracy and 0.9666 macro-F1 on 1,050 samples |
| C | Hand-crop pixels, wrist-relative landmarks, or both | Colab T4 notebooks plus local CUDA/ROCm adaptations using `data/personal` and `data/cnn-libras` |

## Setup

Collector uses the MediaPipe Tasks Hand Landmarker API. On first run, it downloads the model to `~/.cache/libras-recognition/`.
Each successful capture saves a clean hand crop and paired raw landmark JSON sidecar.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data Collection

```bash
# Record all letters (50 samples each, ~20 min)
python collect_data.py

# Resume from a specific letter
python collect_data.py G
```

## Dataset (cnn-libras)

```bash
# Requires Kaggle API key (~/.kaggle/kaggle.json)
kaggle datasets download -d williansoliveira/cnn-libras -p data/cnn-libras --unzip
```

## Notebooks

| Notebook | Description |
|---|---|
| `notebooks/01_exploration.ipynb` | Planned; file not present |
| `notebooks/02_landmarks_svm.ipynb` | Phase A landmark extraction, evaluation, and SVM training |
| `notebooks/03_cnn_efficientnet.ipynb` | Train image-only, landmark-only, and fused models; compare metrics on Colab T4 |
| `notebooks/04_cnn_libras_colab.ipynb` | Train image-only EfficientNet from Kaggle's `cnn-libras` splits on Colab T4 |
| `notebooks/03_cnn_efficientnet_local_gpu.ipynb` | Compare image-only, landmark-only, and fused models on a local CUDA/ROCm GPU using `data/personal`; writes `_local_gpu.pt` checkpoints |
| `notebooks/04_cnn_libras_local_gpu.ipynb` | Train image-only EfficientNet on a local CUDA/ROCm GPU using `data/cnn-libras`; writes a distinct `_local_gpu.pt` checkpoint |

## Live Demo

Run Phase A or any saved Phase C model from a webcam:

```bash
# Phase A SVM (default)
python demo.py

# List saved filenames, then select one
python demo.py --list-models
python demo.py --model-name efficientnet_b0_image_only.pt
python demo.py --model-name landmark_mlp_only.pt
python demo.py --model-name multimodal_cnn.pt
python demo.py --model-name svm_model.pkl
```

The Phase C modes display prediction confidence and run on CPU. Notebook 04 saves `efficientnet_b0_cnn_libras.pt`; select it with the same `--model-name` option. Use `--camera 1` to select another camera. Press `q` or `Esc` to quit. The MediaPipe task model is cached under `~/.cache/libras-recognition/`.

## Letters Covered

`A B C D E F G I L M N O P Q R S T U V W Y` — 21 static signs (J and Z require motion; Phase 2).

## Controls (collect_data.py)

| Key | Action |
|---|---|
| `SPACE` | Capture frame |
| `n` | Skip to next letter |
| `r` | Restart current letter |
| `q` | Quit |
