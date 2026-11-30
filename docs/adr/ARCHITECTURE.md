---
doc_type: adr
domain: architecture
stack: [python, opencv, mediapipe, scikit-learn, pytorch, torchvision, matplotlib]
node_id: "adr:architecture"
tags: [architecture, computer-vision, machine-learning, libras]
edges:
  - relation: references
    target: "adr:tests"
updated: 2026-11-11
---
# Project Architecture

## OVERVIEW

Current repository implements guided MediaPipe capture, Phase A RBF-SVM training and webcam inference, plus Phase C Colab and local GPU experiments. The paired-data comparison trains image-only, landmark-only, and fused variants; the `cnn-libras` experiment remains image-only. Saved SVM/CNN models run through the local CPU webcam demo.

## FOLDER STRUCTURE

```
libras-cv/
├── collect_data.py        # Implemented webcam collection entrypoint
├── requirements.txt       # Python dependency manifest
├── data/                  # Local ignored datasets and personal crops; do not track
├── models/                # Local ignored model artifacts; do not track
├── scripts/               # Add one-off developer utilities here
├── src/                   # Add shared feature extraction and model utilities here
├── notebooks/             # Add training and evaluation experiments here
└── docs/                  # Add project memory under adr/ or feature/
```

## LAYERS

- **Data layer** (`data/`): Local datasets, crop JPEGs, and landmark sidecars. PROHIBITED: committing image data to git.
- **Collection layer** (`collect_data.py`): Implemented MediaPipe Tasks capture. Saves a clean hand crop and paired raw landmark JSON.
- **Training layer** (`src/`, `notebooks/`): Phase A SVM and Phase C image-only EfficientNet-B0, landmark-only MLP, and fused EfficientNet-B0/MLP pipelines implemented. Original Phase C notebooks run on Colab T4; separate local CUDA/ROCm notebooks support the same paired-data and image-only experiments. `cnn-libras` stays image-only because it has no landmark sidecars.
- **Inference layer** (`demo.py`): Loads an SVM or CNN by its filename in `models/` and runs it on local CPU. Image models use the MediaPipe hand crop; landmark inputs use wrist-relative coordinates.
- **Shared utilities** (`src/`): Modality-specific and paired loading, wrist normalization, image and landmark classifiers, multimodal fusion, shared training/evaluation, Colab-local dataset staging, epoch progress reporting, best-checkpoint saving, and comparison plots.

## MODULES

| Module | Responsibility | Location and status |
|---|---|---|
| collect_data | Webcam-guided crop collection | `collect_data.py` — implemented |
| landmarks_svm | Landmark extraction, wrist normalization, SVM training | `src/landmark_svm.py`, `notebooks/02_landmarks_svm.ipynb` — implemented |
| multimodal_cnn | Three-variant comparison and `cnn-libras` image-only training on Colab or local CUDA/ROCm | `src/multimodal_cnn.py`, `notebooks/03_cnn_efficientnet.ipynb`, `notebooks/03_cnn_efficientnet_local_gpu.ipynb`, `notebooks/04_cnn_libras_colab.ipynb`, `notebooks/04_cnn_libras_local_gpu.ipynb` |
| demo | Live SVM and CNN inference and OpenCV HUD | `demo.py` — select a saved artifact with `--model-name` |

## PATTERNS

```python
# REQUIRED: Wrist-relative landmark normalization (handedness-agnostic SVM input)
wrist = landmarks[0]
normalized = [(lm.x - wrist.x, lm.y - wrist.y, lm.z - wrist.z) for lm in landmarks]

# WRONG: Raw landmark coordinates fed directly to classifier
features = [(lm.x, lm.y, lm.z) for lm in landmarks]  # breaks on left/right hand flip
```

```python
# REQUIRED: Hand-crop saved as JPEG for CNN training (mediapipe bbox + padding)
crop = frame[y_min:y_max, x_min:x_max]
cv2.imwrite(save_path, crop)

# WRONG: Full webcam frame saved — wastes storage, hurts CNN accuracy
cv2.imwrite(save_path, frame)
```

## INTEGRATIONS

| External Service / Component | Purpose | Connection / Authentication Method |
|---|---|---|
| MediaPipe Tasks Hand Landmarker | Hand detection + 21-point 3D landmark extraction | IMAGE mode for extraction and VIDEO mode for webcam inference; model cached in `~/.cache/libras-recognition/` |
| Kaggle CLI | Fallback download for `cnn-libras` | Notebook 04 uses a Colab Secret token and downloads to `/content/cnn-libras` only when no uploaded or Drive copy is available |
| VS Code Colab extension | Upload local files and folders to a Colab runtime | Notebook 04 can read the uploaded `data/cnn-libras` folder from Colab runtime storage |
| Google Colab | Phase C paired-data comparison and `cnn-libras` image-only training | T4 runtime; notebook 03 stages paired Drive data locally, notebook 04 prefers uploaded data then Kaggle fallback, and both save validation-improving checkpoints to Drive |
| PyTorch ROCm/CUDA | Local GPU training experiments | Local notebook 03 trains three paired-data variants from `data/personal/`; local notebook 04 trains image-only from `data/cnn-libras/`; outputs go to ignored `models/` |
| OpenCV VideoCapture | Webcam frame read + HUD rendering | Device index (`CAMERA_INDEX=0`) |
| scikit-learn SVM | RBF classifier on wrist-relative landmark vectors | Local training utility; model saved to ignored `models/svm_model.pkl` |
| PyTorch / torchvision | EfficientNet-B0 image-only and fused models; landmark-only MLP | Colab T4 notebooks and local CUDA/ROCm adaptations; notebook 04 variants train from `cnn-libras` image splits |

<!-- DOCUMENT MAP: omitted — this baseline ADR has exactly 1 edge. The ## REFERENCES section below carries the relation. -->

## REFERENCES

- [**README.md**](../README.md): Main documentation index.
- [**TESTS.md**](./TESTS.md): Testing strategies and commands.
