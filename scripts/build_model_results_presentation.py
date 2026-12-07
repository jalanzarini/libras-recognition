"""Build a self-contained HTML presentation from saved model reports."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/libras-model-results-mpl")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PERSONAL_REPORTS = ROOT / "models/local_gpu/personal"
PERSONAL_AUGMENTED_REPORTS = ROOT / "models/local_gpu/personal-augmented"
PERSONAL_AUGMENTED_DATA = ROOT / "data/personal-augmented"
LIBRAS_REPORTS = ROOT / "models/local_gpu/cnn-libras"
OUT = ROOT / "presentations/model-results.html"

personal = json.loads((PERSONAL_REPORTS / "model_comparison.json").read_text())
personal_augmented = json.loads(
    (PERSONAL_AUGMENTED_REPORTS / "model_comparison.json").read_text()
)
augmentation_summary = json.loads(
    (PERSONAL_AUGMENTED_DATA / "augmentation_summary.json").read_text()
)
augmentation_manifest = pd.read_csv(
    PERSONAL_AUGMENTED_DATA / "augmentation_manifest.csv"
)
original_samples = augmentation_manifest[
    augmentation_manifest["variant"] == "original"
]
class_counts = original_samples.groupby("label").size()
class_count_distribution = class_counts.value_counts().sort_index()
class_distribution_text = " · ".join(
    f"{letters} letters × {samples}"
    for samples, letters in class_count_distribution.items()
)
class_distribution_cards = "".join(
    f'<div class="kpi"><strong>{letters}</strong><span>letters × {samples} pairs</span></div>'
    for samples, letters in class_count_distribution.items()
)
class_distribution_columns = max(len(class_count_distribution), 1)
augmentation_split = augmentation_summary["split"]
original_sample_count = sum(augmentation_split.values())
class_count = original_samples["label"].nunique()
augmented_train_count = augmentation_summary["training_images_after_augmentation"]
augmentation_copies = augmentation_summary["augmentation"][
    "copies_per_training_image"
]
libras = json.loads((LIBRAS_REPORTS / "cnn_libras_metrics.json").read_text())

COLORS = {
    "image_only": "#4bd6c4",
    "landmarks_only": "#ff8d72",
    "multimodal": "#a995ff",
    "accent": "#f4c56a",
    "muted": "#9eb0c7",
    "grid": "#35455b",
    "paper": "#dce7f4",
}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": COLORS["paper"],
        "axes.labelcolor": COLORS["muted"],
        "xtick.color": COLORS["muted"],
        "ytick.color": COLORS["muted"],
        "axes.edgecolor": COLORS["grid"],
        "axes.facecolor": "none",
        "figure.facecolor": "none",
        "axes.titlecolor": COLORS["paper"],
    }
)


def as_svg(fig: plt.Figure) -> str:
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", transparent=True, bbox_inches="tight")
    plt.close(fig)
    value = buffer.getvalue()
    svg = value[value.index("<svg"):]
    return "\n".join(line.rstrip() for line in svg.splitlines()) + "\n"


def personal_metrics_chart() -> str:
    names = ["Image only", "Landmarks only", "Multimodal"]
    keys = ["image_only", "landmarks_only", "multimodal"]
    accuracy = [personal[k]["test"]["accuracy"] * 100 for k in keys]
    macro_f1 = [personal[k]["test"]["macro_f1"] * 100 for k in keys]
    fig, ax = plt.subplots(figsize=(8.7, 3.6))
    x = range(len(names))
    width = 0.32
    bars_a = ax.bar([i - width / 2 for i in x], accuracy, width, label="Accuracy", color="#4bd6c4")
    bars_f = ax.bar([i + width / 2 for i in x], macro_f1, width, label="Macro-F1", color="#a995ff")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Held-out test score (%)")
    ax.set_xticks(list(x), names)
    ax.grid(axis="y", color=COLORS["grid"], alpha=0.75, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncols=2, loc="upper left")
    ax.bar_label(bars_a, fmt="%.1f", padding=3, color=COLORS["paper"], fontsize=9)
    ax.bar_label(bars_f, fmt="%.1f", padding=3, color=COLORS["paper"], fontsize=9)
    fig.tight_layout()
    return as_svg(fig)


def personal_training_chart() -> str:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.7))
    labels = {
        "image_only": "Image only",
        "landmarks_only": "Landmarks only",
        "multimodal": "Multimodal",
    }
    for key, label in labels.items():
        history = pd.read_csv(PERSONAL_REPORTS / f"{key}_training_history.csv")
        color = COLORS[key]
        axes[0].plot(history["epoch"], history["validation_macro_f1"], color=color, linewidth=2.3, label=label)
        axes[1].plot(history["epoch"], history["validation_loss"], color=color, linewidth=2.3, label=label)
    axes[0].set(title="Validation macro-F1", xlabel="Epoch", ylabel="Score", ylim=(0, 1.05))
    axes[1].set(title="Validation loss", xlabel="Epoch", ylabel="Cross-entropy")
    for ax in axes:
        ax.grid(color=COLORS["grid"], alpha=0.75, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return as_svg(fig)


def augmented_metrics_chart() -> str:
    names = ["Image only", "Landmarks only", "Multimodal"]
    keys = ["image_only", "landmarks_only", "multimodal"]
    accuracy = [personal_augmented[k]["test"]["accuracy"] * 100 for k in keys]
    macro_f1 = [personal_augmented[k]["test"]["macro_f1"] * 100 for k in keys]
    fig, ax = plt.subplots(figsize=(8.7, 3.6))
    x = range(len(names))
    width = 0.32
    bars_a = ax.bar([i - width / 2 for i in x], accuracy, width, label="Accuracy", color="#4bd6c4")
    bars_f = ax.bar([i + width / 2 for i in x], macro_f1, width, label="Macro-F1", color="#a995ff")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Held-out test score (%)")
    ax.set_xticks(list(x), names)
    ax.grid(axis="y", color=COLORS["grid"], alpha=0.75, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncols=2, loc="upper left")
    ax.bar_label(bars_a, fmt="%.1f", padding=3, color=COLORS["paper"], fontsize=9)
    ax.bar_label(bars_f, fmt="%.1f", padding=3, color=COLORS["paper"], fontsize=9)
    fig.tight_layout()
    return as_svg(fig)


def augmented_training_chart() -> str:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.7))
    labels = {
        "image_only": "Image only",
        "landmarks_only": "Landmarks only",
        "multimodal": "Multimodal",
    }
    for key, label in labels.items():
        history = pd.read_csv(
            PERSONAL_AUGMENTED_REPORTS / f"{key}_training_history.csv"
        )
        color = COLORS[key]
        axes[0].plot(history["epoch"], history["validation_macro_f1"], color=color, linewidth=2.3, label=label)
        axes[1].plot(history["epoch"], history["validation_loss"], color=color, linewidth=2.3, label=label)
    axes[0].set(title="Validation macro-F1", xlabel="Epoch", ylabel="Score", ylim=(0, 1.05))
    axes[1].set(title="Validation loss", xlabel="Epoch", ylabel="Cross-entropy")
    for ax in axes:
        ax.grid(color=COLORS["grid"], alpha=0.75, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return as_svg(fig)


def libras_training_chart() -> str:
    history = pd.read_csv(LIBRAS_REPORTS / "cnn_libras_training_history.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.3))
    axes[0].plot(history["epoch"], history["validation_accuracy"], color="#4bd6c4", linewidth=2.4)
    axes[0].axvline(libras["best_epoch"], color=COLORS["accent"], linestyle="--", linewidth=1.5)
    axes[0].set(title="Validation accuracy", xlabel="Epoch", ylabel="Score", ylim=(0, 1.05))
    axes[1].plot(history["epoch"], history["train_loss"], color="#a995ff", linewidth=2.2, label="Train")
    axes[1].plot(history["epoch"], history["validation_loss"], color="#ff8d72", linewidth=2.2, label="Validation")
    axes[1].axvline(libras["best_epoch"], color=COLORS["accent"], linestyle="--", linewidth=1.5)
    axes[1].set(title="Training loss", xlabel="Epoch", ylabel="Cross-entropy")
    for ax in axes:
        ax.grid(color=COLORS["grid"], alpha=0.75, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].legend(frameon=False)
    fig.tight_layout()
    return as_svg(fig)


def pct(value: float) -> str:
    return f"{value * 100:.2f}%"


personal_chart = personal_metrics_chart()
personal_curves = personal_training_chart()
augmented_chart = augmented_metrics_chart()
augmented_curves = augmented_training_chart()
libras_curves = libras_training_chart()

rows = []
for key, label, model_name in (
    ("image_only", "Image only", "EfficientNet-B0"),
    ("landmarks_only", "Landmarks only", "MLP on 63 features"),
    ("multimodal", "Multimodal", "EfficientNet-B0 + MLP"),
):
    metrics = personal[key]["test"]
    test_count = sum(map(sum, metrics["confusion_matrix"]))
    correct = round(metrics["accuracy"] * test_count)
    rows.append(
        f'<tr><td><span class="dot {key}"></span>{label}</td><td>{model_name}</td>'
        f'<td>{correct}/{test_count}</td><td>{pct(metrics["accuracy"])}</td>'
        f'<td>{pct(metrics["macro_f1"])}</td></tr>'
    )

augmented_rows = []
cross_model_rows = [
    '<tr><td>SVM · landmarks</td><td class="teal"><b>96.67%</b></td><td>210 holdout · prior 1,050-pair run</td></tr>'
]
for key, label, model_name, color in (
    ("image_only", "Image only", "EfficientNet-B0", "teal"),
    ("landmarks_only", "Landmarks only", "MLP on 63 features", "coral"),
    ("multimodal", "Multimodal", "EfficientNet-B0 + MLP", "violet"),
):
    metrics = personal_augmented[key]["test"]
    test_count = sum(map(sum, metrics["confusion_matrix"]))
    correct = round(metrics["accuracy"] * test_count)
    augmented_rows.append(
        f'<tr><td><span class="dot {key}"></span>{label}</td><td>{model_name}</td>'
        f'<td>{correct}/{test_count}</td><td>{pct(metrics["accuracy"])}</td>'
        f'<td>{pct(metrics["macro_f1"])}</td></tr>'
    )
    cross_model_rows.append(
        f'<tr><td>{label} · personal augmented</td><td class="{color}"><b>{pct(metrics["accuracy"])}</b></td>'
        f'<td>{test_count} held-out test</td></tr>'
    )

for key, label, color in (
    ("image_only", "Image only", "teal"),
    ("landmarks_only", "Landmarks only", "coral"),
    ("multimodal", "Multimodal", "violet"),
):
    metrics = personal[key]["test"]
    test_count = sum(map(sum, metrics["confusion_matrix"]))
    cross_model_rows.insert(
        1 + (0 if key == "image_only" else 1 if key == "landmarks_only" else 2),
        f'<tr><td>{label} · original personal</td><td class="{color}"><b>{pct(metrics["accuracy"])}</b></td>'
        f'<td>{test_count} held-out test · 1,050-pair run</td></tr>'
    )
cross_model_rows.append(
    '<tr><td>Image-only · cnn-libras</td><td class="gold"><b>100.00%</b></td><td>11,548 source test</td></tr>'
)

html = f'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>LIBRAS Recognition — Model Results</title>
<style>
:root{{--bg:#080f1b;--panel:#111c2b;--panel2:#152235;--line:#2a3a50;--ink:#f4f7fb;--muted:#a9b8cb;--teal:#4bd6c4;--coral:#ff8d72;--violet:#a995ff;--gold:#f4c56a}}
*{{box-sizing:border-box}}html,body{{margin:0;width:100%;height:100%;background:var(--bg);color:var(--ink);font-family:Inter,Aptos,system-ui,-apple-system,Segoe UI,sans-serif}}
body{{overflow:hidden}}.shell{{width:100vw;height:100vh;display:grid;place-items:center;background:radial-gradient(ellipse at 15% 8%,#172b3d 0,transparent 42%),var(--bg)}}
.slide{{display:none;position:relative;width:min(100vw,177.7778vh);height:min(100vh,56.25vw);overflow:hidden;padding:5.2% 6.1% 6.5%;background:linear-gradient(145deg,rgba(20,34,52,.96),rgba(8,15,27,.98));}}
.slide.active{{display:flex;flex-direction:column}}.slide:after{{content:"";position:absolute;inset:auto -8% -38% 58%;height:64%;background:radial-gradient(ellipse,rgba(75,214,196,.08),transparent 67%);pointer-events:none}}
.top{{display:flex;justify-content:space-between;align-items:center;color:var(--muted);font-size:clamp(10px,.9vw,14px);letter-spacing:.17em;text-transform:uppercase;margin-bottom:3.4%}}
.top b{{color:var(--teal);font-weight:650}}h1,h2,h3,p{{margin-top:0}}h1{{font-size:clamp(32px,4.1vw,62px);line-height:1.04;letter-spacing:-.045em;margin-bottom:1.3rem;max-width:920px}}h2{{font-size:clamp(24px,2.8vw,42px);letter-spacing:-.035em;line-height:1.08;margin-bottom:1rem}}h3{{font-size:clamp(16px,1.45vw,22px);margin-bottom:.65rem}}p,li{{font-size:clamp(13px,1.15vw,18px);line-height:1.48;color:var(--muted)}}.lead{{font-size:clamp(16px,1.5vw,23px);max-width:760px}}.eyebrow{{color:var(--teal);font-size:clamp(11px,.95vw,15px);letter-spacing:.16em;text-transform:uppercase;font-weight:700;margin-bottom:1rem}}
.grid{{display:grid;gap:1rem}}.two{{grid-template-columns:1fr 1fr}}.three{{grid-template-columns:repeat(3,1fr)}}.card{{background:linear-gradient(150deg,rgba(24,39,59,.93),rgba(15,26,41,.92));border:1px solid rgba(154,177,204,.17);border-radius:17px;padding:1.2rem 1.35rem;min-width:0}}.card p:last-child{{margin-bottom:0}}.small{{font-size:clamp(11px,.9vw,14px)}}.muted{{color:var(--muted)}}.teal{{color:var(--teal)}}.coral{{color:var(--coral)}}.violet{{color:var(--violet)}}.gold{{color:var(--gold)}}
.chips{{display:flex;gap:.55rem;flex-wrap:wrap;margin:1rem 0 1.4rem}}.chip{{border:1px solid var(--line);border-radius:999px;padding:.45rem .72rem;color:#dce7f4;font-size:clamp(10px,.82vw,13px);background:rgba(255,255,255,.035)}}
.hero-stat{{font-size:clamp(48px,7vw,104px);font-weight:760;letter-spacing:-.07em;line-height:.98}}.stat-label{{text-transform:uppercase;letter-spacing:.15em;color:var(--muted);font-size:clamp(10px,.9vw,14px);margin-top:.55rem}}.kpis{{display:grid;grid-template-columns:repeat(3,1fr);gap:1rem;margin-top:1.4rem}}.kpi{{padding:1rem 1.1rem;border-left:2px solid var(--teal);background:rgba(255,255,255,.035);border-radius:0 12px 12px 0}}.kpi strong{{display:block;font-size:clamp(22px,2.8vw,42px);letter-spacing:-.04em}}.kpi span{{color:var(--muted);font-size:clamp(11px,.9vw,14px)}}
.flow{{display:grid;grid-template-columns:repeat(4,1fr);gap:.75rem;align-items:stretch;margin-top:1.15rem}}.flowbox{{border:1px solid var(--line);border-radius:14px;padding:1rem;background:rgba(255,255,255,.025);position:relative}}.flowbox:not(:last-child):after{{content:"→";position:absolute;right:-.69rem;top:42%;z-index:2;color:var(--gold);font-size:1.1rem;background:var(--bg);padding:0 .12rem}}.step{{color:var(--teal);text-transform:uppercase;font-size:clamp(9px,.75vw,12px);letter-spacing:.14em;font-weight:700;margin-bottom:.55rem}}.flowbox strong{{font-size:clamp(13px,1.18vw,18px);display:block;margin-bottom:.35rem}}.flowbox small{{color:var(--muted);font-size:clamp(10px,.82vw,13px);line-height:1.35;display:block}}
.chart{{width:100%;min-height:230px}}.chart svg{{width:100%;height:auto;max-height:400px;overflow:visible}}.chart-card{{padding:.55rem .8rem .25rem;background:rgba(255,255,255,.02);border:1px solid rgba(154,177,204,.12);border-radius:16px}}
table{{width:100%;border-collapse:collapse;font-size:clamp(11px,.96vw,15px);margin-top:.5rem}}th{{text-align:left;color:var(--muted);font-size:.78em;text-transform:uppercase;letter-spacing:.1em;padding:.7rem .5rem;border-bottom:1px solid var(--line)}}td{{padding:.85rem .5rem;border-bottom:1px solid rgba(154,177,204,.12)}}tbody tr:last-child td{{border-bottom:0}}.dot{{width:.65rem;height:.65rem;border-radius:50%;display:inline-block;margin-right:.5rem}}.dot.image_only{{background:var(--teal)}}.dot.landmarks_only{{background:var(--coral)}}.dot.multimodal{{background:var(--violet)}}
.note{{display:none;position:absolute;z-index:4;left:6%;right:6%;bottom:7.8%;padding:.85rem 1rem;background:#f4f7fb;color:#1b2738;border-radius:10px;font-size:clamp(11px,.85vw,13px);line-height:1.4;box-shadow:0 8px 30px #0008}}.notes-on .note{{display:block}}
.controls{{position:fixed;z-index:20;left:50%;bottom:14px;transform:translateX(-50%);display:flex;align-items:center;gap:12px;color:#b2c1d4;background:rgba(8,15,27,.84);border:1px solid #26364a;border-radius:999px;padding:7px 12px;backdrop-filter:blur(12px);font-size:12px}}button{{background:transparent;border:0;color:inherit;cursor:pointer;font:inherit;padding:4px 7px}}button:hover{{color:white}}.progress{{width:92px;height:3px;background:#324358;border-radius:9px;overflow:hidden}}.progress i{{display:block;height:100%;width:0;background:var(--teal)}}.cover h1{{max-width:850px}}.cover .glow{{position:absolute;right:7%;top:19%;width:31%;height:54%;border-radius:50%;background:radial-gradient(circle,rgba(75,214,196,.22),rgba(169,149,255,.11) 42%,transparent 71%);filter:blur(12px)}}.cover .cover-mark{{position:absolute;right:14%;top:28%;width:18%;height:36%;border:1px solid rgba(75,214,196,.35);border-radius:45% 45% 40% 40%;transform:rotate(-8deg)}}.cover .cover-mark:before,.cover .cover-mark:after{{content:"";position:absolute;background:var(--teal);opacity:.75;border-radius:100px}}.cover .cover-mark:before{{width:3px;height:75%;left:34%;top:9%;transform:rotate(18deg);box-shadow:24px -13px 0 rgba(75,214,196,.7),48px -5px 0 rgba(75,214,196,.62),70px 15px 0 rgba(75,214,196,.54)}}.cover .cover-mark:after{{width:71%;height:3px;top:53%;left:12%;transform:rotate(-8deg);box-shadow:0 24px 0 rgba(75,214,196,.55)}}.cover-content{{position:relative;z-index:2;margin-top:8%}}.tagline{{font-size:clamp(13px,1.2vw,18px);letter-spacing:.11em;color:#d5e1ed;text-transform:uppercase}}
.callout{{border-left:3px solid var(--gold);padding:.75rem 1rem;background:rgba(244,197,106,.07);border-radius:0 12px 12px 0;color:#e9edf3;font-size:clamp(12px,1vw,15px);line-height:1.45}}.footer-label{{position:absolute;bottom:3.4%;left:6.1%;color:#778ba4;font-size:clamp(9px,.72vw,11px);letter-spacing:.1em;text-transform:uppercase}}
@media(max-width:700px){{.slide{{padding:6% 5% 10%}}.flow{{gap:.4rem}}.flowbox{{padding:.6rem}}.card{{padding:.8rem}}}}
</style>
</head><body><div class="shell" id="shell">

<section class="slide cover active" data-note="Frame this as a static alphabet classifier: 21 letters are included. J and Z require motion and are outside this experiment.">
  <div class="glow"></div><div class="cover-mark"></div><div class="top"><b>LIBRAS RECOGNITION</b><span>RESULTS · 2026</span></div>
  <div class="cover-content"><div class="eyebrow">Computer vision · Phase A + Phase C</div><h1>From hand landmarks to multimodal sign classification</h1>
  <p class="lead">A results review of eight reported model runs across the original and expanded personal data and the cnn-libras image dataset.</p>
  <div class="chips"><span class="chip">21 static letters</span><span class="chip">8 model runs</span><span class="chip">1,330 personal pairs</span><span class="chip">SVM + CNN</span></div>
  <div class="tagline">Project model review</div></div><div class="footer-label">Static alphabet only · J and Z excluded</div>
</section>

<section class="slide" data-note="The project compares distinct representations, not only model families. The SVM and landmark MLP see normalized coordinates; EfficientNet sees hand-crop pixels; the fused network receives both. The cnn-libras dataset has no landmark sidecars, so its run is image-only.">
  <div class="top"><b>01 · INPUT REPRESENTATIONS</b><span>Eight reported runs · five approach types</span></div><h2>One alphabet. Three ways to represent a hand.</h2>
  <div class="flow">
    <div class="flowbox"><div class="step">01 · landmarks</div><strong>MediaPipe hand points</strong><small>21 points × x, y, z coordinates</small></div>
    <div class="flowbox"><div class="step">02 · normalize</div><strong>Wrist-relative vector</strong><small>Subtract wrist; flatten to 63 values</small></div>
    <div class="flowbox"><div class="step">03 · classify</div><strong>StandardScaler + RBF SVM</strong><small>Phase A compact baseline</small></div>
    <div class="flowbox"><div class="step">04 · compare</div><strong>Landmark MLP</strong><small>Same vector, neural classifier</small></div>
  </div>
  <div class="grid three" style="margin-top:1.2rem">
    <div class="card"><div class="eyebrow teal">Pixels</div><h3>Image-only</h3><p>Hand crop → pretrained EfficientNet-B0.</p></div>
    <div class="card"><div class="eyebrow violet">Pixels + landmarks</div><h3>Multimodal</h3><p>EfficientNet-B0 image features fused with a landmark MLP.</p></div>
    <div class="card"><div class="eyebrow gold">Second image dataset</div><h3>cnn-libras</h3><p>Image-only EfficientNet-B0; no landmark sidecars available.</p></div>
  </div><div class="footer-label">Phase A = landmark SVM · Phase C = learned image / fusion models</div>
</section>

<section class="slide" data-note="The SVM input is not a raw image. Wrist-relative normalization reduces translation and handedness sensitivity. StandardScaler and the SVC are one sklearn pipeline; the RBF kernel creates nonlinear decision boundaries. This recorded run used 1,050 personal samples. The current 1,330-pair set has not yet been evaluated with a new SVM holdout.">
  <div class="top"><b>02 · PHASE A</b><span>Landmark SVM · prior 1,050-pair run</span></div><h2>Compact model. Explicit hand geometry.</h2>
  <div class="grid two" style="margin-top:.4rem;align-items:center">
    <div>
      <div class="flow" style="grid-template-columns:1fr 1fr;max-width:560px">
        <div class="flowbox"><div class="step">Input</div><strong>21 MediaPipe landmarks</strong><small>Each point provides x, y, z.</small></div>
        <div class="flowbox"><div class="step">Normalize</div><strong>63 wrist-relative values</strong><small>Landmark 0 is the wrist origin.</small></div>
        <div class="flowbox"><div class="step">Scale</div><strong>StandardScaler</strong><small>Fit on training samples.</small></div>
        <div class="flowbox"><div class="step">Decision</div><strong>RBF SVC</strong><small>Nonlinear 21-class boundary.</small></div>
      </div>
      <div class="chips"><span class="chip">1,050 samples</span><span class="chip">50 per letter</span><span class="chip">21 classes</span></div>
    </div>
    <div class="card" style="padding:1.6rem"><div class="eyebrow">Stratified 20% holdout · n=210</div><div class="hero-stat teal">96.67%</div><div class="stat-label">Accuracy · 203 of 210 correct</div>
      <div class="kpis"><div class="kpi"><strong>96.66%</strong><span>Macro-F1</span></div><div class="kpi"><strong>210</strong><span>Holdout samples</span></div><div class="kpi"><strong>1,050</strong><span>Final refit samples</span></div></div>
    </div>
  </div>
  <div class="callout" style="margin-top:1rem">Evaluation note: this holdout selected the SVM version, then the model was refit on all 1,050 samples. The expanded 1,330-pair set has not yet been evaluated in Phase A.</div>
  <div class="footer-label">Source: Phase A training record · models/svm_model.pkl</div>
</section>

<section class="slide" data-note="These are the original personal-data neural runs on 1,050 paired samples. Image and fusion branches use pretrained EfficientNet-B0. The landmark-only branch is an MLP. Validation macro-F1 controls checkpoint selection and early stopping; final scores come from the held-out 158-sample test partition. The expanded and augmented run appears later in the deck.">
  <div class="top"><b>03 · PERSONAL DATA</b><span>Notebook 03 · original 1,050-pair run</span></div><h2>One shared split. Three neural approaches.</h2>
  <div class="grid two" style="margin-top:.55rem;align-items:stretch">
    <div class="card"><div class="eyebrow">Paired personal dataset</div><h3>1,050 image + landmark pairs</h3>
      <div class="flow" style="grid-template-columns:repeat(3,1fr)">
        <div class="flowbox"><div class="step">Train</div><strong>735</strong><small>70%</small></div>
        <div class="flowbox"><div class="step">Validation</div><strong>157</strong><small>15%</small></div>
        <div class="flowbox"><div class="step">Test</div><strong>158</strong><small>15%</small></div>
      </div>
      <p class="small" style="margin-top:1rem">Same stratified split across all three models. 21 letters · 50 samples per letter.</p>
    </div>
    <div class="card"><div class="eyebrow violet">Training protocol</div>
      <ul><li>EfficientNet-B0 initialized with ImageNet weights.</li><li>Landmark-only model: MLP over 63 normalized features.</li><li>Multimodal model fuses image and landmark features.</li><li>AdamW; up to 30 epochs; validation macro-F1 selects the checkpoint.</li></ul>
      <p class="small">Local training: AMD RX 6750 XT · ROCm 7.15.0</p>
    </div>
  </div><div class="footer-label">Test set is small: 158 samples total, about 7–8 per class</div>
</section>

<section class="slide" data-note="Read the gap in both accuracy and macro-F1. Image-only and multimodal are close; on this test partition multimodal adds one correct prediction. The landmark-only MLP gets 40 of 158 correct, substantially below the image models. These scores apply to this personal capture setup and split.">
  <div class="top"><b>04 · PERSONAL DATA RESULTS</b><span>Original run · held-out test n=158</span></div><h2>Image features carry most of the signal.</h2>
  <div class="grid two" style="grid-template-columns:1.2fr .8fr;align-items:center;gap:1.35rem">
    <div class="chart-card"><div class="chart">{personal_chart}</div></div>
    <div class="card"><div class="eyebrow">Test metrics</div><table><thead><tr><th>Approach</th><th>Model</th><th>Correct</th><th>Accuracy</th><th>Macro-F1</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
      <div class="callout" style="margin-top:1rem">Multimodal beats image-only by <b>1 sample</b> on this test split.</div>
    </div>
  </div><div class="footer-label">All three evaluated on the same 158 held-out images</div>
</section>

<section class="slide" data-note="This comparison supports a limited conclusion: image-only and multimodal both perform strongly on this split. The tiny 0.63 percentage-point gap is one sample, so it is not evidence that fusion reliably improves generalization. The landmark MLP may need more data, different architecture or tuning; its result should not be generalized to all landmark classifiers or to the SVM.">
  <div class="top"><b>05 · INTERPRETATION</b><span>What the personal experiment says</span></div><h2>Fusion helps here by one sample. Landmarks alone lag.</h2>
  <div class="grid three" style="margin-top:.7rem">
    <div class="card"><div class="eyebrow teal">Image-only</div><div class="hero-stat teal" style="font-size:clamp(38px,5vw,70px)">153/158</div><p>Strong personal-data baseline using cropped pixels.</p></div>
    <div class="card"><div class="eyebrow violet">Multimodal</div><div class="hero-stat violet" style="font-size:clamp(38px,5vw,70px)">154/158</div><p>Highest score, but only one extra correct prediction.</p></div>
    <div class="card"><div class="eyebrow coral">Landmark MLP</div><div class="hero-stat coral" style="font-size:clamp(38px,5vw,70px)">40/158</div><p>63-coordinate neural branch needs further investigation.</p></div>
  </div>
  <div class="callout" style="margin-top:1.1rem">Practical reading: keep image-only as the simple CNN baseline; keep fusion as a candidate. Collect more independent sessions before claiming a real fusion advantage.</div>
  <div class="footer-label">Landmark MLP result is separate from the Phase A SVM result</div>
</section>

<section class="slide" data-note="These curves show validation behavior from the recorded runs. The validation data selected checkpoints; the test partition was evaluated after selection. Do not interpret a smooth curve or near-perfect validation as proof of performance on new signers or sessions.">
  <div class="top"><b>06 · TRAINING DYNAMICS</b><span>Notebook 03 · original dataset</span></div><h2>Training separates the image branches early.</h2>
  <div class="chart-card"><div class="chart">{personal_curves}</div></div>
  <div class="grid three" style="margin-top:.8rem">
    <div class="card small"><span class="dot image_only"></span>Image-only best epoch: <b>{personal['image_only']['training_history']['best_epoch']}</b></div>
    <div class="card small"><span class="dot landmarks_only"></span>Landmarks-only best epoch: <b>{personal['landmarks_only']['training_history']['best_epoch']}</b></div>
    <div class="card small"><span class="dot multimodal"></span>Multimodal best epoch: <b>{personal['multimodal']['training_history']['best_epoch']}</b></div>
  </div><div class="footer-label">Validation macro-F1 and validation loss · maximum 30 epochs</div>
</section>

<section class="slide" data-note="The expanded source set now contains 1,330 paired captures across 21 letters. Fourteen letters have 70 pairs and seven have 50, so the class counts are not fully balanced. The split was made at the original-sample level: 931 train, 199 validation, and 200 test. Only training images receive three conservative photometric copies; validation and test remain original captures.">
  <div class="top"><b>07 · EXPANDED PERSONAL DATA</b><span>Updated source and augmentation split</span></div><h2>New captures raise the paired set to {original_sample_count:,}.</h2>
  <div class="grid two" style="grid-template-columns:.9fr 1.1fr;align-items:stretch;margin-top:.45rem">
    <div class="card"><div class="eyebrow teal">Original paired captures</div><div class="hero-stat teal">{original_sample_count:,}</div>
      <div class="stat-label">image + landmark pairs · {class_count} letters</div>
      <div class="kpis" style="grid-template-columns:repeat({class_distribution_columns},1fr)">{class_distribution_cards}</div>
      <p class="small" style="margin-top:.8rem">Uneven class counts: {class_distribution_text}.</p>
    </div>
    <div class="card"><div class="eyebrow violet">Leakage-safe augmentation</div>
      <div class="flow" style="grid-template-columns:repeat(3,1fr)">
        <div class="flowbox"><div class="step">Train originals</div><strong>{augmentation_split['train_originals']:,}</strong><small>70% of pairs</small></div>
        <div class="flowbox"><div class="step">Validation</div><strong>{augmentation_split['validation']:,}</strong><small>originals only</small></div>
        <div class="flowbox"><div class="step">Test</div><strong>{augmentation_split['test']:,}</strong><small>originals only</small></div>
      </div>
      <p style="margin-top:1rem">Three mild brightness, color, gamma/noise, or blur variants per training image produce <b>{augmented_train_count:,}</b> training images.</p>
      <p class="small">No geometric changes; landmarks stay paired. Horizontal flips are applied online with matching landmark reflection.</p>
    </div>
  </div><div class="footer-label">Split at original-pair level before augmentation · validation and test are untouched</div>
</section>

<section class="slide" data-note="These saved local-GPU reports use the expanded 1,330-pair augmentation split, with the same 200 original test pairs for all three model variants. Image-only scored 196 of 200; multimodal scored 197 of 200, a one-sample difference. The landmark-only MLP scored 41 of 200. These results do not establish performance on a new signer or recording session.">
  <div class="top"><b>08 · AUGMENTED PERSONAL RESULTS</b><span>Updated run · held-out test n={augmentation_split['test']}</span></div><h2>Image and fusion models lead on the expanded set.</h2>
  <div class="grid two" style="grid-template-columns:1.2fr .8fr;align-items:center;gap:1.35rem">
    <div class="chart-card"><div class="chart">{augmented_chart}</div></div>
    <div class="card"><div class="eyebrow">Updated test metrics</div><table><thead><tr><th>Approach</th><th>Model</th><th>Correct</th><th>Accuracy</th><th>Macro-F1</th></tr></thead><tbody>{''.join(augmented_rows)}</tbody></table>
      <div class="callout" style="margin-top:1rem">Multimodal leads image-only by <b>one test sample</b> on this split.</div>
    </div>
  </div><div class="footer-label">Shared original-only test split · ROCm local GPU · checkpoints selected on validation data</div>
</section>

<section class="slide" data-note="Validation curves from the saved expanded-data reports. The models selected checkpoints at epochs 13, 7, and 10 respectively. Training variants never cross into validation or test. Strong metrics on this random sample split still do not show generalization across signers or sessions.">
  <div class="top"><b>09 · AUGMENTED TRAINING</b><span>Updated run · validation curves</span></div><h2>Checkpoint selection uses validation, not test.</h2>
  <div class="chart-card"><div class="chart">{augmented_curves}</div></div>
  <div class="grid three" style="margin-top:.8rem">
    <div class="card small"><span class="dot image_only"></span>Image-only best epoch: <b>{personal_augmented['image_only']['training_history']['best_epoch']}</b></div>
    <div class="card small"><span class="dot landmarks_only"></span>Landmarks-only best epoch: <b>{personal_augmented['landmarks_only']['training_history']['best_epoch']}</b></div>
    <div class="card small"><span class="dot multimodal"></span>Multimodal best epoch: <b>{personal_augmented['multimodal']['training_history']['best_epoch']}</b></div>
  </div><div class="footer-label">Validation macro-F1 and loss · augmented training data only</div>
</section>

<section class="slide" data-note="Notebook 04 uses the dataset's training folder for model fitting and validation, then evaluates the separate test folder. The 34,714 training-folder images are stratified into 29,506 training and 5,208 validation examples. The original test folder has 11,548 images. This is a distinct dataset and protocol from the personal set.">
  <div class="top"><b>10 · CNN-LIBRAS</b><span>Notebook 04 · image-only</span></div><h2>A larger image dataset. A perfect recorded score.</h2>
  <div class="grid two" style="grid-template-columns:.9fr 1.1fr;align-items:center">
    <div class="card"><div class="eyebrow gold">Dataset split</div>
      <div class="kpis" style="grid-template-columns:1fr 1fr"><div class="kpi"><strong>29,506</strong><span>Train</span></div><div class="kpi"><strong>5,208</strong><span>Validation</span></div><div class="kpi"><strong>11,548</strong><span>Test</span></div><div class="kpi"><strong>21</strong><span>Letters</span></div></div>
      <p style="margin-top:1rem">Pretrained EfficientNet-B0 on images only · best checkpoint at epoch {libras['best_epoch']}.</p>
      <p class="small">AMD RX 6750 XT · ROCm 7.15.0</p>
    </div>
    <div class="card" style="text-align:center;padding:1.7rem"><div class="eyebrow">Held-out test report</div><div class="hero-stat teal">100.00%</div><div class="stat-label">Accuracy · macro-F1 · per-class F1</div>
      <div class="kpis" style="grid-template-columns:1fr 1fr"><div class="kpi"><strong>11,548</strong><span>Correct / test samples</span></div><div class="kpi"><strong>{libras['best_epoch']}</strong><span>Best validation epoch</span></div></div>
      <p class="small" style="margin-top:1rem">Validation accuracy and macro-F1 also reached 100%.</p>
    </div>
  </div><div class="footer-label">Result as recorded in cnn_libras_metrics.json</div>
</section>

<section class="slide" data-note="This chart records training and validation loss alongside validation accuracy. The selected checkpoint is epoch 21. Perfect validation and test scores are consistent with each other, but they still need evaluation on a deduplicated, independent capture set.">
  <div class="top"><b>11 · CNN-LIBRAS DYNAMICS</b><span>Validation-selected checkpoint · epoch {libras['best_epoch']}</span></div><h2>Validation reached 100% before the final epoch.</h2>
  <div class="chart-card"><div class="chart">{libras_curves}</div></div>
  <div class="grid three" style="margin-top:.9rem">
    <div class="card"><div class="eyebrow teal">Train split</div><h3>29,506 images</h3><p class="small">Optimization data</p></div>
    <div class="card"><div class="eyebrow gold">Validation split</div><h3>5,208 images</h3><p class="small">Checkpoint selection</p></div>
    <div class="card"><div class="eyebrow violet">Test split</div><h3>11,548 images</h3><p class="small">Final reported evaluation</p></div>
  </div><div class="footer-label">Loss remains nonzero at high confidence; metrics round to 100%</div>
</section>

<section class="slide" data-note="An exact SHA-256 comparison of the source training and test folders found 33 identical files across the split. That is 0.29% of the test set, so these copies alone do not account for all correct predictions. The audit did not check perceptual or near-duplicate images. The result remains promising but needs a deduplicated, signer/session-separated evaluation.">
  <div class="top"><b>12 · VALIDITY CHECK</b><span>Perfect scores deserve an audit</span></div><h2>33 exact duplicates cross the source split.</h2>
  <div class="grid two" style="grid-template-columns:.75fr 1.25fr;align-items:center;margin-top:.4rem">
    <div class="card"><div class="eyebrow gold">SHA-256 file comparison</div><div class="hero-stat gold">33</div><div class="stat-label">identical image pairs: training ↔ test</div>
      <div class="kpis" style="grid-template-columns:1fr 1fr"><div class="kpi"><strong>0.29%</strong><span>of test images</span></div><div class="kpi"><strong>0</strong><span>within-split duplicates found</span></div></div>
    </div>
    <div><div class="card"><h3>What this means</h3><p>Some test images have byte-identical copies in the source training folder. This confirms limited leakage, though 33 pairs alone cannot explain a perfect score on 11,548 test images.</p></div>
      <div class="card" style="margin-top:.8rem"><h3>What remains unchecked</h3><p>Near-duplicates, capture-session overlap, and whether matching training-folder copies landed in the model’s training subset.</p></div>
    </div>
  </div>
  <div class="callout" style="margin-top:1rem">Re-run after removing cross-split duplicates, then evaluate on a separate capture session or signer.</div>
  <div class="footer-label">Exact byte hashes only · near-duplicate audit not performed</div>
</section>

<section class="slide" data-note="Avoid ranking all eight scores as if they came from one benchmark. Phase A and the original personal CNN run use the prior 1,050-pair collection. The augmented run evaluates 200 original pairs after expanding the source collection to 1,330. Notebook 04 uses a large source test folder with exact duplicates. Each result answers a different question.">
  <div class="top"><b>13 · CROSS-MODEL VIEW</b><span>Read the evaluation protocol with each score</span></div><h2>High scores, different evidence strength.</h2>
  <div class="grid two" style="margin-top:.45rem;align-items:stretch">
    <div class="card"><table><thead><tr><th>Model</th><th>Score</th><th>Evaluation set</th></tr></thead><tbody>
      {''.join(cross_model_rows)}
    </tbody></table></div>
    <div class="card"><div class="eyebrow">Interpretation guardrails</div>
      <ul><li>Scores come from different test splits, so they are not one leaderboard.</li><li>The SVM and original personal CNN scores use the prior 1,050-pair run.</li><li>The updated personal test split has 200 samples but no signer/session holdout.</li><li>cnn-libras has 33 exact cross-split copies; near-duplicates remain unchecked.</li></ul>
    </div>
  </div><div class="footer-label">Accuracy shown · macro-F1 is reported alongside accuracy in model-specific slides</div>
</section>

<section class="slide" data-note="A defensible next experiment should hold out complete capture sessions or signers, deduplicate before splitting, and use repeated runs. Then assess both offline metrics and live webcam behavior. This will distinguish memorization of capture conditions from robust recognition.">
  <div class="top"><b>14 · CONCLUSIONS</b><span>Next evaluation steps</span></div><h2>What we can claim now—and what to test next.</h2>
  <div class="grid two" style="margin-top:.35rem">
    <div class="card"><div class="eyebrow teal">Supported by current runs</div><ul>
      <li>The updated personal set has 1,330 pairs; 14 letters have 70 pairs and seven have 50.</li>
      <li>On the augmented 200-sample test split, multimodal scored 98.5%, one sample above image-only.</li>
      <li>The landmark-only MLP remains substantially weaker in both recorded personal runs.</li>
      <li>cnn-libras reported a perfect test score in its current split.</li>
    </ul></div>
    <div class="card"><div class="eyebrow gold">Next experiments</div><ul>
      <li>Train and evaluate the Phase A SVM against all 1,330 paired captures.</li>
      <li>Hold out a capture session or signer from all training data.</li>
      <li>Repeat evaluation across several random seeds or new sessions.</li>
      <li>Compare offline scores with a live webcam demo.</li>
    </ul></div>
  </div>
  <div class="callout" style="margin-top:1rem">The augmented run improves the reported image and fusion scores; its random test split still does not measure generalization to new sessions or signers.</div>
  <div class="footer-label">Scope: static alphabet only · J and Z are motion-based and excluded</div>
</section>

<section class="slide" data-note="The HTML deck is self-contained. The supporting reports and plots remain in the ignored local models directory. This final slide lists the exact source artifacts used to build the results summary.">
  <div class="top"><b>APPENDIX · ARTIFACTS</b><span>Reproducibility</span></div><h2>Source reports and training curves.</h2>
  <div class="grid two" style="margin-top:.45rem">
    <div class="card"><div class="eyebrow">Phase A · SVM</div><p><b>Training and evaluation:</b><br>notebooks/02_landmarks_svm.ipynb</p><p><b>Saved model:</b><br>models/svm_model.pkl</p><p><b>Recorded result:</b><br>docs/feature/landmark-svm.md</p></div>
    <div class="card"><div class="eyebrow violet">Phase C · local GPU</div><p><b>Original personal run:</b><br>models/local_gpu/personal/model_comparison.json</p><p><b>Updated augmented run:</b><br>models/local_gpu/personal-augmented/model_comparison.json<br>data/personal-augmented/augmentation_summary.json</p><p><b>cnn-libras:</b><br>models/local_gpu/cnn-libras/cnn_libras_metrics.json</p></div>
  </div>
  <p class="small" style="margin-top:1.2rem">All CNN checkpoints were trained locally on AMD Radeon RX 6750 XT with ROCm 7.15.0. Report files and model checkpoints are local, gitignored artifacts.</p>
  <div class="footer-label">Presentation generated from saved project results</div>
</section>

</div>
<div class="controls"><button id="prev" aria-label="Previous slide">←</button><span id="counter">1 / 16</span><div class="progress"><i id="bar"></i></div><button id="next" aria-label="Next slide">→</button><span>F fullscreen · N notes</span></div>
<script>
const slides=[...document.querySelectorAll('.slide')];let current=0;
function show(index){{current=Math.max(0,Math.min(slides.length-1,index));slides.forEach((s,i)=>s.classList.toggle('active',i===current));document.getElementById('counter').textContent=`${{current+1}} / ${{slides.length}}`;document.getElementById('bar').style.width=`${{100*(current+1)/slides.length}}%`;}}
function notes(){{slides[current].classList.toggle('notes-on')}}
document.getElementById('prev').onclick=()=>show(current-1);document.getElementById('next').onclick=()=>show(current+1);
document.addEventListener('keydown',e=>{{if(['ArrowRight',' ','PageDown'].includes(e.key)){{e.preventDefault();show(current+1)}}else if(['ArrowLeft','PageUp'].includes(e.key)){{e.preventDefault();show(current-1)}}else if(e.key==='Home')show(0);else if(e.key==='End')show(slides.length-1);else if(e.key.toLowerCase()==='n')notes();else if(e.key.toLowerCase()==='f')document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen?.()}});
slides.forEach(s=>{{const note=document.createElement('aside');note.className='note';note.textContent=s.dataset.note||'';s.appendChild(note)}});show(0);
</script></body></html>'''

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(html, encoding="utf-8")
print(f"Wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size:,} bytes)")
