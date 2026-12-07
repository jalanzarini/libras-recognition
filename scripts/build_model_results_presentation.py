"""Build a self-contained presentation from the newest local model reports."""

from __future__ import annotations

import io
import json
import os
from datetime import datetime
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/libras-model-results-mpl")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PERSONAL_DATA = ROOT / "data/personal-augmented"
PERSONAL_REPORTS = ROOT / "models/local_gpu/personal-augmented"
LIBRAS_REPORTS = ROOT / "models/local_gpu/cnn-libras"
SVM_MODEL = ROOT / "models/svm_model.pkl"
OUT = ROOT / "presentations/model-results.html"

personal = json.loads((PERSONAL_REPORTS / "model_comparison.json").read_text())
libras = json.loads((LIBRAS_REPORTS / "cnn_libras_metrics.json").read_text())
augmentation_summary = json.loads(
    (PERSONAL_DATA / "augmentation_summary.json").read_text()
)
manifest = pd.read_csv(PERSONAL_DATA / "augmentation_manifest.csv")
original_samples = manifest[manifest["variant"] == "original"]
class_counts = original_samples.groupby("label").size().sort_index()
class_count_distribution = class_counts.value_counts().sort_index()
split = augmentation_summary["split"]
personal_sample_total = sum(split.values())
train_augmented_count = augmentation_summary["training_images_after_augmentation"]
copies_per_image = augmentation_summary["augmentation"][
    "copies_per_training_image"
]
distribution_text = " · ".join(
    f"{class_count} letters × {sample_count} samples"
    for sample_count, class_count in class_count_distribution.items()
)
distribution_cards = "".join(
    f'<div class="kpi"><strong>{class_count}</strong>'
    f'<span>letters × {sample_count} pairs</span></div>'
    for sample_count, class_count in class_count_distribution.items()
)
latest_report_time = max(
    (PERSONAL_REPORTS / "model_comparison.json").stat().st_mtime,
    (PERSONAL_REPORTS.parent / "personal" / "model_comparison.json").stat().st_mtime,
    (LIBRAS_REPORTS / "cnn_libras_metrics.json").stat().st_mtime,
)
latest_report_date = datetime.fromtimestamp(latest_report_time).strftime("%d %b %Y")
svm_date = datetime.fromtimestamp(SVM_MODEL.stat().st_mtime).strftime("%d %b %Y")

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
    svg = buffer.getvalue()
    svg = svg[svg.index("<svg"):]
    return "\n".join(line.rstrip() for line in svg.splitlines()) + "\n"


def personal_metrics_chart() -> str:
    keys = ("image_only", "landmarks_only", "multimodal")
    labels = ("Image only", "Landmarks only", "Multimodal")
    accuracy = [personal[key]["test"]["accuracy"] * 100 for key in keys]
    macro_f1 = [personal[key]["test"]["macro_f1"] * 100 for key in keys]
    fig, ax = plt.subplots(figsize=(8.7, 3.7))
    positions = range(len(labels))
    width = 0.32
    bars_accuracy = ax.bar(
        [position - width / 2 for position in positions],
        accuracy,
        width,
        label="Accuracy",
        color=COLORS["image_only"],
    )
    bars_f1 = ax.bar(
        [position + width / 2 for position in positions],
        macro_f1,
        width,
        label="Macro-F1",
        color=COLORS["multimodal"],
    )
    ax.set_ylim(0, 108)
    ax.set_ylabel("Held-out test score (%)")
    ax.set_xticks(list(positions), labels)
    ax.grid(axis="y", color=COLORS["grid"], alpha=0.75, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncols=2, loc="upper left")
    ax.bar_label(bars_accuracy, fmt="%.1f", padding=3, color=COLORS["paper"], fontsize=9)
    ax.bar_label(bars_f1, fmt="%.1f", padding=3, color=COLORS["paper"], fontsize=9)
    fig.tight_layout()
    return as_svg(fig)


def class_distribution_chart() -> str:
    fig, ax = plt.subplots(figsize=(8.7, 3.4))
    ax.bar(class_counts.index, class_counts.values, color=COLORS["image_only"], width=0.72)
    ax.set_ylim(0, max(class_counts.values) * 1.22)
    ax.set_ylabel("Original paired captures")
    ax.set_xlabel("Letter")
    ax.grid(axis="y", color=COLORS["grid"], alpha=0.75, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return as_svg(fig)


def personal_training_chart() -> str:
    labels = {
        "image_only": "Image only",
        "landmarks_only": "Landmarks only",
        "multimodal": "Multimodal",
    }
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.7))
    for key, label in labels.items():
        history = pd.read_csv(PERSONAL_REPORTS / f"{key}_training_history.csv")
        axes[0].plot(
            history["epoch"],
            history["validation_macro_f1"],
            color=COLORS[key],
            linewidth=2.3,
            label=label,
        )
        axes[1].plot(
            history["epoch"],
            history["validation_loss"],
            color=COLORS[key],
            linewidth=2.3,
            label=label,
        )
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
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.7))
    axes[0].plot(
        history["epoch"],
        history["validation_accuracy"],
        color=COLORS["image_only"],
        linewidth=2.4,
    )
    axes[0].axvline(
        libras["best_epoch"], color=COLORS["accent"], linestyle="--", linewidth=1.5
    )
    axes[0].set(title="Validation accuracy", xlabel="Epoch", ylabel="Score", ylim=(0, 1.05))
    axes[1].plot(
        history["epoch"],
        history["train_loss"],
        color=COLORS["multimodal"],
        linewidth=2.2,
        label="Train",
    )
    axes[1].plot(
        history["epoch"],
        history["validation_loss"],
        color=COLORS["landmarks_only"],
        linewidth=2.2,
        label="Validation",
    )
    axes[1].axvline(
        libras["best_epoch"], color=COLORS["accent"], linestyle="--", linewidth=1.5
    )
    axes[1].set(title="Training and validation loss", xlabel="Epoch", ylabel="Cross-entropy")
    for ax in axes:
        ax.grid(color=COLORS["grid"], alpha=0.75, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].legend(frameon=False)
    fig.tight_layout()
    return as_svg(fig)


def support_count(metrics: dict) -> int:
    return sum(map(sum, metrics["confusion_matrix"]))


def correct_count(metrics: dict) -> int:
    matrix = metrics["confusion_matrix"]
    return sum(matrix[index][index] for index in range(len(matrix)))


def percent(value: float) -> str:
    return f"{value * 100:.2f}%"


personal_chart = personal_metrics_chart()
personal_curves = personal_training_chart()
personal_rows = []
for key, label, model_name in (
    ("image_only", "Image only", "EfficientNet-B0"),
    ("landmarks_only", "Landmarks only", "MLP on 63 features"),
    ("multimodal", "Multimodal", "EfficientNet-B0 + MLP"),
):
    metrics = personal[key]["test"]
    support = support_count(metrics)
    personal_rows.append(
        f'<tr><td><span class="dot {key}"></span>{label}</td><td>{model_name}</td>'
        f'<td>{correct_count(metrics)}/{support}</td>'
        f'<td>{percent(metrics["accuracy"])}</td><td>{percent(metrics["macro_f1"])}</td>'
        f'<td>{personal[key]["training_history"]["best_epoch"]}</td></tr>'
    )
libras_curves = libras_training_chart()
libras_test = libras["test"]
report_date = latest_report_date

html = f'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>LIBRAS Recognition — Latest Local Model Results</title>
<style>
:root{{--bg:#080f1b;--line:#2a3a50;--ink:#f4f7fb;--muted:#a9b8cb;--teal:#4bd6c4;--coral:#ff8d72;--violet:#a995ff;--gold:#f4c56a}}
*{{box-sizing:border-box}}html,body{{margin:0;width:100%;height:100%;background:var(--bg);color:var(--ink);font-family:Inter,Aptos,system-ui,-apple-system,Segoe UI,sans-serif}}
body{{overflow:hidden}}.shell{{width:100vw;height:100vh;display:grid;place-items:center;background:radial-gradient(ellipse at 15% 8%,#172b3d 0,transparent 42%),var(--bg)}}
.slide{{display:none;position:relative;width:min(100vw,177.7778vh);height:min(100vh,56.25vw);overflow:hidden;padding:5.2% 6.1% 6.5%;background:linear-gradient(145deg,rgba(20,34,52,.96),rgba(8,15,27,.98))}}
.slide.active{{display:flex;flex-direction:column}}.slide:after{{content:"";position:absolute;inset:auto -8% -38% 58%;height:64%;background:radial-gradient(ellipse,rgba(75,214,196,.08),transparent 67%);pointer-events:none}}
.top{{display:flex;justify-content:space-between;align-items:center;color:var(--muted);font-size:clamp(10px,.9vw,14px);letter-spacing:.17em;text-transform:uppercase;margin-bottom:3.4%}}.top b{{color:var(--teal);font-weight:650}}
h1,h2,h3,p{{margin-top:0}}h1{{font-size:clamp(32px,4.1vw,62px);line-height:1.04;letter-spacing:-.045em;margin-bottom:1.3rem;max-width:920px}}h2{{font-size:clamp(24px,2.8vw,42px);letter-spacing:-.035em;line-height:1.08;margin-bottom:1rem}}h3{{font-size:clamp(16px,1.45vw,22px);margin-bottom:.65rem}}
p,li{{font-size:clamp(13px,1.15vw,18px);line-height:1.48;color:var(--muted)}}.lead{{font-size:clamp(16px,1.5vw,23px);max-width:760px}}.eyebrow{{color:var(--teal);font-size:clamp(11px,.95vw,15px);letter-spacing:.16em;text-transform:uppercase;font-weight:700;margin-bottom:1rem}}
.grid{{display:grid;gap:1rem}}.two{{grid-template-columns:1fr 1fr}}.three{{grid-template-columns:repeat(3,1fr)}}.card{{background:linear-gradient(150deg,rgba(24,39,59,.93),rgba(15,26,41,.92));border:1px solid rgba(154,177,204,.17);border-radius:17px;padding:1.2rem 1.35rem;min-width:0}}.card p:last-child{{margin-bottom:0}}.small{{font-size:clamp(11px,.9vw,14px)}}
.teal{{color:var(--teal)}}.coral{{color:var(--coral)}}.violet{{color:var(--violet)}}.gold{{color:var(--gold)}}.chips{{display:flex;gap:.55rem;flex-wrap:wrap;margin:1rem 0 1.4rem}}.chip{{border:1px solid var(--line);border-radius:999px;padding:.45rem .72rem;color:#dce7f4;font-size:clamp(10px,.82vw,13px);background:rgba(255,255,255,.035)}}
.hero-stat{{font-size:clamp(48px,7vw,104px);font-weight:760;letter-spacing:-.07em;line-height:.98}}.stat-label{{text-transform:uppercase;letter-spacing:.15em;color:var(--muted);font-size:clamp(10px,.9vw,14px);margin-top:.55rem}}.kpis{{display:grid;grid-template-columns:repeat(3,1fr);gap:.75rem;margin-top:1.1rem}}.kpi{{padding:.85rem .95rem;border-left:2px solid var(--teal);background:rgba(255,255,255,.035);border-radius:0 12px 12px 0}}.kpi strong{{display:block;font-size:clamp(20px,2.5vw,37px);letter-spacing:-.04em}}.kpi span{{color:var(--muted);font-size:clamp(10px,.85vw,13px)}}
.chart{{width:100%;min-height:220px}}.chart svg{{width:100%;height:auto;max-height:400px;overflow:visible}}.chart-card{{padding:.55rem .8rem .25rem;background:rgba(255,255,255,.02);border:1px solid rgba(154,177,204,.12);border-radius:16px}}
table{{width:100%;border-collapse:collapse;font-size:clamp(10px,.9vw,14px);margin-top:.5rem}}th{{text-align:left;color:var(--muted);font-size:.78em;text-transform:uppercase;letter-spacing:.08em;padding:.7rem .45rem;border-bottom:1px solid var(--line)}}td{{padding:.85rem .45rem;border-bottom:1px solid rgba(154,177,204,.12)}}tbody tr:last-child td{{border-bottom:0}}.dot{{width:.65rem;height:.65rem;border-radius:50%;display:inline-block;margin-right:.5rem}}.dot.image_only{{background:var(--teal)}}.dot.landmarks_only{{background:var(--coral)}}.dot.multimodal{{background:var(--violet)}}
.callout{{border-left:3px solid var(--gold);padding:.75rem 1rem;background:rgba(244,197,106,.07);border-radius:0 12px 12px 0;color:#e9edf3;font-size:clamp(12px,1vw,15px);line-height:1.45}}.footer-label{{position:absolute;bottom:3.4%;left:6.1%;color:#778ba4;font-size:clamp(9px,.72vw,11px);letter-spacing:.1em;text-transform:uppercase}}
.cover-content{{position:relative;z-index:2;margin-top:8%}}.cover h1{{max-width:850px}}.cover .glow{{position:absolute;right:7%;top:19%;width:31%;height:54%;border-radius:50%;background:radial-gradient(circle,rgba(75,214,196,.22),rgba(169,149,255,.11) 42%,transparent 71%);filter:blur(12px)}}.cover .cover-mark{{position:absolute;right:14%;top:28%;width:18%;height:36%;border:1px solid rgba(75,214,196,.35);border-radius:45% 45% 40% 40%;transform:rotate(-8deg)}}
.cover .cover-mark:before,.cover .cover-mark:after{{content:"";position:absolute;background:var(--teal);opacity:.75;border-radius:100px}}.cover .cover-mark:before{{width:3px;height:75%;left:34%;top:9%;transform:rotate(18deg);box-shadow:24px -13px 0 rgba(75,214,196,.7),48px -5px 0 rgba(75,214,196,.62),70px 15px 0 rgba(75,214,196,.54)}}.cover .cover-mark:after{{width:71%;height:3px;top:53%;left:12%;transform:rotate(-8deg);box-shadow:0 24px 0 rgba(75,214,196,.55)}}.tagline{{font-size:clamp(13px,1.2vw,18px);letter-spacing:.11em;color:#d5e1ed;text-transform:uppercase}}
.note{{display:none;position:absolute;z-index:4;left:6%;right:6%;bottom:7.8%;padding:.85rem 1rem;background:#f4f7fb;color:#1b2738;border-radius:10px;font-size:clamp(11px,.85vw,13px);line-height:1.4;box-shadow:0 8px 30px #0008}}.notes-on .note{{display:block}}
.controls{{position:fixed;z-index:20;left:50%;bottom:14px;transform:translateX(-50%);display:flex;align-items:center;gap:12px;color:#b2c1d4;background:rgba(8,15,27,.84);border:1px solid #26364a;border-radius:999px;padding:7px 12px;backdrop-filter:blur(12px);font-size:12px}}button{{background:transparent;border:0;color:inherit;cursor:pointer;font:inherit;padding:4px 7px}}button:hover{{color:white}}.progress{{width:92px;height:3px;background:#324358;border-radius:9px;overflow:hidden}}.progress i{{display:block;height:100%;width:0;background:var(--teal)}}
@media(max-width:700px){{.slide{{padding:6% 5% 10%}}.card{{padding:.8rem}}.kpis{{gap:.4rem}}}}
</style>
</head><body><div class="shell" id="shell">

<section class="slide cover active" data-note="Focus on the newest saved local runs. The SVM result remains an older baseline because no evaluation report exists for the current 1,330-pair set.">
  <div class="glow"></div><div class="cover-mark"></div><div class="top"><b>LIBRAS RECOGNITION</b><span>LOCAL MODEL REVIEW · {report_date}</span></div>
  <div class="cover-content"><div class="eyebrow">Latest locally trained models</div><h1>Personal signs, pixels, landmarks, and fusion.</h1>
  <p class="lead">Results from the newest saved AMD ROCm runs: three models trained on augmented personal captures, plus the cnn-libras image model.</p>
  <div class="chips"><span class="chip">1,330 paired personal captures</span><span class="chip">4 latest checkpoints</span><span class="chip">AMD RX 6750 XT · ROCm 7.15.0</span></div>
  <div class="tagline">Static LIBRAS alphabet · 21 classes</div></div><div class="footer-label">J and Z require motion and remain out of scope</div>
</section>

<section class="slide" data-note="The newest local paired-data reports are from November 30, 2026. They compare image-only EfficientNet-B0, landmark-only MLP, and fused EfficientNet-B0 plus MLP on the same augmented-data split. The cnn-libras report is also local and image-only. The older Phase A SVM was not retrained on the latest personal captures.">
  <div class="top"><b>01 · LATEST LOCAL RUNS</b><span>Saved checkpoints and reports</span></div><h2>Two current experiments. Four local checkpoints.</h2>
  <div class="grid two" style="margin-top:.45rem">
    <div class="card"><div class="eyebrow teal">Personal · augmented pairs</div><h3>Three input approaches</h3>
      <ul><li>Image-only EfficientNet-B0</li><li>Landmark-only MLP</li><li>Multimodal image + landmark model</li></ul>
      <p class="small">Best epochs: {personal['image_only']['training_history']['best_epoch']} · {personal['landmarks_only']['training_history']['best_epoch']} · {personal['multimodal']['training_history']['best_epoch']}</p>
      <p class="small">Report: models/local_gpu/personal-augmented/model_comparison.json</p>
    </div>
    <div class="card"><div class="eyebrow gold">cnn-libras · image-only</div><h3>EfficientNet-B0</h3>
      <p>Pretrained image classifier trained from the Kaggle dataset splits.</p>
      <p class="small">Best epoch: {libras['best_epoch']} · report: models/local_gpu/cnn-libras/cnn_libras_metrics.json</p>
      <p class="small">Device: AMD Radeon RX 6750 XT · {libras['backend']}</p>
    </div>
  </div>
  <div class="callout" style="margin-top:1rem">Newest saved local report date: <b>{report_date}</b>. Checkpoints: efficientnet_b0_image_only_augmented_local_gpu.pt · landmark_mlp_only_augmented_local_gpu.pt · multimodal_cnn_augmented_local_gpu.pt · efficientnet_b0_cnn_libras_local_gpu.pt.</div>
  <div class="footer-label">Older personal CNN reports and Colab checkpoints excluded from this latest-run focus</div>
</section>

<section class="slide" data-note="The paired dataset has 1,330 originals across 21 classes. Counts are uneven: seven classes have 50 captures, fourteen have 70. The stratified split is 931 train, 199 validation, and 200 test originals. Three photometric copies are added only to each training image, giving 3,724 training images. Landmark sidecars remain unchanged; horizontal flip is applied online with matching landmark reflection.">
  <div class="top"><b>02 · PERSONAL DATA</b><span>Paired captures · augmentation split</span></div><h2>More captures; class counts range from 50 to 70.</h2>
  <div class="grid two" style="grid-template-columns:1.1fr .9fr;align-items:center">
    <div class="chart-card"><div class="chart">{class_distribution_chart()}</div></div>
    <div class="card"><div class="eyebrow">Original image + landmark pairs</div><div class="hero-stat teal">{personal_sample_total:,}</div><div class="stat-label">captures · {len(class_counts)} letters</div>
      <div class="kpis" style="grid-template-columns:repeat({max(len(class_count_distribution), 1)},1fr)">{distribution_cards}</div>
      <div class="eyebrow violet" style="margin-top:1.2rem">Split before augmentation</div>
      <div class="kpis"><div class="kpi"><strong>{split['train_originals']:,}</strong><span>Train originals</span></div><div class="kpi"><strong>{split['validation']:,}</strong><span>Validation</span></div><div class="kpi"><strong>{split['test']:,}</strong><span>Test</span></div></div>
      <p class="small" style="margin-top:.8rem">Train grows to {train_augmented_count:,} images with {copies_per_image} photometric variants per training capture. Validation and test stay original-only.</p>
    </div>
  </div><div class="footer-label">No geometric transforms · test split contains 200 original captures</div>
</section>

<section class="slide" data-note="All three latest personal models use the same 200 original test captures. The multimodal model gets 197 correct and image-only gets 196, only one sample apart. Landmark-only gets 41 correct and much lower macro-F1. These scores come from a random stratified capture split, not an independent signer or session holdout.">
  <div class="top"><b>03 · PERSONAL MODEL RESULTS</b><span>Latest augmented run · test n={support_count(personal['image_only']['test'])}</span></div><h2>Fusion leads by one sample on this split.</h2>
  <div class="grid two" style="grid-template-columns:1.1fr .9fr;align-items:center;gap:1.2rem">
    <div class="chart-card"><div class="chart">{personal_chart}</div></div>
    <div class="card"><div class="eyebrow">Held-out original captures</div><table><thead><tr><th>Approach</th><th>Model</th><th>Correct</th><th>Accuracy</th><th>Macro-F1</th><th>Best epoch</th></tr></thead><tbody>{''.join(personal_rows)}</tbody></table>
      <div class="callout" style="margin-top:1rem">Multimodal: 197/200. Image-only: 196/200. Difference: <b>one sample</b>.</div>
    </div>
  </div><div class="footer-label">Shared test split · checkpoint selected by validation macro-F1</div>
</section>

<section class="slide" data-note="Curves are from the newest augmented personal reports. Validation metrics select each checkpoint. The test set is evaluated after selection and contains original samples only. Strong random-split scores do not establish performance across recording sessions or signers.">
  <div class="top"><b>04 · PERSONAL TRAINING</b><span>Validation curves · newest run</span></div><h2>Checkpoint selection follows validation behavior.</h2>
  <div class="chart-card"><div class="chart">{personal_curves}</div></div>
  <div class="grid three" style="margin-top:.9rem">
    <div class="card"><div class="eyebrow teal">Image-only</div><h3>Epoch {personal['image_only']['training_history']['best_epoch']}</h3><p class="small">EfficientNet-B0 · 98.00% test accuracy</p></div>
    <div class="card"><div class="eyebrow coral">Landmarks-only</div><h3>Epoch {personal['landmarks_only']['training_history']['best_epoch']}</h3><p class="small">MLP · 20.50% test accuracy</p></div>
    <div class="card"><div class="eyebrow violet">Multimodal</div><h3>Epoch {personal['multimodal']['training_history']['best_epoch']}</h3><p class="small">EfficientNet-B0 + MLP · 98.50% test accuracy</p></div>
  </div><div class="footer-label">Validation macro-F1 and loss · AMD ROCm local training</div>
</section>

<section class="slide" data-note="The local cnn-libras report records a 29,506-image training split, 5,208-image validation split, and 11,548-image source test split. The selected checkpoint is epoch 21. Validation and test accuracy and macro-F1 are 100% in this report. An exact-hash audit found 33 identical image pairs across the source training and test folders; near-duplicates and signer/session overlap were not audited.">
  <div class="top"><b>05 · CNN-LIBRAS MODEL</b><span>Latest local image-only run</span></div><h2>Perfect reported score; dataset checks still matter.</h2>
  <div class="grid two" style="grid-template-columns:.9fr 1.1fr;align-items:center">
    <div class="card"><div class="eyebrow gold">Image-only EfficientNet-B0</div>
      <div class="kpis" style="grid-template-columns:1fr 1fr"><div class="kpi"><strong>{libras['train_samples']:,}</strong><span>Train</span></div><div class="kpi"><strong>{libras['validation_samples']:,}</strong><span>Validation</span></div><div class="kpi"><strong>{libras['test_samples']:,}</strong><span>Test</span></div><div class="kpi"><strong>{libras['best_epoch']}</strong><span>Best epoch</span></div></div>
      <p style="margin-top:1rem">Checkpoint: <b>efficientnet_b0_cnn_libras_local_gpu.pt</b></p>
      <p class="small">AMD Radeon RX 6750 XT · {libras['backend']}</p>
    </div>
    <div class="card" style="text-align:center;padding:1.7rem"><div class="eyebrow">Reported test metrics</div><div class="hero-stat teal">{percent(libras_test['accuracy'])}</div><div class="stat-label">Accuracy · macro-F1 {percent(libras_test['macro_f1'])}</div>
      <div class="kpis" style="grid-template-columns:1fr 1fr"><div class="kpi"><strong>{libras['test_samples']:,}</strong><span>Test images</span></div><div class="kpi"><strong>{percent(libras['validation']['accuracy'])}</strong><span>Validation accuracy</span></div></div>
    </div>
  </div>
  <div class="callout" style="margin-top:1rem">Exact-hash audit found 33 train/test image duplicates (0.29% of test). Near-duplicates and capture-session overlap remain unchecked.</div>
  <div class="footer-label">Source report: models/local_gpu/cnn-libras/cnn_libras_metrics.json</div>
</section>

<section class="slide" data-note="The validation accuracy reaches 100% early, and loss remains very low. The dashed line marks epoch 21, the saved best checkpoint. The unusually clean reported result requires a deduplicated test split and independent capture-session evaluation before claiming generalization.">
  <div class="top"><b>06 · CNN-LIBRAS TRAINING</b><span>Validation and train curves</span></div><h2>Validation reached 100% early in training.</h2>
  <div class="chart-card"><div class="chart">{libras_curves}</div></div>
  <div class="grid three" style="margin-top:.9rem">
    <div class="card"><div class="eyebrow teal">Train</div><h3>{libras['train_samples']:,} images</h3><p class="small">Weight updates</p></div>
    <div class="card"><div class="eyebrow gold">Validation</div><h3>{libras['validation_samples']:,} images</h3><p class="small">Checkpoint selection</p></div>
    <div class="card"><div class="eyebrow violet">Test</div><h3>{libras['test_samples']:,} images</h3><p class="small">Final saved report</p></div>
  </div><div class="footer-label">Dashed line marks selected epoch {libras['best_epoch']}</div>
</section>

<section class="slide" data-note="The latest SVM artifact is older than the CNN checkpoints. Its documented 96.67% holdout accuracy and 0.9666 macro-F1 came from a 1,050-sample run; it has not been evaluated on the current 1,330-pair dataset. The latest personal neural scores use a random stratified split, not a signer/session holdout. The cnn-libras score has exact cross-split duplicates and needs a clean deduplicated evaluation.">
  <div class="top"><b>07 · READ THE RESULTS</b><span>Scope, limits, and next run</span></div><h2>Latest local scores are promising, not a live-use guarantee.</h2>
  <div class="grid three" style="margin-top:.35rem">
    <div class="card"><div class="eyebrow gold">Older SVM baseline</div><h3>96.67% holdout accuracy</h3><p>Recorded on 1,050 pairs; model artifact dated {svm_date}. No Phase A evaluation exists yet for the current 1,330 pairs.</p></div>
    <div class="card"><div class="eyebrow teal">Personal CNN split</div><h3>200 original test captures</h3><p>Random stratified split. No full session or signer was held out; classes have 50–70 captures.</p></div>
    <div class="card"><div class="eyebrow violet">cnn-libras split</div><h3>33 exact duplicates</h3><p>Train/test hash matches found. Near-duplicates and capture overlap remain unchecked.</p></div>
  </div>
  <div class="callout" style="margin-top:1rem">Next: retrain and evaluate the SVM on current captures; deduplicate cnn-libras before splitting; test all models on a separate recording session and live webcam.</div>
  <div class="footer-label">Reports and checkpoints are local artifacts under models/</div>
</section>

</div>
<div class="controls"><button id="prev" aria-label="Previous slide">←</button><span id="counter">1 / 8</span><div class="progress"><i id="bar"></i></div><button id="next" aria-label="Next slide">→</button><span>F fullscreen · N notes</span></div>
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
