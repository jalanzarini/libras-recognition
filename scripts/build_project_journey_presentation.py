"""Create a concise, editable 10-minute project overview as a PowerPoint file."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "presentations" / "project-journey-10min.pptx"
EMU_PER_INCH = 914400
SLIDE_W = 13.333333
SLIDE_H = 7.5

NAVY = "0B1422"
PANEL = "152438"
PANEL_LIGHT = "1C3048"
INK = "F4F7FB"
MUTED = "AAB9CC"
TEAL = "4BD6C4"
CORAL = "FF8D72"
VIOLET = "A995FF"
GOLD = "F4C56A"
LINE = "31465E"

LETTERS = ("image_only", "landmarks_only", "multimodal")
LABELS = {
    "image_only": ("Somente imagem", "EfficientNet-B0", TEAL),
    "landmarks_only": ("Somente pontos", "Rede de pontos da mão", CORAL),
    "multimodal": ("Imagem + pontos", "Modelo multimodal", VIOLET),
}

PERSONAL_REPORT = ROOT / "models" / "local_gpu" / "personal" / "model_comparison.json"
AUGMENTED_REPORT = ROOT / "models" / "local_gpu" / "personal-augmented" / "model_comparison.json"
CNN_LIBRAS_REPORT = ROOT / "models" / "local_gpu" / "cnn-libras" / "cnn_libras_metrics.json"
AUGMENTATION_SUMMARY = ROOT / "data" / "personal-augmented" / "augmentation_summary.json"

personal = json.loads(PERSONAL_REPORT.read_text())
augmented = json.loads(AUGMENTED_REPORT.read_text())
cnn_libras = json.loads(CNN_LIBRAS_REPORT.read_text())
augmentation = json.loads(AUGMENTATION_SUMMARY.read_text())


def emu(inches: float) -> int:
    return round(inches * EMU_PER_INCH)


def metrics_for(report: dict, key: str) -> dict:
    return report[key]["test"]


def score_line(metrics: dict) -> tuple[str, str]:
    matrix = metrics["confusion_matrix"]
    correct = sum(matrix[index][index] for index in range(len(matrix)))
    total = sum(map(sum, matrix))
    return f"{correct}/{total}", f"{metrics['accuracy'] * 100:.2f}%"


def pt_percent(value: float) -> str:
    return f"{value:.2f}%".replace(".", ",")


class Slide:
    def __init__(self, number: int, section: str, title: str, minutes: str):
        self.number = number
        self.parts: list[str] = []
        self.shape_id = 2
        self.parts.append(self.rect(0, 0, SLIDE_W, SLIDE_H, NAVY, "rect"))
        self.parts.append(self.rect(0, 0, SLIDE_W, 0.11, TEAL, "rect"))
        self.add_text(
            0.58, 0.28, 8.8, 0.24,
            f"RECONHECIMENTO DE LIBRAS   /   JORNADA DO PROJETO   /   {number:02d}",
            10, TEAL, bold=True,
        )
        self.add_text(10.95, 0.28, 1.8, 0.24, minutes, 10, MUTED, align="r")
        self.add_text(0.58, 0.66, 12.2, 0.58, title, 27, INK, bold=True)
        self.add_text(0.58, 1.30, 12.1, 0.26, section, 12, MUTED)
        self.add_text(0.58, 7.18, 9.4, 0.18, "VISÃO GERAL DO PROJETO · 10 MINUTOS", 8, MUTED)
        self.add_text(11.95, 7.18, 0.8, 0.18, f"{number} / 7", 8, MUTED, align="r")

    def _next_id(self) -> int:
        value = self.shape_id
        self.shape_id += 1
        return value

    def rect(
        self,
        x: float,
        y: float,
        width: float,
        height: float,
        fill: str,
        geometry: str = "roundRect",
        radius: int = 12000,
    ) -> str:
        shape_id = self._next_id()
        adjust = f'<a:avLst><a:gd name="adj" fmla="val {radius}"/></a:avLst>' if geometry == "roundRect" else "<a:avLst/>"
        return (
            f'<p:sp><p:nvSpPr><p:cNvPr id="{shape_id}" name="Shape {shape_id}"/>'
            f'<p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr>'
            f'<a:xfrm><a:off x="{emu(x)}" y="{emu(y)}"/>'
            f'<a:ext cx="{emu(width)}" cy="{emu(height)}"/></a:xfrm>'
            f'<a:prstGeom prst="{geometry}">{adjust}</a:prstGeom>'
            f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>'
            f'<a:ln><a:noFill/></a:ln></p:spPr></p:sp>'
        )

    def add_text(
        self,
        x: float,
        y: float,
        width: float,
        height: float,
        text: str,
        size: int,
        color: str = INK,
        *,
        bold: bool = False,
        align: str = "l",
        valign: str = "ctr",
        margin: float = 0.02,
    ) -> None:
        shape_id = self._next_id()
        paragraphs = []
        for line in text.split("\n"):
            paragraphs.append(
                f'<a:p><a:pPr algn="{align}" marL="0" indent="0"><a:buNone/></a:pPr>'
                f'<a:r><a:rPr lang="pt-BR" sz="{size * 100}" b="{1 if bold else 0}" dirty="0">'
                f'<a:solidFill><a:srgbClr val="{color}"/></a:solidFill>'
                f'<a:latin typeface="Aptos"/></a:rPr><a:t xml:space="preserve">{escape(line)}</a:t></a:r>'
                f'<a:endParaRPr lang="pt-BR" sz="{size * 100}"/></a:p>'
            )
        self.parts.append(
            f'<p:sp><p:nvSpPr><p:cNvPr id="{shape_id}" name="Text {shape_id}"/>'
            f'<p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr><p:spPr>'
            f'<a:xfrm><a:off x="{emu(x)}" y="{emu(y)}"/>'
            f'<a:ext cx="{emu(width)}" cy="{emu(height)}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/>'
            f'<a:ln><a:noFill/></a:ln></p:spPr><p:txBody>'
            f'<a:bodyPr wrap="square" anchor="{valign}" lIns="{emu(margin)}" '
            f'rIns="{emu(margin)}" tIns="{emu(margin)}" bIns="{emu(margin)}"/>'
            f'<a:lstStyle/>{"".join(paragraphs)}</p:txBody></p:sp>'
        )

    def card(
        self,
        x: float,
        y: float,
        width: float,
        height: float,
        heading: str,
        body: str,
        accent: str = TEAL,
        *,
        body_size: int = 16,
    ) -> None:
        self.parts.append(self.rect(x, y, width, height, PANEL))
        self.parts.append(self.rect(x, y, 0.07, height, accent, "rect"))
        self.add_text(x + 0.22, y + 0.15, width - 0.42, 0.36, heading, 16, accent, bold=True)
        self.add_text(
            x + 0.22,
            y + 0.58,
            width - 0.42,
            height - 0.72,
            body,
            body_size,
            INK,
            valign="t",
            margin=0.03,
        )

    def metric_bar(
        self,
        x: float,
        y: float,
        width: float,
        label: str,
        value: float,
        color: str,
    ) -> None:
        """Add a compact, editable 0–100% metric bar."""
        label_width = 1.12
        value_width = 0.78
        track_x = x + label_width
        track_width = width - label_width - value_width - 0.12
        self.add_text(x, y - 0.03, label_width - 0.06, 0.31, label, 11, MUTED)
        self.parts.append(self.rect(track_x, y + 0.04, track_width, 0.17, PANEL_LIGHT))
        fill_width = track_width * max(0.0, min(100.0, value)) / 100.0
        if fill_width > 0:
            self.parts.append(self.rect(track_x, y + 0.04, fill_width, 0.17, color))
        self.add_text(
            track_x + track_width + 0.08,
            y - 0.03,
            value_width,
            0.31,
            pt_percent(value),
            11,
            INK,
            bold=True,
            align="r",
        )

    def xml(self) -> str:
        shapes = "".join(self.parts)
        return f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
<p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>{shapes}</p:spTree></p:cSld>
<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>'''


def slide_root_group() -> str:
    return (
        '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/>'
        '<a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
    )


def make_slide(number: int, section: str, title: str, minutes: str) -> Slide:
    return Slide(number, section, title, minutes)


slides: list[Slide] = []

# 1 · Introdução (0:45)
cover = Slide.__new__(Slide)
cover.number = 1
cover.parts = []
cover.shape_id = 2
cover.parts.append(cover.rect(0, 0, SLIDE_W, SLIDE_H, NAVY, "rect"))
cover.parts.append(cover.rect(0, 0, 0.16, SLIDE_H, TEAL, "rect"))
cover.parts.append(cover.rect(8.75, 0.9, 3.8, 5.7, PANEL, "roundRect", 10000))
cover.parts.append(cover.rect(9.12, 1.3, 3.05, 2.55, PANEL_LIGHT, "roundRect", 9000))
cover.add_text(0.85, 0.72, 7.5, 0.35, "RECONHECIMENTO DE LIBRAS", 14, TEAL, bold=True)
cover.add_text(0.85, 1.55, 7.55, 1.28, "Do gesto da mão\nà previsão da letra", 34, INK, bold=True, valign="t")
cover.add_text(0.88, 3.15, 7.2, 0.7, "Uma jornada de coleta de dados, experimentos\ncom modelos e aprendizados.", 19, MUTED, valign="t")
cover.add_text(0.9, 4.55, 7.2, 0.35, "VISÃO GERAL EM 10 MINUTOS  ·  INTRODUÇÃO 0:45  ·  7 SLIDES", 12, GOLD, bold=True)
cover.add_text(9.28, 1.52, 2.7, 0.35, "A IDEIA", 12, GOLD, bold=True, align="ctr")
cover.add_text(9.32, 2.08, 2.65, 1.28, "Mostre um sinal\nestático de LIBRAS.\nO sistema prevê a letra.", 20, INK, bold=True, align="ctr", valign="ctr")
cover.parts.append(cover.rect(9.45, 4.3, 0.62, 0.62, TEAL, "ellipse"))
cover.parts.append(cover.rect(10.45, 4.3, 0.62, 0.62, VIOLET, "ellipse"))
cover.parts.append(cover.rect(11.45, 4.3, 0.62, 0.62, GOLD, "ellipse"))
cover.add_text(9.25, 5.12, 3.0, 0.62, "Coletar  ·  Treinar  ·  Comparar", 12, MUTED, align="ctr")
cover.add_text(0.88, 6.98, 7.5, 0.22, "Resultados das execuções locais de treinamento mais recentes", 9, MUTED)
slides.append(cover)

# 2 · Visão geral da jornada (1:00)
s = make_slide(2, "Como o projeto evoluiu de um protótipo com webcam à comparação de modelos", "Uma sequência de pequenos experimentos", "1:00")
journey = [
    ("01", "Coletar", "Gravar recortes da mão\ne pontos correspondentes", TEAL),
    ("02", "Criar uma base", "Usar a forma da mão\ncom um SVM", GOLD),
    ("03", "Testar redes", "Treinar modelos com\nimagens e pontos", VIOLET),
    ("04", "Comparar", "Medir previsões de letras\nem exemplos separados", CORAL),
]
for index, (number, heading, body, color) in enumerate(journey):
    x = 0.7 + index * 3.15
    s.parts.append(s.rect(x, 2.25, 2.72, 2.4, PANEL))
    s.parts.append(s.rect(x, 2.25, 2.72, 0.08, color, "rect"))
    s.add_text(x + 0.2, 2.58, 0.55, 0.35, number, 15, color, bold=True)
    s.add_text(x + 0.2, 3.06, 2.3, 0.38, heading, 20, INK, bold=True)
    s.add_text(x + 0.2, 3.62, 2.3, 0.74, body, 15, MUTED, valign="t")
    if index < len(journey) - 1:
        s.add_text(x + 2.76, 3.2, 0.32, 0.35, "→", 19, GOLD, bold=True, align="ctr")
s.add_text(0.9, 5.35, 11.5, 0.55, "Objetivo: reconhecer 21 letras estáticas de LIBRAS usando a mão diante da câmera.", 20, INK, bold=True, align="ctr")
slides.append(s)

# 3 · Fase SVM (1:45)
s = make_slide(3, "Fase A · primeira base funcional de reconhecimento", "Começar pela forma da mão", "1:45")
s.card(0.72, 2.0, 5.25, 3.45, "A abordagem", "Imagem da câmera\n↓\nPontos da mão detectados pelo MediaPipe\n↓\nO SVM prevê a letra", TEAL, body_size=18)
s.parts.append(s.rect(6.35, 2.0, 6.18, 3.45, PANEL, "roundRect"))
s.add_text(6.75, 2.32, 5.35, 0.35, "RESULTADO DA BASE PESSOAL ANTERIOR", 11, GOLD, bold=True)
s.add_text(6.7, 2.78, 5.45, 0.86, "96,67%", 43, TEAL, bold=True)
s.add_text(6.78, 3.68, 5.2, 0.37, "Acurácia em 210 exemplos de teste", 16, INK)
s.add_text(6.78, 4.08, 5.2, 0.3, "1.050 amostras no conjunto", 12, MUTED)
s.metric_bar(6.78, 4.48, 5.28, "Acurácia", 96.67, TEAL)
s.metric_bar(6.78, 4.91, 5.28, "F1 macro", 96.66, VIOLET)
s.add_text(0.82, 5.82, 11.7, 0.68, "Um primeiro marco útil. A pontuação vem de uma execução anterior com 1.050 amostras; o SVM ainda não foi reavaliado nas 1.330 capturas atuais.", 15, INK, valign="ctr")
slides.append(s)

# 4 · CNN-LIBRAS (1:30)
s = make_slide(4, "Fase C · treinar um modelo visual com uma base pública maior", "CNN-LIBRAS: resultado alto, leitura cuidadosa", "1:30")
s.add_text(0.85, 2.02, 5.5, 0.58, "O modelo aprende apenas com os pixels dos recortes da mão.", 21, INK, bold=True)
s.add_text(0.88, 2.78, 5.4, 0.55, "A CNN-LIBRAS reúne 21 classes de letras e muitas imagens.", 16, MUTED, valign="t")
for i, (value, label) in enumerate((("29.506", "imagens de treino"), ("5.208", "imagens de validação"), ("11.548", "imagens de teste"))):
    x = 0.78 + i * 1.78
    s.parts.append(s.rect(x, 4.15, 1.62, 1.0, PANEL_LIGHT))
    s.add_text(x + 0.08, 4.28, 1.45, 0.34, value, 17, INK, bold=True, align="ctr")
    s.add_text(x + 0.08, 4.69, 1.45, 0.24, label, 9, MUTED, align="ctr")
s.parts.append(s.rect(6.55, 2.05, 5.85, 3.42, PANEL))
s.add_text(6.95, 2.4, 5.0, 0.32, "RESULTADO REPORTADO NO TESTE", 11, GOLD, bold=True, align="ctr")
s.add_text(6.9, 2.92, 5.1, 0.95, "100%", 48, TEAL, bold=True, align="ctr")
s.add_text(6.9, 3.88, 5.1, 0.35, "Época com melhor resultado: 21", 12, MUTED, align="ctr")
s.metric_bar(6.92, 4.38, 5.0, "Acurácia", 100.0, TEAL)
s.metric_bar(6.92, 4.82, 5.0, "F1 macro", 100.0, VIOLET)
s.add_text(0.82, 5.83, 11.7, 0.65, "Uma revisão por hash encontrou 33 imagens duplicadas entre treino e teste. Remova duplicatas e avalie novamente antes de interpretar 100% como desempenho geral.", 14, INK, valign="ctr")
slides.append(s)

# 5 · Crescimento da base pessoal (1:30)
s = make_slide(5, "Gravações pessoais · recortes da mão pareados com pontos", "Mais exemplos e aumento de dados controlado", "1:30")
timeline = ((0.95, "1.050", "pares iniciais", TEAL), (4.95, "+280", "novas capturas", GOLD), (8.95, "1.330", "pares atuais", VIOLET))
for x, value, label, color in timeline:
    s.parts.append(s.rect(x, 2.05, 3.05, 1.25, PANEL))
    s.parts.append(s.rect(x, 2.05, 0.08, 1.25, color, "rect"))
    s.add_text(x + 0.23, 2.19, 2.58, 0.54, value, 27, color, bold=True)
    s.add_text(x + 0.25, 2.76, 2.5, 0.3, label, 13, MUTED)
s.add_text(4.18, 2.42, 0.6, 0.34, "→", 22, GOLD, bold=True, align="ctr")
s.add_text(8.18, 2.42, 0.6, 0.34, "→", 22, GOLD, bold=True, align="ctr")
s.card(0.82, 3.78, 5.55, 1.75, "Divisão para avaliação", "Treino: 931  ·  Validação: 199\nTeste: 200 imagens originais", TEAL, body_size=15)
s.card(6.75, 3.78, 5.55, 1.75, "Aumento de dados", "Três variações leves para cada imagem de treino.\nValidação e teste permanecem sem alterações.", VIOLET, body_size=15)
s.add_text(0.92, 5.93, 11.4, 0.58, "Na base atual, 7 letras têm 50 pares e 14 têm 70. Os testes têm tamanhos diferentes: 158 exemplos na base pessoal e 200 na aumentada.", 14, INK, valign="ctr")
slides.append(s)

# 6 · Comparação dos resultados pessoais (2:00)
s = make_slide(6, "Experimentos pessoais · somente imagem, somente pontos e combinação", "Imagem e combinação tiveram melhor resultado", "2:00")
s.add_text(0.82, 1.82, 11.7, 0.32, "Acurácia e F1 macro nos conjuntos de teste · Pessoal: n=158  |  Pessoal com aumento: n=200", 12, MUTED)

def comparison_chart(slide: Slide, x: float, title: str, metric_key: str) -> None:
    width = 5.85
    slide.parts.append(slide.rect(x, 2.22, width, 3.32, PANEL))
    slide.add_text(x + 0.2, 2.35, width - 0.4, 0.32, title, 15, GOLD, bold=True)
    slide.parts.append(slide.rect(x + 0.22, 2.82, 0.15, 0.15, TEAL, "rect"))
    slide.add_text(x + 0.43, 2.77, 1.45, 0.24, "Pessoal", 10, MUTED)
    slide.parts.append(slide.rect(x + 2.14, 2.82, 0.15, 0.15, VIOLET, "rect"))
    slide.add_text(x + 2.35, 2.77, 2.2, 0.24, "Com aumento", 10, MUTED)
    for index, key in enumerate(LETTERS):
        label, _, _ = LABELS[key]
        old_value = metrics_for(personal, key)[metric_key] * 100
        new_value = metrics_for(augmented, key)[metric_key] * 100
        y = 3.18 + index * 0.72
        slide.add_text(x + 0.18, y + 0.11, 1.1, 0.3, label, 10, INK, bold=True)
        track_x = x + 1.34
        track_width = 3.48
        value_x = x + 4.89
        slide.parts.append(slide.rect(track_x, y + 0.02, track_width, 0.15, PANEL_LIGHT))
        slide.parts.append(slide.rect(track_x, y + 0.02, track_width * old_value / 100, 0.15, TEAL))
        slide.add_text(value_x, y - 0.035, 0.78, 0.25, pt_percent(old_value), 9, INK, bold=True, align="r")
        slide.parts.append(slide.rect(track_x, y + 0.31, track_width, 0.15, PANEL_LIGHT))
        slide.parts.append(slide.rect(track_x, y + 0.31, track_width * new_value / 100, 0.15, VIOLET))
        slide.add_text(value_x, y + 0.255, 0.78, 0.25, pt_percent(new_value), 9, INK, bold=True, align="r")

comparison_chart(s, 0.72, "ACURÁCIA", "accuracy")
comparison_chart(s, 6.78, "F1 MACRO", "macro_f1")
s.add_text(0.92, 5.75, 11.5, 0.9, "No teste aumentado, o modelo combinado acertou 197/200 exemplos; o modelo só com imagens acertou 196/200. A diferença é de um exemplo. Como os tamanhos dos testes diferem, os resultados indicam progresso, mas não são uma comparação controlada.", 12, INK, valign="ctr")
slides.append(s)

# 7 · Conclusões (1:30)
s = make_slide(7, "Situação do projeto · o que os experimentos mostram", "Um protótipo promissor e próximos passos claros", "1:30")
s.card(0.78, 2.0, 3.82, 2.65, "O que funcionou", "Os modelos de imagem e combinado tiveram melhor resultado no teste pessoal mais recente.", TEAL, body_size=16)
s.card(4.78, 2.0, 3.82, 2.65, "O que exige cuidado", "O modelo só com pontos teve resultado baixo. O 100% na CNN-LIBRAS precisa de um teste sem duplicatas.", GOLD, body_size=15)
s.card(8.78, 2.0, 3.82, 2.65, "Próximos passos", "Atualizar o SVM com os dados atuais e testar todos os modelos em outra sessão de gravação.", VIOLET, body_size=15)
s.add_text(0.92, 5.25, 11.5, 0.68, "O trabalho continua: ampliar os dados, validar em uma sessão independente e avaliar a experiência com a webcam ao vivo.", 19, INK, bold=True, align="ctr")
slides.append(s)


def empty_group() -> str:
    return (
        '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/>'
        '<a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
    )


def relationships(items: list[tuple[str, str, str]]) -> str:
    body = "".join(
        f'<Relationship Id="{rel_id}" Type="{rel_type}" Target="{target}"/>'
        for rel_id, rel_type, target in items
    )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f"{body}</Relationships>"
    )


def presentation_xml() -> str:
    slide_ids = "".join(
        f'<p:sldId id="{255 + index}" r:id="rId{index + 2}"/>'
        for index in range(len(slides))
    )
    return f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
<p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst><p:sldIdLst>{slide_ids}</p:sldIdLst>
<p:sldSz cx="12192000" cy="6858000" type="screen16x9"/><p:notesSz cx="6858000" cy="9144000"/><p:defaultTextStyle><a:defPPr><a:defRPr lang="pt-BR"/></a:defPPr></p:defaultTextStyle></p:presentation>'''


def content_types() -> str:
    slide_overrides = "".join(
        f'<Override PartName="/ppt/slides/slide{index}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
        for index in range(1, len(slides) + 1)
    )
    return f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/>
<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/><Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>
<Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/><Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/><Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/><Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>{slide_overrides}
</Types>'''


def master_xml() -> str:
    return f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sldMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
<p:cSld name="Master"><p:spTree>{empty_group()}</p:spTree></p:cSld>
<p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>
<p:sldLayoutIdLst><p:sldLayoutId id="1" r:id="rId1"/></p:sldLayoutIdLst>
<p:txStyles><p:titleStyle><a:lvl1pPr><a:defRPr sz="3400" b="1"/></a:lvl1pPr></p:titleStyle><p:bodyStyle><a:lvl1pPr><a:defRPr sz="1800"/></a:lvl1pPr></p:bodyStyle><p:otherStyle><a:defPPr><a:defRPr lang="pt-BR"/></a:defPPr></p:otherStyle></p:txStyles></p:sldMaster>'''


def layout_xml() -> str:
    return f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sldLayout xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" type="blank" preserve="1"><p:cSld name="Blank"><p:spTree>{empty_group()}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>'''


def theme_xml() -> str:
    return '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="Jornada LIBRAS">
<a:themeElements><a:clrScheme name="LIBRAS"><a:dk1><a:srgbClr val="0B1422"/></a:dk1><a:lt1><a:srgbClr val="FFFFFF"/></a:lt1><a:dk2><a:srgbClr val="152438"/></a:dk2><a:lt2><a:srgbClr val="F4F7FB"/></a:lt2><a:accent1><a:srgbClr val="4BD6C4"/></a:accent1><a:accent2><a:srgbClr val="FF8D72"/></a:accent2><a:accent3><a:srgbClr val="A995FF"/></a:accent3><a:accent4><a:srgbClr val="F4C56A"/></a:accent4><a:accent5><a:srgbClr val="31465E"/></a:accent5><a:accent6><a:srgbClr val="AAB9CC"/></a:accent6><a:hlink><a:srgbClr val="4BD6C4"/></a:hlink><a:folHlink><a:srgbClr val="A995FF"/></a:folHlink></a:clrScheme>
<a:fontScheme name="Aptos"><a:majorFont><a:latin typeface="Aptos Display"/></a:majorFont><a:minorFont><a:latin typeface="Aptos"/></a:minorFont></a:fontScheme>
<a:fmtScheme name="LIBRAS"><a:fillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:gradFill rotWithShape="1"><a:gsLst><a:gs pos="0"><a:schemeClr val="phClr"/></a:gs><a:gs pos="100000"><a:schemeClr val="phClr"/></a:gs></a:gsLst><a:lin ang="0" scaled="1"/></a:gradFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:fillStyleLst><a:lnStyleLst><a:ln w="6350"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:prstDash val="solid"/></a:ln><a:ln w="12700"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:prstDash val="solid"/></a:ln><a:ln w="19050"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:prstDash val="solid"/></a:ln></a:lnStyleLst><a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst><a:bgFillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:bgFillStyleLst></a:fmtScheme></a:themeElements>
</a:theme>'''


def write_pptx() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT, "w", compression=zipfile.ZIP_DEFLATED) as package:
        package.writestr("[Content_Types].xml", content_types())
        package.writestr(
            "_rels/.rels",
            relationships(
                [
                    ("rId1", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument", "ppt/presentation.xml"),
                    ("rId2", "http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties", "docProps/core.xml"),
                    ("rId3", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties", "docProps/app.xml"),
                ]
            ),
        )
        presentation_rels = [
            ("rId1", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster", "slideMasters/slideMaster1.xml")
        ]
        presentation_rels.extend(
            (f"rId{index + 1}", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide", f"slides/slide{index}.xml")
            for index in range(1, len(slides) + 1)
        )
        package.writestr("ppt/presentation.xml", presentation_xml())
        package.writestr("ppt/_rels/presentation.xml.rels", relationships(presentation_rels))
        package.writestr("ppt/slideMasters/slideMaster1.xml", master_xml())
        package.writestr(
            "ppt/slideMasters/_rels/slideMaster1.xml.rels",
            relationships(
                [
                    ("rId1", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout", "../slideLayouts/slideLayout1.xml"),
                    ("rId2", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme", "../theme/theme1.xml"),
                ]
            ),
        )
        package.writestr("ppt/slideLayouts/slideLayout1.xml", layout_xml())
        package.writestr(
            "ppt/slideLayouts/_rels/slideLayout1.xml.rels",
            relationships(
                [("rId1", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster", "../slideMasters/slideMaster1.xml")]
            ),
        )
        package.writestr("ppt/theme/theme1.xml", theme_xml())
        for index, slide in enumerate(slides, start=1):
            package.writestr(f"ppt/slides/slide{index}.xml", slide.xml())
            package.writestr(
                f"ppt/slides/_rels/slide{index}.xml.rels",
                relationships(
                    [("rId1", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout", "../slideLayouts/slideLayout1.xml")]
                ),
            )
        package.writestr(
            "docProps/core.xml",
            '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>Reconhecimento de LIBRAS — Jornada do projeto</dc:title><dc:subject>Visão geral do projeto em 10 minutos</dc:subject><dc:creator>Projeto de Reconhecimento de LIBRAS</dc:creator></cp:coreProperties>''',
        )
        package.writestr(
            "docProps/app.xml",
            f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties" xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes"><Application>Microsoft PowerPoint</Application><PresentationFormat>On-screen Show (16:9)</PresentationFormat><Slides>{len(slides)}</Slides></Properties>''',
        )
    print(f"Created {OUT.relative_to(ROOT)} ({OUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    write_pptx()
