#!/usr/bin/env python3
"""Gera as figuras ilustrativas dos Capítulos 2 e 3 (fundamentação e sistema).

Todas as imagens de placa são SINTÉTICAS (texto fictício desenhado com OpenCV);
nenhuma imagem do UFPR-SR-Plates é usada ou reproduzida.

Uso: .venv/bin/python scripts/make_figures_teoria.py
Saída: docs/latex/figures/fig_{pdi_degradacoes,interpolacao,perspectiva,ocr_abordagens,
       convolucao_pooling,rnn,crnn_teoria,crnn_arquitetura,sistema}.pdf
"""
from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

OUT = Path("docs/latex/figures")
TEXT = "ABC1D23"  # fictício
BLUE = "#2f6db3"
ORANGE = "#e8743b"
GRAY = "#555555"
LIGHT = "#eef3fa"
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})


# ----------------------------------------------------------------------------- utilidades
def synthetic_plate(text: str = TEXT, width: int = 260, height: int = 84) -> np.ndarray:
    """Placa sintética no estilo Mercosul (RGB, uint8): fundo branco, faixa azul, texto preto."""
    img = np.full((height, width, 3), 255, np.uint8)
    band = int(height * 0.24)
    img[:band] = (179, 109, 47)[::-1]  # azul (RGB)
    cv2.putText(img, "BRASIL", (width // 2 - 30, band - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (255, 255, 255), 1, cv2.LINE_AA)
    scale, thick = 1.45, 4
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    org = ((width - tw) // 2, band + (height - band + th) // 2)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 20, 20), thick, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (width - 1, height - 1), (60, 60, 60), 2)
    return img


def gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def show(ax, img, title=None, cmap=None):
    ax.imshow(img, cmap=cmap, vmin=0, vmax=255, interpolation="nearest")
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=9)


def box(ax, x, y, w, h, text, fc=LIGHT, ec=BLUE, fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=1.3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal")


def arrow(ax, x0, y0, x1, y1, color=GRAY):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12,
                                 lw=1.2, color=color))


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w), ax.set_ylim(0, h), ax.axis("off")
    return fig, ax


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("escrito:", OUT / f"{name}.pdf")


# ----------------------------------------------------------------------------- 2.3 PDI
def fig_pdi_degradacoes():
    rng = np.random.default_rng(0)
    g = gray(synthetic_plate()).astype(np.float32)
    low = cv2.resize(cv2.resize(g, (42, 14), interpolation=cv2.INTER_AREA), g.shape[::-1],
                     interpolation=cv2.INTER_NEAREST)
    noisy = np.clip(g + rng.normal(0, 40, g.shape), 0, 255)
    contrast = np.clip((g - 128) * 0.3 + 128, 0, 255)
    bright = np.clip(g + 90, 0, 255)
    panels = [(g, "(a) Original"), (low, "(b) Baixa resolução"), (noisy, "(c) Ruído gaussiano"),
              (contrast, "(d) Baixo contraste"), (bright, "(e) Brilho elevado")]
    fig, axes = plt.subplots(1, 5, figsize=(12, 1.6))
    for ax, (im, t) in zip(axes, panels):
        show(ax, im, t, "gray")
    save(fig, "fig_pdi_degradacoes")


def fig_interpolacao():
    g = gray(synthetic_plate())
    small = cv2.resize(g, (42, 14), interpolation=cv2.INTER_AREA)
    size = (small.shape[1] * 6, small.shape[0] * 6)
    panels = [(small, "(a) Original (42×14 pixels)"),
              (cv2.resize(small, size, interpolation=cv2.INTER_NEAREST), "(b) Vizinho mais próximo"),
              (cv2.resize(small, size, interpolation=cv2.INTER_LINEAR), "(c) Bilinear"),
              (cv2.resize(small, size, interpolation=cv2.INTER_CUBIC), "(d) Bicúbica")]
    fig, axes = plt.subplots(1, 4, figsize=(12, 1.7))
    for ax, (im, t) in zip(axes, panels):
        show(ax, im, t, "gray")
    save(fig, "fig_interpolacao")


def fig_perspectiva():
    plate = synthetic_plate()
    h, w = plate.shape[:2]
    W, H = 420, 220
    scene = np.full((H, W, 3), 225, np.uint8)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    quad = np.float32([[95, 45], [330, 80], [320, 175], [85, 160]])
    M = cv2.getPerspectiveTransform(src, quad)
    warped = cv2.warpPerspective(plate, M, (W, H), borderMode=cv2.BORDER_TRANSPARENT, dst=scene)
    rect = cv2.warpPerspective(warped, cv2.getPerspectiveTransform(quad, src), (w, h))
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.4), gridspec_kw={"width_ratios": [1.6, 1]})
    show(axes[0], warped, "(a) Placa vista em ângulo e cantos conhecidos")
    axes[0].plot(*np.vstack([quad, quad[:1]]).T, "-", color=ORANGE, lw=1.5)
    axes[0].plot(*quad.T, "o", color=ORANGE, ms=5)
    show(axes[1], rect, "(b) Após a transformação de perspectiva")
    save(fig, "fig_perspectiva")


# ----------------------------------------------------------------------------- 2.4 OCR
def fig_ocr_abordagens():
    g = gray(synthetic_plate())
    h, w = g.shape
    fig = plt.figure(figsize=(11, 3.6))
    # (a) com segmentação
    ax = fig.add_axes([0.0, 0.52, 0.30, 0.42])
    show(ax, g, None, "gray")
    band = int(h * 0.24) + 3
    _, bw = cv2.threshold(g[band:h - 4, 4:w - 4], 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, _, st, _ = cv2.connectedComponentsWithStats(bw)
    boxes = sorted([(x + 4, y + band, ww, hh) for x, y, ww, hh, a in st[1:n] if hh > 20])
    for x, y, ww, hh in boxes:
        ax.add_patch(Rectangle((x - 2, y - 2), ww + 4, hh + 4, fill=False, ec=ORANGE, lw=1.3))
    ax2 = fig.add_axes([0.30, 0.52, 0.70, 0.42]); ax2.set_xlim(0, 10); ax2.set_ylim(0, 2); ax2.axis("off")
    arrow(ax2, 0.1, 1, 0.9, 1)
    for i, ch in enumerate(TEXT):
        f = 0.36 + i * 0.06
        x = (f + 0.02 - 0.30) / 0.70 * 10
        x0, y0, ww, hh = boxes[i]
        crop = g[y0 - 2:y0 + hh + 2, x0 - 2:x0 + ww + 2]
        a = fig.add_axes([f, 0.72, 0.04, 0.2])
        show(a, crop, None, "gray")
        ax2.text(x, 0.55, "↓", ha="center", fontsize=10, color=GRAY)
        ax2.text(x, 0.15, ch, ha="center", fontsize=12, fontweight="bold")
    ax2.text(7.3, 1.25, "segmentação em caracteres\n+ classificador por caractere", fontsize=9, va="center")
    fig.text(0.0, 0.97, "(a) Reconhecimento com segmentação", fontsize=10, fontweight="bold")
    # (b) sem segmentação
    ax = fig.add_axes([0.0, 0.02, 0.30, 0.42])
    show(ax, g, None, "gray")
    ax3 = fig.add_axes([0.30, 0.02, 0.70, 0.42]); ax3.set_xlim(0, 10); ax3.set_ylim(0, 2); ax3.axis("off")
    arrow(ax3, 0.1, 1, 0.9, 1)
    box(ax3, 1.0, 0.55, 3.2, 0.9, "modelo de sequência\n(lê a linha inteira)")
    arrow(ax3, 4.3, 1, 5.1, 1)
    ax3.text(5.25, 1.0, TEXT, fontsize=13, fontweight="bold", va="center")
    fig.text(0.0, 0.47, "(b) Reconhecimento sem segmentação", fontsize=10, fontweight="bold")
    save(fig, "fig_ocr_abordagens")


# ----------------------------------------------------------------------------- 2.5.1 CNN
def _grid(ax, x0, y0, M, cell=0.5, hl=None, fs=8, title=None):
    n, m = M.shape
    for i in range(n):
        for j in range(m):
            fc = "#fde0cf" if hl and hl[0] <= i < hl[0] + hl[2] and hl[1] <= j < hl[1] + hl[3] else "white"
            ax.add_patch(Rectangle((x0 + j * cell, y0 + (n - 1 - i) * cell), cell, cell, fc=fc, ec=GRAY, lw=0.8))
            ax.text(x0 + (j + .5) * cell, y0 + (n - 1 - i + .5) * cell, f"{M[i, j]:g}", ha="center",
                    va="center", fontsize=fs)
    if title:
        ax.text(x0 + m * cell / 2, y0 + n * cell + 0.15, title, ha="center", fontsize=9)


def fig_convolucao_pooling():
    X = np.array([[1, 0, 2, 1, 0], [0, 1, 3, 1, 1], [2, 1, 0, 0, 2], [1, 0, 1, 2, 1], [0, 2, 1, 0, 1]])
    K = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]])
    S = np.array([[sum(X[i + u, j + v] * K[u, v] for u in range(3) for v in range(3)) for j in range(3)]
                  for i in range(3)])
    P_in = np.array([[1, 3, 2, 0], [4, 2, 1, 1], [0, 1, 5, 2], [2, 2, 3, 4]])
    P_out = P_in.reshape(2, 2, 2, 2).max(axis=(1, 3))
    fig, ax = canvas(12, 3.4)
    _grid(ax, 0.2, 0.3, X, hl=(0, 0, 3, 3), title="Entrada $X$ (5×5)")
    ax.text(2.95, 1.55, "∗", fontsize=18, ha="center", va="center")
    _grid(ax, 3.3, 0.8, K, title="Filtro $K$ (3×3)")
    ax.text(5.25, 1.55, "=", fontsize=16, ha="center", va="center")
    S_hl = S.astype(float)
    _grid(ax, 5.6, 0.8, S_hl, hl=(0, 0, 1, 1), title="Saída $S$ (3×3)")
    ax.text(3.9, 0.15, f"$S(0,0) = {S[0, 0]}$ (soma dos produtos na região destacada)",
            ha="center", fontsize=9)
    ax.plot([7.75, 7.75], [0.2, 3.2], color="#cccccc", lw=1)
    _grid(ax, 8.1, 0.55, P_in, hl=(0, 0, 2, 2), title="Mapa de entrada (4×4)")
    arrow(ax, 10.25, 1.55, 10.85, 1.55)
    ax.text(10.55, 1.8, "máx. 2×2", fontsize=8, ha="center")
    _grid(ax, 10.95, 1.05, P_out.astype(float), hl=(0, 0, 1, 1), title="Saída (2×2)")
    fig.text(0.02, 0.98, "(a) Convolução", fontsize=10, fontweight="bold")
    fig.text(0.66, 0.98, "(b) Subamostragem ($\\mathbfit{max\\ pooling}$)", fontsize=10, fontweight="bold")
    save(fig, "fig_convolucao_pooling")


# ----------------------------------------------------------------------------- 2.5.2 RNN
def fig_rnn():
    fig, ax = canvas(11, 3.6)
    # (a) dobrada
    box(ax, 0.6, 1.3, 1.0, 0.8, "$h$", fs=12)
    arrow(ax, 1.1, 0.45, 1.1, 1.25); ax.text(1.1, 0.2, "$x_t$", ha="center")
    arrow(ax, 1.1, 2.15, 1.1, 2.9); ax.text(1.1, 3.05, "$y_t$", ha="center")
    ax.add_patch(FancyArrowPatch((1.65, 1.9), (1.65, 1.5), connectionstyle="arc3,rad=-2.2",
                                 arrowstyle="-|>", mutation_scale=12, lw=1.2, color=ORANGE))
    ax.text(2.35, 1.7, "$W$", color=ORANGE)
    ax.plot([2.95, 2.95], [0.2, 3.2], color="#cccccc", lw=1)  # separa (a) e (b), como na Fig. 2.6
    # (b) desdobrada
    for k, t in enumerate(["t-1", "t", "t+1"]):
        x = 3.6 + k * 2.3
        box(ax, x, 1.3, 1.0, 0.8, f"$h_{{{t}}}$", fs=11)
        arrow(ax, x + .5, 0.45, x + .5, 1.25); ax.text(x + .5, 0.2, f"$x_{{{t}}}$", ha="center")
        arrow(ax, x + .5, 2.15, x + .5, 2.9); ax.text(x + .5, 3.05, f"$y_{{{t}}}$", ha="center")
        arrow(ax, x + 1.05, 1.7, x + 2.25, 1.7, ORANGE)
        ax.text(x + 1.65, 1.82, "$W$", color=ORANGE, ha="center", fontsize=9)
    arrow(ax, 3.1, 1.7, 3.55, 1.7, ORANGE)
    ax.text(0.2, 3.35, "(a) Representação dobrada", fontsize=10, fontweight="bold")
    ax.text(3.6, 3.35, "(b) Representação desdobrada no tempo", fontsize=10, fontweight="bold")
    save(fig, "fig_rnn")


# ----------------------------------------------------------------------------- 2.5.3 CRNN
def fig_crnn_teoria():
    g = gray(synthetic_plate())
    fig = plt.figure(figsize=(12, 3.0))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 12); ax.set_ylim(0, 3); ax.axis("off")
    a = fig.add_axes([0.005, 0.35, 0.16, 0.4]); show(a, g, None, "gray")
    for x in np.linspace(0, g.shape[1], 9)[1:-1]:
        a.axvline(x, color=ORANGE, lw=0.8, ls="--")
    ax.text(1.0, 0.65, "imagem\n(faixas verticais)", ha="center", fontsize=8.5)
    arrow(ax, 2.0, 1.65, 2.5, 1.65)
    box(ax, 2.55, 1.15, 1.6, 1.0, "camadas\nconvolucionais\n(CNN)")
    arrow(ax, 4.2, 1.65, 4.7, 1.65)
    for k in range(8):
        ax.add_patch(Rectangle((4.75 + k * 0.17, 1.05), 0.14, 1.2, fc="#d6e4f5", ec=BLUE, lw=0.8))
    ax.text(5.43, 0.7, "sequência de\nvetores (1 por coluna)", ha="center", fontsize=8.5)
    arrow(ax, 6.2, 1.65, 6.7, 1.65)
    box(ax, 6.75, 1.15, 1.6, 1.0, "LSTM\nbidirecional\n(RNN)")
    arrow(ax, 8.4, 1.65, 8.9, 1.65)
    ax.text(9.65, 1.65, "AA-BCC-11-D-2-33", ha="center", va="center", fontsize=9, family="monospace")
    ax.text(9.65, 0.7, "símbolo mais provável\npor coluna", ha="center", fontsize=8.5)
    arrow(ax, 10.45, 1.65, 10.85, 1.65)
    ax.text(10.65, 1.85, "$\\mathcal{B}$", ha="center", fontsize=10)
    ax.text(11.45, 1.65, TEXT, ha="center", va="center", fontsize=12, fontweight="bold")
    ax.text(11.45, 0.7, "texto\n(CTC)", ha="center", fontsize=8.5)
    save(fig, "fig_crnn_teoria")


# ----------------------------------------------------------------------------- 3.x sistema e arquitetura
def fig_sistema():
    fig, ax = canvas(12, 2.4)
    steps = [("Recorte(s)\nda placa", "#f5f5f5", GRAY), ("Pré-processamento\n(tons de cinza,\nredimensionamento)", LIGHT, BLUE),
             ("CRNN\n(leitura por\nimagem)", LIGHT, BLUE), ("Votação entre\nquadros\n(por posição)", LIGHT, BLUE),
             ("Validação de\nformato\n(Mercosul/antigo)", LIGHT, BLUE), ("Arquivo CSV\n(leitura, $\\it{layout}$,\nconfiança, tempo)", "#f5f5f5", GRAY)]
    w, gap = 1.65, 0.38
    for i, (t, fc, ec) in enumerate(steps):
        x = 0.1 + i * (w + gap)
        box(ax, x, 0.55, w, 1.3, t, fc=fc, ec=ec, fs=8.5)
        if i:
            arrow(ax, x - gap + 0.02, 1.2, x - 0.02, 1.2)
    ax.text(0.1 + 3 * (w + gap) + w / 2, 0.25, "(apenas quando há vários quadros do mesmo veículo)",
            ha="center", fontsize=7.5, color=GRAY)
    save(fig, "fig_sistema")


def fig_crnn_arquitetura():
    layers = [("Entrada\n(tons de\ncinza)", "1×32×128"),
              ("Conv 3×3\n32 filtros\nBN + ReLU\nMaxPool 2×2", "32×16×64"),
              ("Conv 3×3\n64 filtros\nBN + ReLU\nMaxPool 2×2", "64×8×32"),
              ("Conv 3×3\n128 filtros\nBN + ReLU\nMaxPool 2×1", "128×4×32"),
              ("Conv 3×3\n256 filtros\nBN + ReLU\nMaxPool 2×1", "256×2×32"),
              ("Conv 2×1\n256 filtros\nBN + ReLU", "256×1×32"),
              ("2 camadas\nLSTM bidir.\n128 por\ndireção", "32×256"),
              ("Linear\n37 saídas\n+ CTC", "32×37")]
    fig, ax = canvas(12, 2.9)
    w, gap = 1.4, 0.1
    for i, (t, d) in enumerate(layers):
        x = 0.05 + i * (w + gap)
        ec = ORANGE if i == 6 else (GRAY if i in (0, 7) else BLUE)
        box(ax, x, 1.0, w, 1.45, t, ec=ec, fs=10.5)
        ax.text(x + w / 2, 0.7, d, ha="center", fontsize=10.5, family="monospace")
        if i:
            arrow(ax, x - gap + 0.01, 1.72, x - 0.01, 1.72)
    ax.text(0.05, 0.3, "Dimensões de saída: canais × altura × largura (convolucionais) ou passos × características (sequência).",
            fontsize=10, color=GRAY)
    save(fig, "fig_crnn_arquitetura")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    fig_pdi_degradacoes(); fig_interpolacao(); fig_perspectiva(); fig_ocr_abordagens()
    fig_convolucao_pooling(); fig_rnn(); fig_crnn_teoria(); fig_sistema(); fig_crnn_arquitetura()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
