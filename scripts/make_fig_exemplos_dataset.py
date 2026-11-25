#!/usr/bin/env python3
"""Figura com exemplos de tracks do UFPR-SR-Plates (5 quadros LR e 5 HR por track).

Licença do dataset: as imagens só podem ser usadas para demonstração em publicações e
apresentações acadêmicas; redistribuição é proibida. Por isso a figura gerada
(docs/latex/figures/fig_exemplos_dataset.pdf) é ignorada pelo Git e só entra no PDF do
TCC e no zip do Overleaf. Usa apenas tracks da partição de TREINO.

Uso: .venv/bin/python scripts/make_fig_exemplos_dataset.py
"""
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path("data/UFPR-SR-plates")
TRACKS = [("1280_0960/brazilian/plate-000001", "Padrão antigo, câmera 1280×960"),
          ("1920_1080/mercosur/plate-000002", "Padrão Mercosul, câmera 1920×1080")]
OUT = Path("docs/latex/figures/fig_exemplos_dataset.pdf")


def main() -> int:
    split = {l.split(";")[0].lstrip("./"): l.strip().split(";")[2]
             for l in (ROOT / "split.txt").read_text().splitlines() if l.strip()}
    fig, axes = plt.subplots(len(TRACKS) * 2, 5, figsize=(11, 4.2),
                             gridspec_kw={"hspace": 0.9, "wspace": 0.08})
    for r, (track, label) in enumerate(TRACKS):
        assert split[track] == "training", track
        for k, kind in enumerate(("lr", "hr")):
            for i in range(5):
                img = cv2.cvtColor(cv2.imread(str(ROOT / track / f"{kind}-{i + 1:03d}.png")), cv2.COLOR_BGR2RGB)
                ax = axes[2 * r + k, i]
                ax.imshow(img, interpolation="nearest", aspect="auto")
                ax.set_xticks([]), ax.set_yticks([])
                ax.set_xlabel(f"{img.shape[1]}×{img.shape[0]}", fontsize=7, labelpad=1)
                if i == 0:
                    ax.set_ylabel(kind.upper(), fontsize=9, rotation=0, labelpad=14, va="center")
        axes[2 * r, 0].set_title(f"({'ab'[r]}) {label}", fontsize=9, loc="left", x=0)
    fig.savefig(OUT, bbox_inches="tight")
    print("escrito:", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
