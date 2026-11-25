#!/usr/bin/env python3
"""Rejeição por confiança da CRNN: acurácia das leituras aceitas em função da cobertura.

Confiança da imagem = média, sobre os caracteres emitidos, da probabilidade
máxima (softmax) no passo de emissão (mesma definição de reconhecer.py);
confiança da track = média das confianças dos quadros. Os limiares de cada
cobertura-alvo são calculados SÓ na validação e aplicados ao teste.

Saídas: outputs/eval/{validation,testing}_crnn_conf_images.csv,
outputs/eval/crnn_rejeicao.csv, docs/latex/tabelas/tab_rejeicao.tex,
docs/latex/figures/fig_rejeicao_{a,b}.{pdf,png} (um arquivo por painel).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.make_report import COLORS, GRID, INK, MUTED, pct, write  # noqa: E402
from scripts.plate_metrics import position_vote  # noqa: E402
from scripts.train_mercosul_ocr import CHARSET, CRNN, ID_TO_CHAR, preprocess_image, read_split_samples  # noqa: E402

DATASET = Path("data/UFPR-SR-plates")
WEIGHTS = Path("weights/ufpr_sr_crnn_v2.pt")
COVERAGES = [1.0, 0.95, 0.9, 0.8, 0.7, 0.5]
MIN_PLOT_COVERAGE = 0.05


@torch.inference_mode()
# Lote 1, como em evaluate_recognizers.py: com lotes maiores, diferenças numéricas da GPU
# trocam o argmax em quase-empates (0,13% das leituras na validação com lote 512).
def infer(split: str, model, device, batch: int = 1) -> pd.DataFrame:
    samples = read_split_samples(DATASET, split, ("mercosur", "brazilian"))
    rows = []
    for start in range(0, len(samples), batch):
        chunk = samples[start:start + batch]
        images = np.stack([preprocess_image(DATASET / s["filename"]) for s in chunk])
        x = torch.from_numpy(images).float().div(255).unsqueeze(1).to(device)
        prob, ids = model(x).softmax(-1).max(-1)
        for s, p_seq, i_seq in zip(chunk, prob.cpu().tolist(), ids.cpu().tolist()):
            chars, confs, prev = [], [], 0
            for token, p in zip(i_seq, p_seq):
                if token != 0 and token != prev:
                    chars.append(ID_TO_CHAR[token])
                    confs.append(p)
                prev = token
            rows.append({"filename": s["filename"], "track": str(Path(s["filename"]).parent), "layout": s["layout"],
                         "resolution": s["resolution"], "expected": s["plate"], "recognized": "".join(chars),
                         "confidence": sum(confs) / len(confs) if confs else 0.0})
        if (start + batch) % 5000 < batch:
            print(f"{split}: {min(start + batch, len(samples))}/{len(samples)}", flush=True)
    return pd.DataFrame(rows)


def tracks(d: pd.DataFrame) -> pd.DataFrame:
    g = d.groupby(["track", "resolution"])
    return pd.DataFrame({
        "expected": g.expected.first(),
        "recognized": g.recognized.apply(lambda r: position_vote(list(r))),
        "confidence": g.confidence.mean(),
    }).reset_index()


def curve(d: pd.DataFrame):
    """Cobertura e acurácia das aceitas, ordenando da maior para a menor confiança."""
    order = d.sort_values("confidence", ascending=False)
    ok = (order.expected == order.recognized).to_numpy()
    n = np.arange(1, len(ok) + 1)
    return n / len(ok), np.cumsum(ok) / n


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
    assert ckpt["charset"] == CHARSET
    model = CRNN(len(CHARSET) + 1)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()

    data = {}
    for split in ["validation", "testing"]:
        path = Path(f"outputs/eval/{split}_crnn_conf_images.csv")
        if "--reusar" in sys.argv and path.exists():  # reaproveita a inferência já verificada
            d = pd.read_csv(path, dtype={"recognized": str, "expected": str}, keep_default_na=False)
        else:
            d = infer(split, model, device)
        ref = pd.read_csv(f"outputs/eval/{split}_crnn_images.csv", dtype=str, keep_default_na=False).set_index("filename")
        same = (ref.loc[d.filename, "recognized"].to_numpy() == d.recognized.to_numpy()).mean()
        print(f"{split}: leituras idênticas às da avaliação oficial: {same:.4%}")
        if same != 1.0:
            raise SystemExit("Leituras divergentes; abortado.")
        d.to_csv(path, index=False)
        data[split] = {"imagem": d, "track": tracks(d)}

    rows, out_rows = [], []
    # Um arquivo por painel (subfiguras (a) e (b) no LaTeX, pacote subcaption).
    figs = {}
    for panel, level in [("a", "imagem"), ("b", "track")]:
        fig, ax = plt.subplots(figsize=(4.2, 3.2))
        figs[panel] = (fig, ax)
        for res in ["hr", "lr"]:
            val = data["validation"][level].query("resolution == @res")
            test = data["testing"][level].query("resolution == @res")
            cov, acc = curve(test)
            keep = cov >= MIN_PLOT_COVERAGE  # abaixo disso restam poucas leituras e a curva oscila
            ax.plot(cov[keep] * 100, acc[keep] * 100, color=COLORS[res], lw=1.8, label=res.upper())
            for target in COVERAGES:
                thr = -np.inf if target == 1.0 else float(np.quantile(val.confidence, 1 - target))
                acc_t = test[test.confidence >= thr]
                ok = (acc_t.expected == acc_t.recognized).mean()
                out_rows.append({"level": level, "resolution": res, "target_coverage": target, "threshold": thr,
                                 "test_coverage": len(acc_t) / len(test), "test_accuracy": ok})
        ax.set_xlabel("Leituras aceitas (%)", color=MUTED)
        ax.invert_xaxis()
        ax.grid(color=GRID, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    lo = min(ax.get_ylim()[0] for _, ax in figs.values())
    hi = max(ax.get_ylim()[1] for _, ax in figs.values())
    for panel, (fig, ax) in figs.items():
        ax.set_ylim(lo, hi)  # mesma escala nos dois painéis
        ax.set_ylabel("Acurácia exata das aceitas (%)", color=MUTED)
        ax.legend(frameon=False)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(f"docs/latex/figures/fig_rejeicao_{panel}.{ext}", dpi=200)
        print(f"escrito: docs/latex/figures/fig_rejeicao_{panel}.pdf")

    r = pd.DataFrame(out_rows)
    r.to_csv("outputs/eval/crnn_rejeicao.csv", index=False)
    for level, level_pt in [("imagem", "Imagem"), ("track", "\\textit{Track}")]:
        for res in ["hr", "lr"]:
            sel = r[(r.level == level) & (r.resolution == res)]
            cells = " & ".join(f"{pct(a)} ({pct(c, 0)})" for a, c in zip(sel.test_accuracy, sel.test_coverage))
            rows.append(f"{level_pt if res == 'hr' else ''} & {res.upper()} & {cells} \\\\")
    head = " & ".join(f"{int(c * 100)}\\%" for c in COVERAGES)
    write(Path("docs/latex/tabelas/tab_rejeicao.tex"), f"""% Gerado por scripts/confidence_rejection.py — não editar à mão.
\\begin{{table}}[htbp]
\\centering
\\caption{{Acurácia exata (\\%) da CRNN no conjunto de teste entre as leituras aceitas, para cada cobertura-alvo. O limiar de confiança de cada coluna é calculado na validação; entre parênteses, a fração de leituras efetivamente aceitas no teste (\\%).}}
\\label{{tab:rejeicao}}
\\begin{{tabular}}{{ll{'r' * len(COVERAGES)}}}
\\toprule
 & & \\multicolumn{{{len(COVERAGES)}}}{{c}}{{Cobertura-alvo}} \\\\
\\cmidrule(lr){{3-{len(COVERAGES) + 2}}}
Nível & Res. & {head} \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")
    print(r.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
