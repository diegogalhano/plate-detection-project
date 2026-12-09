"""Análises complementares pedidas pela banca, sem retreinar nem reavaliar modelos.

Lê as leituras por imagem já salvas do conjunto de teste (outputs/eval/testing_*_images.csv)
e calcula:
  1. IC de 95% da acurácia exata (bootstrap por track, já que os 5 quadros de uma track
     não são independentes), por imagem e por track;
  2. precisão, revocação e F1 por caractere (alinhamento de Levenshtein), macro e micro;
  3. matriz de confusão de caracteres e acurácia por caractere de cada método;
  4. precisão, revocação e F1 da rejeição por confiança da CRNN;
  5. concordância entre as 5 leituras de cada track (kappa de Fleiss por posição e
     fração de tracks unânimes);
  6. acurácia de validação por época e tempo de treino (logs).

Saídas em outputs/eval/banca_*.csv e, com --latex, as tabelas e figuras correspondentes em
docs/latex/{tabelas,figures}/. Uso: .venv/bin/python scripts/analises_banca.py [--latex]
"""
from __future__ import annotations

import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from plate_metrics import position_vote  # noqa: E402

EVAL = Path("outputs/eval")
METHODS = ["crnn", "gplpr", "easyocr", "tesseract"]
CHARS = [chr(c) for c in range(ord("A"), ord("Z") + 1)] + [str(d) for d in range(10)]
GAP = "∅"  # caractere ausente (remoção) ou sobrando (inserção)
RNG = np.random.default_rng(42)
N_BOOT = 2000


def load(method: str) -> pd.DataFrame:
    return pd.read_csv(EVAL / f"testing_{method}_images.csv", dtype=str, keep_default_na=False)


def fused(d: pd.DataFrame) -> pd.DataFrame:
    g = d.groupby(["track", "resolution"])
    return pd.DataFrame({"expected": g.expected.first(), "layout": g.layout.first(),
                         "recognized": g.recognized.apply(lambda r: position_vote(list(r)))}).reset_index()


# 1. Intervalo de confiança (bootstrap por track) ---------------------------------------
def bootstrap_ci(d: pd.DataFrame) -> tuple[float, float, float]:
    """Reamostra tracks com reposição; a acurácia é a das imagens/leituras das tracks sorteadas."""
    per_track = d.assign(ok=(d.expected == d.recognized)).groupby("track").ok.agg(["sum", "count"])
    s, c = per_track["sum"].to_numpy(), per_track["count"].to_numpy()
    idx = RNG.integers(0, len(s), size=(N_BOOT, len(s)))
    accs = s[idx].sum(1) / c[idx].sum(1)
    return s.sum() / c.sum(), *np.quantile(accs, [0.025, 0.975])


# 2–3. Alinhamento por caractere -------------------------------------------------------
def align(ref: str, hyp: str) -> list[tuple[str, str]]:
    """Pares (referência, leitura) de um alinhamento de Levenshtein de custo mínimo."""
    n, m = len(ref), len(hyp)
    dp = np.zeros((n + 1, m + 1), dtype=int)
    dp[:, 0], dp[0, :] = range(n + 1), range(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i, j] = min(dp[i - 1, j] + 1, dp[i, j - 1] + 1, dp[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    pairs, i, j = [], n, m
    while i or j:
        if i and j and dp[i, j] == dp[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            pairs.append((ref[i - 1], hyp[j - 1])); i -= 1; j -= 1
        elif i and dp[i, j] == dp[i - 1, j] + 1:
            pairs.append((ref[i - 1], GAP)); i -= 1
        else:
            pairs.append((GAP, hyp[j - 1])); j -= 1
    return pairs[::-1]


def confusion(d: pd.DataFrame) -> Counter:
    cm: Counter = Counter()
    for ref, hyp in zip(d.expected, d.recognized):
        cm.update(align(ref, hyp))
    return cm


def prf(cm: Counter) -> tuple[pd.DataFrame, dict]:
    rows = []
    for c in CHARS:
        tp = cm[(c, c)]
        fn = sum(v for (r, h), v in cm.items() if r == c and h != c)
        fp = sum(v for (r, h), v in cm.items() if h == c and r != c)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        rows.append({"char": c, "support": tp + fn, "tp": tp, "fp": fp, "fn": fn,
                     "precision": p, "recall": r, "f1": f})
    t = pd.DataFrame(rows)
    present = t[t.support > 0]
    TP, FP, FN = t.tp.sum(), t.fp.sum(), t.fn.sum()
    micro_p, micro_r = TP / (TP + FP) if TP + FP else 0.0, TP / (TP + FN)
    summary = {"macro_precision": present.precision.mean(), "macro_recall": present.recall.mean(),
               "macro_f1": present.f1.mean(), "micro_precision": micro_p, "micro_recall": micro_r,
               "micro_f1": 2 * micro_p * micro_r / (micro_p + micro_r) if micro_p + micro_r else 0.0}
    return t, summary


# 5. Concordância entre os cinco quadros ------------------------------------------------
def fleiss_kappa(counts: np.ndarray) -> float:
    """counts: (itens × categorias), mesmo número de avaliadores em cada item."""
    n = counts.sum(1)[0]
    p_j = counts.sum(0) / counts.sum()
    P_i = ((counts ** 2).sum(1) - n) / (n * (n - 1))
    P_e = (p_j ** 2).sum()
    return (P_i.mean() - P_e) / (1 - P_e)


def agreement(d: pd.DataFrame) -> dict:
    cats = CHARS + [GAP]
    col = {c: k for k, c in enumerate(cats)}
    items, unanimous, n_tracks = [], 0, 0
    for _, g in d.groupby("track"):
        reads = list(g.recognized)
        if len(reads) != 5:
            continue
        n_tracks += 1
        unanimous += len(set(reads)) == 1
        # Por posição: leituras sem 7 caracteres (que a votação descarta) contam como ∅.
        for pos in range(7):
            row = np.zeros(len(cats), dtype=int)
            for r in reads:
                ch = r[pos] if len(r) == 7 and r[pos] in col else GAP
                row[col[ch]] += 1
            items.append(row)
    return {"fleiss_kappa_posicao": fleiss_kappa(np.array(items)), "tracks_unanimes": unanimous / n_tracks,
            "tracks": n_tracks}


# 4. Rejeição por confiança: precisão, revocação, F1 ------------------------------------
def rejection_prf() -> pd.DataFrame:
    rej = pd.read_csv(EVAL / "crnn_rejeicao.csv")
    conf = pd.read_csv(EVAL / "testing_crnn_conf_images.csv", dtype={"expected": str, "recognized": str},
                       keep_default_na=False)
    g = conf.groupby(["track", "resolution"])
    trk = pd.DataFrame({"expected": g.expected.first(),
                        "recognized": g.recognized.apply(lambda r: position_vote(list(r))),
                        "confidence": g.confidence.mean()}).reset_index()
    out = []
    for _, row in rej.iterrows():
        d = conf if row.level == "imagem" else trk
        d = d[d.resolution == row.resolution]
        ok = d.expected == d.recognized
        acc = d.confidence >= row.threshold
        tp = (ok & acc).sum()
        p, r = tp / acc.sum(), tp / ok.sum()  # precisão = acurácia das aceitas; revocação = corretas preservadas
        out.append({**row.to_dict(), "precision": p, "recall": r, "f1": 2 * p * r / (p + r)})
    return pd.DataFrame(out)


# 6. Épocas e tempo de treino -----------------------------------------------------------
def training_logs() -> pd.DataFrame:
    rows = []
    for seed, log in [(42, "crnn_v2_train.log"), (7, "crnn_v2_seed7_train.log"), (123, "crnn_v2_seed123_train.log")]:
        secs = [float(s) for s in re.findall(r"; ([\d.]+)s\s*$", Path("outputs/logs", log).read_text(), re.M)]
        rows.append({"seed": seed, "epochs": len(secs), "total_min": sum(secs) / 60, "s_per_epoch": np.mean(secs)})
    return pd.DataFrame(rows)


# Tabelas e figuras para o texto -------------------------------------------------------
LABEL = {"crnn": "CRNN (proposta)", "gplpr": "GP\\_LPR (pré-treinado)", "easyocr": "EasyOCR", "tesseract": "Tesseract"}
TAB, FIG = Path("docs/latex/tabelas"), Path("docs/latex/figures")


def pc(x: float, nd: int = 1) -> str:
    return f"{100 * float(x):.{nd}f}".replace(".", ",")


def table(path: Path, caption: str, label: str, cols: str, head: str, rows: list[str], size: str = "") -> None:
    path.write_text(f"""% Gerado por scripts/analises_banca.py --latex — não editar à mão.
\\begin{{table}}[htbp]
\\centering
\\caption{{{caption}}}
\\label{{{label}}}
{size}\\begin{{tabular}}{{{cols}}}
\\toprule
{head}
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""", encoding="utf-8")
    print(f"escrito: {path}")


def write_latex() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    ci = pd.read_csv(EVAL / "banca_ic95.csv")
    rows = []
    for m in METHODS:
        for res in ["hr", "lr"]:
            cells = []
            for level in ["imagem", "track"]:
                r = ci[(ci.method == m) & (ci.resolution == res) & (ci.level == level)].iloc[0]
                cells.append(f"{pc(r.accuracy)} & [{pc(r.ci_low)}; {pc(r.ci_high)}]")
            rows.append(f"{LABEL[m] if res == 'hr' else ''} & {res.upper()} & {' & '.join(cells)} \\\\")
    table(TAB / "tab_ic95.tex",
          "Acurácia exata (\\%) no conjunto de teste com intervalo de confiança de 95\\%, obtido por \\textit{bootstrap} com \\num{2000} reamostragens de \\textit{tracks} inteiras.",
          "tab:ic95", "llrcrc",
          " & & \\multicolumn{2}{c}{Por imagem} & \\multicolumn{2}{c}{Por \\textit{track}} \\\\\n\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\nMétodo & Res. & Exato & IC 95\\% & Exato & IC 95\\% \\\\",
          rows)

    prf_t = pd.read_csv(EVAL / "banca_prf_caractere.csv")
    rows = []
    for m in METHODS:
        for res in ["hr", "lr"]:
            r = prf_t[(prf_t.method == m) & (prf_t.resolution == res)].iloc[0]
            vals = " & ".join(pc(r[k]) for k in ["macro_precision", "macro_recall", "macro_f1", "micro_precision", "micro_recall", "micro_f1"])
            rows.append(f"{LABEL[m] if res == 'hr' else ''} & {res.upper()} & {vals} \\\\")
    table(TAB / "tab_prf.tex",
          "Precisão (P), revocação (R) e F1-\\textit{score} por caractere (\\%) no conjunto de teste, por imagem, com médias \\textit{macro} e \\textit{micro} sobre os 36 caracteres.",
          "tab:prf", "llrrrrrr",
          " & & \\multicolumn{3}{c}{\\textit{Macro}} & \\multicolumn{3}{c}{\\textit{Micro}} \\\\\n\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\nMétodo & Res. & P & R & F1 & P & R & F1 \\\\",
          rows)

    pcar = pd.read_csv(EVAL / "banca_por_caractere.csv", keep_default_na=False)
    cols = [("crnn", "hr"), ("crnn", "lr"), ("gplpr", "hr"), ("gplpr", "lr"), ("easyocr", "hr"), ("tesseract", "hr")]
    rows = []
    for c in CHARS:
        sup = pcar[(pcar.char == c) & (pcar.method == "crnn") & (pcar.resolution == "hr")].support.iloc[0]
        vals = [pc(pcar[(pcar.char == c) & (pcar.method == m) & (pcar.resolution == r)].f1.iloc[0]) for m, r in cols]
        rows.append(f"{c} & {int(sup):,} & {' & '.join(vals)} \\\\".replace(",", "."))
    table(TAB / "tab_f1_caractere.tex",
          "F1-\\textit{score} (\\%) de cada caractere no conjunto de teste, por imagem. A coluna $n$ indica o número de ocorrências do caractere nos textos de referência de cada resolução. EasyOCR e Tesseract são mostrados apenas em HR, pois em LR quase não produzem leituras.",
          "tab:f1-caractere", "lrrrrrrr",
          " & & \\multicolumn{2}{c}{CRNN} & \\multicolumn{2}{c}{GP\\_LPR} & EasyOCR & Tesseract \\\\\n\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\nCaract. & $n$ & HR & LR & HR & LR & HR & HR \\\\",
          rows, size="\\footnotesize\n")

    rej = pd.read_csv(EVAL / "banca_rejeicao_prf.csv")
    rows = []
    for level, lname in [("imagem", "Imagem"), ("track", "\\textit{Track}")]:
        for res in ["hr", "lr"]:
            for i, (_, r) in enumerate(rej[(rej.level == level) & (rej.resolution == res)].iterrows()):
                first = f"{lname} & {res.upper()}" if i == 0 else " & "
                rows.append(f"{first} & {int(round(100 * r.target_coverage))}\\% & {pc(r.test_coverage)} & {pc(r.precision)} & {pc(r.recall)} & {pc(r.f1)} \\\\")
            if not (level == "track" and res == "lr"):
                rows.append("\\addlinespace")
    table(TAB / "tab_rejeicao_prf.tex",
          "Precisão, revocação e F1-\\textit{score} (\\%) da rejeição por confiança da CRNN no conjunto de teste. Uma leitura aceita conta como positivo verdadeiro se estiver correta. A precisão é a acurácia exata das leituras aceitas, e a revocação é a fração das leituras corretas que foram aceitas.",
          "tab:rejeicao-prf", "llrrrrr",
          "Nível & Res. & Cob.-alvo & Cobertura & P & R & F1 \\\\", rows, size="\\small\n")

    # Matriz de confusão (só erros), normalizada pela linha (ocorrências do caractere de referência).
    labels = CHARS + [GAP]
    cmap = LinearSegmentedColormap.from_list("azul", ["#ffffff", "#2a78d6", "#0d3d73"])
    for res in ["hr", "lr"]:
        cm = pd.read_csv(EVAL / f"banca_confusao_crnn_{res}.csv", keep_default_na=False)
        mat = np.zeros((len(labels), len(labels)))
        for r, h, v in cm.itertuples(index=False):
            mat[labels.index(r), labels.index(h)] += v
        total = mat.sum(1, keepdims=True)
        rate = np.divide(mat, total, out=np.zeros_like(mat), where=total > 0) * 100
        np.fill_diagonal(rate, np.nan)  # acertos omitidos: a figura mostra só as confusões
        rate[-1, :] = np.nan  # linha ∅ = inserções; sem total de referência
        fig, ax = plt.subplots(figsize=(4.6, 4.2))
        im = ax.imshow(rate, cmap=cmap, vmin=0, vmax=np.nanmax(rate))
        ax.set_xticks(range(len(labels)), labels, fontsize=6)
        ax.set_yticks(range(len(labels)), labels, fontsize=6)
        ax.set_xlabel("Caractere lido", fontsize=8)
        ax.set_ylabel("Caractere de referência", fontsize=8)
        ax.set_xticks(np.arange(-.5, len(labels)), minor=True)
        ax.set_yticks(np.arange(-.5, len(labels)), minor=True)
        ax.grid(which="minor", color="#e4e3de", lw=0.3)
        ax.tick_params(which="minor", length=0)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label("% das ocorrências\ndo caractere de referência", fontsize=7)
        cb.ax.tick_params(labelsize=7)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(FIG / f"fig_confusao_crnn_{res}.{ext}", dpi=200)
        plt.close(fig)
        print(f"escrito: {FIG}/fig_confusao_crnn_{res}.pdf")


def main() -> int:
    ci_rows, prf_rows, agr_rows, per_char = [], [], [], []
    for m in METHODS:
        d = load(m)
        for res in ["hr", "lr"]:
            di = d[d.resolution == res]
            dt = fused(di)
            for level, dd in [("imagem", di), ("track", dt)]:
                acc, lo, hi = bootstrap_ci(dd)
                ci_rows.append({"method": m, "resolution": res, "level": level, "accuracy": acc, "ci_low": lo, "ci_high": hi})
            cm = confusion(di)
            t, s = prf(cm)
            prf_rows.append({"method": m, "resolution": res, **s})
            per_char.append(t.assign(method=m, resolution=res))
            pd.DataFrame([{"ref": r, "hyp": h, "count": v} for (r, h), v in cm.items()]).sort_values(
                "count", ascending=False).to_csv(EVAL / f"banca_confusao_{m}_{res}.csv", index=False)
            agr_rows.append({"method": m, "resolution": res, **agreement(di)})
    for name, rows in [("ic95", ci_rows), ("prf_caractere", prf_rows), ("concordancia", agr_rows)]:
        pd.DataFrame(rows).to_csv(EVAL / f"banca_{name}.csv", index=False)
    pd.concat(per_char).to_csv(EVAL / "banca_por_caractere.csv", index=False)
    rejection_prf().to_csv(EVAL / "banca_rejeicao_prf.csv", index=False)
    training_logs().to_csv(EVAL / "banca_tempo_treino.csv", index=False)
    if "--latex" in sys.argv:
        write_latex()
    pd.set_option("display.width", 200, "display.precision", 4)
    for name in ["ic95", "prf_caractere", "concordancia", "rejeicao_prf", "tempo_treino"]:
        print(f"\n== {name}\n", pd.read_csv(EVAL / f"banca_{name}.csv").to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
