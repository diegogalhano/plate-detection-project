#!/usr/bin/env python3
"""Gera as tabelas LaTeX e as figuras do Capítulo 4 a partir dos CSVs medidos.

Entradas: outputs/eval/<split>_summary_*.csv, <split>_*_images.csv,
outputs/ufpr_sr_crnn_v2_history.csv e data/UFPR-SR-plates/split.txt.
Saídas: docs/latex/tabelas/*.tex e docs/latex/figures/*.{pdf,png} (pasta enviada ao Overleaf).
Nenhum número é digitado à mão: tudo vem dos CSVs.
"""

from __future__ import annotations

import argparse
import glob
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ENGINE_ORDER = ["crnn", "gplpr", "easyocr", "tesseract"]
ENGINE_LABEL = {"crnn": "CRNN (proposta)", "gplpr": "GP\\_LPR (pré-treinado)",
                "easyocr": "EasyOCR", "tesseract": "Tesseract"}
ENGINE_PLAIN = {k: v.replace("\\_", "_") for k, v in ENGINE_LABEL.items()}
LAYOUT_LABEL = {"mercosur": "Mercosul", "brazilian": "Antiga (cinza)", "all": "Ambos"}
RES_LABEL = {"hr": "HR", "lr": "LR", "all": "Ambas"}
# Paleta categórica validada (skill dataviz, modo claro): slot 1 azul, slot 2 laranja.
COLORS = {"hr": "#2a78d6", "lr": "#eb6834"}
INK, MUTED, GRID = "#1f1f1e", "#5f5e58", "#e4e3de"


def pct(x: float, nd: int = 1) -> str:
    return f"{100 * float(x):.{nd}f}".replace(".", ",")


def milhar(n: int) -> str:
    return f"{int(n):,}".replace(",", ".")


def num(x: float, nd: int = 2) -> str:
    return f"{float(x):.{nd}f}".replace(".", ",")


def load_summary(split: str) -> pd.DataFrame:
    files = [f for f in glob.glob(f"outputs/eval/{split}_summary_*.csv") if "smoke" not in f and "tempo" not in f]
    frames = [pd.read_csv(f) for f in files]
    d = pd.concat(frames).drop_duplicates(["engine", "variant", "level", "layout", "resolution"], keep="last")
    d = d[d.engine.isin(ENGINE_ORDER)].copy()
    # O summary grava as métricas com 4 casas; arredondar de novo para 1 casa em % pode
    # errar a última casa (ex.: 10.083/20.025 = 50,35% virava 50,3). Recalcula-se a partir
    # dos CSVs por imagem, com precisão total, sempre que eles existirem.
    from scripts.plate_metrics import breakdown, fuse_tracks  # noqa: PLC0415
    cols = ["accuracy", "cer", "char_accuracy", "valid_format"]
    for engine in d.engine.unique():
        path = Path(f"outputs/eval/{split}_{engine}_images.csv")
        if not path.exists():
            continue
        rows = pd.read_csv(path, dtype=str, keep_default_na=False).to_dict("records")
        variants = {"bruto": rows, "corrigido": [{**r, "recognized": r["recognized_corrected"]} for r in rows]}
        for variant, vrows in variants.items():
            for level, level_rows in (("imagem", vrows), ("track", fuse_tracks(vrows))):
                for (layout, resolution), m in breakdown(level_rows).items():
                    sel = ((d.engine == engine) & (d.variant == variant) & (d.level == level)
                           & (d.layout == layout) & (d.resolution == resolution))
                    assert int(d.loc[sel, "exact"].iloc[0]) == m["exact"], (engine, variant, level, layout, resolution)
                    for c in cols:
                        d.loc[sel, c] = m[c]
    return d


def engines_in(d: pd.DataFrame) -> list[str]:
    return [e for e in ENGINE_ORDER if e in set(d.engine)]


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"escrito: {path}")


def table_dataset(out: Path) -> None:
    s = pd.read_csv("data/UFPR-SR-plates/split.txt", sep=";", header=None, names=["track", "plate", "split"])
    s["layout"] = s.track.str.split("/").str[2]
    order = ["training", "validation", "testing"]
    names = {"training": "Treino", "validation": "Validação", "testing": "Teste"}
    c = pd.crosstab(s.layout, s.split)[order]
    rows = []
    for layout in ["mercosur", "brazilian"]:
        vals = " & ".join(f"{c.loc[layout, k]:,}".replace(",", ".") for k in order)
        rows.append(f"{LAYOUT_LABEL[layout]} & {vals} & {c.loc[layout].sum():,} \\\\".replace(",", "."))
    tot = " & ".join(f"{c[k].sum():,}".replace(",", ".") for k in order)
    rows.append("\\midrule")
    rows.append(f"Total & {tot} & {c.values.sum():,} \\\\".replace(",", "."))
    pct = " & ".join(f"{100 * c[k].sum() / c.values.sum():.1f}\\%".replace(".", ",") for k in order)
    rows.append(f"Proporção & {pct} & 100\\% \\\\")
    write(out / "tab_dataset.tex", f"""% Gerado por scripts/make_report.py — não editar à mão.
\\begin{{table}}[htbp]
\\centering
\\caption{{Número de \\textit{{tracks}} do UFPR-SR-Plates por \\textit{{layout}} e por subconjunto da divisão oficial, definida pelos autores da base, com a proporção de cada subconjunto no total. Cada \\textit{{track}} contém 5 imagens de baixa resolução (LR) e 5 de alta resolução (HR).}}
\\label{{tab:dataset}}
\\begin{{tabular}}{{lrrrr}}
\\toprule
\\textit{{Layout}} & {' & '.join(names[k] for k in order)} & Total \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")


def table_overall(d: pd.DataFrame, split: str, out: Path) -> None:
    sel = d[(d.variant == "bruto") & (d.layout == "all")]
    rows = []
    for e in engines_in(sel):
        for r in ["hr", "lr"]:
            img = sel[(sel.engine == e) & (sel.level == "imagem") & (sel.resolution == r)].iloc[0]
            trk = sel[(sel.engine == e) & (sel.level == "track") & (sel.resolution == r)].iloc[0]
            name = ENGINE_LABEL[e] if r == "hr" else ""
            rows.append(f"{name} & {RES_LABEL[r]} & {pct(img.accuracy)} & {pct(img.cer)} & {pct(img.char_accuracy)} "
                        f"& {pct(trk.accuracy)} & {pct(trk.cer)} \\\\")
        rows.append("\\midrule")
    rows = rows[:-1]
    n_img = int(sel[(sel.level == "imagem") & (sel.resolution == "hr")].n.iloc[0])
    n_trk = int(sel[(sel.level == "track") & (sel.resolution == "hr")].n.iloc[0])
    split_pt = {"testing": "teste", "validation": "validação"}[split]
    write(out / f"tab_resultados_{split}.tex", f"""% Gerado por scripts/make_report.py — não editar à mão.
\\begin{{table}}[htbp]
\\centering
\\caption{{Desempenho dos métodos no conjunto de {split_pt} do UFPR-SR-Plates (\\textit{{layouts}} Mercosul e antigo). Por imagem: {n_img:,} imagens por resolução; por \\textit{{track}}: {n_trk:,} \\textit{{tracks}} por resolução, com votação majoritária em cada posição entre os 5 quadros. O GP\\_LPR é usado com os pesos pré-treinados na RodoSol-ALPR, sem ajuste fino. Valores em \\%.}}
\\label{{tab:resultados-{split}}}
\\begin{{tabular}}{{llrrrrr}}
\\toprule
 & & \\multicolumn{{3}}{{c}}{{Por imagem}} & \\multicolumn{{2}}{{c}}{{Por \\textit{{track}}}} \\\\
\\cmidrule(lr){{3-5}}\\cmidrule(lr){{6-7}}
Método & Res. & Exato & CER & Caract. & Exato & CER \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""".replace(f"{n_img:,}", f"{n_img:,}".replace(",", ".")).replace(f"{n_trk:,}", f"{n_trk:,}".replace(",", ".")))


def table_layout(d: pd.DataFrame, split: str, out: Path) -> None:
    sel = d[(d.variant == "bruto") & (d.layout != "all") & (d.resolution != "all")]
    rows = []
    for e in engines_in(sel):
        cells = []
        for level in ["imagem", "track"]:
            for layout in ["mercosur", "brazilian"]:
                for r in ["hr", "lr"]:
                    v = sel[(sel.engine == e) & (sel.level == level) & (sel.layout == layout) & (sel.resolution == r)]
                    cells.append(pct(v.accuracy.iloc[0]))
        rows.append(f"{ENGINE_LABEL[e]} & {' & '.join(cells)} \\\\")
    split_pt = {"testing": "teste", "validation": "validação"}[split]
    write(out / f"tab_layout_{split}.tex", f"""% Gerado por scripts/make_report.py — não editar à mão.
\\begin{{table}}[htbp]
\\centering
\\caption{{Acurácia exata (\\%) por \\textit{{layout}} e resolução no conjunto de {split_pt}. M: Mercosul; A: \\textit{{layout}} antigo (cinza).}}
\\label{{tab:layout-{split}}}
\\small
\\setlength{{\\tabcolsep}}{{4pt}}
\\begin{{tabular}}{{lrrrrrrrr}}
\\toprule
 & \\multicolumn{{4}}{{c}}{{Por imagem}} & \\multicolumn{{4}}{{c}}{{Por \\textit{{track}}}} \\\\
\\cmidrule(lr){{2-5}}\\cmidrule(lr){{6-9}}
Método & M-HR & M-LR & A-HR & A-LR & M-HR & M-LR & A-HR & A-LR \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")


def table_correction(d: pd.DataFrame, split: str, out: Path) -> None:
    sel = d[(d.layout == "all") & (d.resolution != "all")]
    rows = []
    for e in engines_in(sel):
        for r in ["hr", "lr"]:
            cells = []
            for level in ["imagem", "track"]:
                b = sel[(sel.engine == e) & (sel.level == level) & (sel.resolution == r) & (sel.variant == "bruto")].iloc[0]
                c = sel[(sel.engine == e) & (sel.level == level) & (sel.resolution == r) & (sel.variant == "corrigido")].iloc[0]
                delta = 100 * (c.accuracy - b.accuracy)
                cells += [pct(b.valid_format), pct(b.accuracy), pct(c.accuracy), f"{delta:+.2f}".replace(".", ",")]
            name = ENGINE_LABEL[e] if r == "hr" else ""
            rows.append(f"{name} & {RES_LABEL[r]} & {' & '.join(cells)} \\\\")
    split_pt = {"testing": "teste", "validation": "validação"}[split]
    write(out / f"tab_correcao_{split}.tex", f"""% Gerado por scripts/make_report.py — não editar à mão.
\\begin{{table}}[htbp]
\\centering
\\caption{{Efeito da correção heurística letra$\\leftrightarrow$dígito guiada pelo formato da placa no conjunto de {split_pt}. Válido: fração de leituras brutas que já obedecem a um dos formatos; $\\Delta$: variação da acurácia exata em pontos percentuais.}}
\\label{{tab:correcao-{split}}}
\\small
\\setlength{{\\tabcolsep}}{{3pt}}
\\begin{{tabular}}{{llrrrrrrrr}}
\\toprule
 & & \\multicolumn{{4}}{{c}}{{Por imagem (\\%)}} & \\multicolumn{{4}}{{c}}{{Por \\textit{{track}} (\\%)}} \\\\
\\cmidrule(lr){{3-6}}\\cmidrule(lr){{7-10}}
Método & Res. & Válido & Bruto & Corr. & $\\Delta$ & Válido & Bruto & Corr. & $\\Delta$ \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")


def table_confusions(split: str, engine: str, out: Path, k: int = 10) -> None:
    d = pd.read_csv(f"outputs/eval/{split}_{engine}_images.csv", dtype=str, keep_default_na=False)
    wrong = d[d.expected != d.recognized]
    counts = Counter()
    for a, b in zip(wrong.expected, wrong.recognized):
        if len(a) == len(b):
            counts.update((x, y) for x, y in zip(a, b) if x != y)
    total = sum(counts.values())
    length_err = (wrong.recognized.str.len() != 7).sum()
    rows = [f"{a} $\\rightarrow$ {b} & {n} & {pct(n / total)} \\\\" for (a, b), n in counts.most_common(k)]
    split_pt = {"testing": "teste", "validation": "validação"}[split]
    write(out / f"tab_confusoes_{engine}_{split}.tex", f"""% Gerado por scripts/make_report.py — não editar à mão.
\\begin{{table}}[htbp]
\\centering
\\caption{{As {k} substituições de caractere mais frequentes da {ENGINE_LABEL[engine]} no conjunto de {split_pt} (LR e HR), entre leituras erradas com 7 caracteres. Total de substituições: {milhar(total)}; leituras erradas com comprimento diferente de 7: {milhar(length_err)} de {milhar(len(wrong))}.}}
\\label{{tab:confusoes-{engine}}}
\\begin{{tabular}}{{lrr}}
\\toprule
Esperado $\\rightarrow$ lido & Ocorrências & \\% das substituições \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")


def table_mcnemar(split: str, out: Path, a: str = "crnn", b: str = "gplpr") -> None:
    """Teste de McNemar pareado (acerto exato) entre dois reconhecedores, por imagem e por track."""
    from scipy.stats import binomtest, chi2  # noqa: PLC0415
    from scripts.plate_metrics import fuse_tracks  # noqa: PLC0415

    def load(engine):
        d = pd.read_csv(f"outputs/eval/{split}_{engine}_images.csv", dtype=str, keep_default_na=False)
        return d.set_index("filename")

    da, db = load(a), load(b)
    if set(da.index) != set(db.index):
        raise ValueError(f"{a} e {b} não cobrem as mesmas imagens em {split}")
    db = db.loc[da.index]
    if not (da.expected == db.expected).all():
        raise ValueError("Textos de referência divergentes entre os CSVs")

    def fused(d):
        rows = d.reset_index()[["track", "layout", "resolution", "expected", "recognized"]].to_dict("records")
        return pd.DataFrame(fuse_tracks(rows)).set_index(["track", "resolution"])

    fa, fb = fused(da), fused(db)
    fb = fb.loc[fa.index]
    lines, csv_rows = [], []
    for res in ["hr", "lr"]:
        for level, (xa, xb) in [("Imagem", (da, db)), ("\\textit{Track}", (fa, fb))]:
            if level == "Imagem":
                ma, mb = xa.resolution == res, xb.resolution == res
            else:
                ma = mb = xa.index.get_level_values("resolution") == res
            ok_a = (xa[ma].expected == xa[ma].recognized).to_numpy()
            ok_b = (xb[mb].expected == xb[mb].recognized).to_numpy()
            n11, n10 = int((ok_a & ok_b).sum()), int((ok_a & ~ok_b).sum())
            n01, n00 = int((~ok_a & ok_b).sum()), int((~ok_a & ~ok_b).sum())
            disc = n10 + n01
            stat = (abs(n10 - n01) - 1) ** 2 / disc if disc else 0.0
            p_chi = float(chi2.sf(stat, 1))
            p_exact = float(binomtest(n10, disc, 0.5).pvalue) if disc else 1.0
            p_txt = "$<0{,}001$" if p_exact < 0.001 else num(p_exact, 3)
            k = lambda v: f"{v:,}".replace(",", ".")
            lines.append(f"{RES_LABEL[res] if level == 'Imagem' else ''} & {level} & {k(len(ok_a))} & {k(n11)} & {k(n10)} & {k(n01)} & {k(n00)} "
                         f"& {num(stat, 1)} & {p_txt} \\\\")
            csv_rows.append({"split": split, "a": a, "b": b, "resolution": res, "level": "image" if level == "Imagem" else "track",
                             "n": len(ok_a), "both_right": n11, "only_a": n10, "only_b": n01, "both_wrong": n00,
                             "chi2_cc": stat, "p_chi2": p_chi, "p_exact": p_exact})
    pd.DataFrame(csv_rows).to_csv(f"outputs/eval/{split}_mcnemar_{a}_{b}.csv", index=False)
    print(f"escrito: outputs/eval/{split}_mcnemar_{a}_{b}.csv")
    split_pt = {"testing": "teste", "validation": "validação"}[split]
    write(out / f"tab_mcnemar_{split}.tex", f"""% Gerado por scripts/make_report.py — não editar à mão.
\\begin{{table}}[htbp]
\\centering
\\caption{{Teste de McNemar pareado entre a {ENGINE_LABEL[a]} e o {ENGINE_LABEL[b]} no conjunto de {split_pt}, sobre o acerto exato de cada imagem (ou \\textit{{track}} após a votação). Só A: acertos apenas da {ENGINE_PLAIN[a].split(' (')[0]}; só B: acertos apenas do {ENGINE_LABEL[b].split(' (')[0]}. $\\chi^2$ com correção de continuidade; valor-$p$ do teste exato (binomial bilateral).}}
\\label{{tab:mcnemar-{split}}}
\\begin{{tabular}}{{llrrrrrrr}}
\\toprule
Res. & Nível & $n$ & Ambos & Só A & Só B & Nenhum & $\\chi^2$ & $p$ \\\\
\\midrule
{chr(10).join(lines)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")


SEED_HISTORY = {42: "outputs/ufpr_sr_crnn_v2_history.csv", 7: "outputs/logs/crnn_v2_seed7_history.csv",
                123: "outputs/logs/crnn_v2_seed123_history.csv"}


def table_seeds(out: Path) -> None:
    """Variabilidade da CRNN entre sementes (validação e teste). Semente 42 = modelo principal."""
    def summary(split, seed):
        if seed == 42:
            d = load_summary(split)
        else:
            files = glob.glob(f"outputs/eval/seeds/{split}_summary_seed{seed}_crnn.csv")
            if not files:
                return None
            d = pd.read_csv(files[0])
        d = d[(d.engine == "crnn") & (d.variant == "bruto") & (d.layout == "all")]
        return {(lv, r): float(d[(d.level == lv) & (d.resolution == r)].accuracy.iloc[0])
                for lv in ["imagem", "track"] for r in ["hr", "lr"]}

    seeds = [s for s in SEED_HISTORY if summary("validation", s) and summary("testing", s)]
    if len(seeds) < 2:
        print("sementes extras ainda não avaliadas; tabela de sementes omitida")
        return
    rows, csv_rows = [], []
    epochs = []
    for s in seeds:
        h = pd.read_csv(SEED_HISTORY[s])
        epochs.append(int(h.loc[((h.val_hr_exact + h.val_lr_exact) / 2).idxmax(), "epoch"]))
    rows.append("Época selecionada & " + " & ".join(str(e) for e in epochs) + " & -- \\\\")
    rows.append("\\midrule")
    for split, split_pt in [("validation", "Validação"), ("testing", "Teste")]:
        sums = {s: summary(split, s) for s in seeds}
        for lv, lv_pt in [("imagem", "imagem"), ("track", "\\textit{track}")]:
            for r in ["hr", "lr"]:
                vals = pd.Series([sums[s][(lv, r)] for s in seeds])
                label = f"{split_pt}, {RES_LABEL[r]}, por {lv_pt}"
                rows.append(f"{label} & " + " & ".join(pct(v) for v in vals)
                            + f" & {pct(vals.mean())} $\\pm$ {pct(vals.std(ddof=1))} \\\\")
                csv_rows.append({"split": split, "level": lv, "resolution": r,
                                 **{f"seed{s}": v for s, v in zip(seeds, vals)},
                                 "mean": vals.mean(), "std": vals.std(ddof=1)})
        rows.append("\\midrule")
    rows = rows[:-1]
    pd.DataFrame(csv_rows).to_csv("outputs/eval/crnn_sementes.csv", index=False)
    print("escrito: outputs/eval/crnn_sementes.csv")
    cols = " & ".join(f"{s}" + (" (principal)" if s == 42 else "") for s in seeds)
    write(out / "tab_sementes.tex", f"""% Gerado por scripts/make_report.py — não editar à mão.
\\begin{{table}}[htbp]
\\centering
\\caption{{Acurácia exata (\\%) da CRNN treinada com {len(seeds)} sementes aleatórias, mesmo comando de treino e mesma seleção pela validação. Média $\\pm$ desvio-padrão (DP) amostral. O modelo principal (semente 42) é fixado antes do treino das demais sementes.}}
\\label{{tab:sementes}}
\\begin{{tabular}}{{l{'r' * len(seeds)}r}}
\\toprule
 & \\multicolumn{{{len(seeds)}}}{{c}}{{Semente}} & \\\\
\\cmidrule(lr){{2-{len(seeds) + 1}}}
 & {cols} & Média $\\pm$ DP \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")


def table_time(out: Path) -> None:
    """Tempo por imagem medido em rodada dedicada (máquina sem outras cargas)."""
    files = sorted(glob.glob("outputs/eval/validation_summary_tempo_*.csv"))
    if not files:
        print("sem medição de tempo dedicada (outputs/eval/validation_summary_tempo_*.csv); tabela omitida")
        return
    d = pd.concat(pd.read_csv(f) for f in files)
    d = d[(d.variant == "bruto") & (d.level == "imagem") & (d.layout == "all") & (d.resolution == "all")]
    rows = [f"{ENGINE_LABEL[e]} & {num(r.time_ms_mean)} & {num(r.time_ms_p95)} & {num(1000 / r.time_ms_mean, 0)} \\\\"
            for e in ENGINE_ORDER for _, r in d[d.engine == e].iterrows()]
    n = int(d.n.iloc[0])
    write(out / "tab_tempo.tex", f"""% Gerado por scripts/make_report.py — não editar à mão.
\\begin{{table}}[htbp]
\\centering
\\caption{{Tempo de reconhecimento por imagem, medido em {milhar(n)} imagens da validação, incluindo a leitura do arquivo, o pré-processamento e a inferência, com \\textit{{batch}} unitário. Percentil 95: tempo abaixo do qual ficam 95\\% das medições. O Tesseract é executado na CPU, e os demais métodos, na GPU NVIDIA RTX 3060 de 12~GB.}}
\\label{{tab:tempo}}
\\begin{{tabular}}{{lrrr}}
\\toprule
Método & Médio (ms) & Percentil 95 (ms) & Imagens/s \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")


def style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_accuracy(d: pd.DataFrame, split: str, out: Path) -> None:
    sel = d[(d.variant == "bruto") & (d.layout == "all")]
    engines = engines_in(sel)
    # Um arquivo por painel (subfiguras (a) e (b) no LaTeX, pacote subcaption).
    width = 0.38
    for panel, level in [("a", "imagem"), ("b", "track")]:
        fig, ax = plt.subplots(figsize=(4.6, 3.6))
        for i, r in enumerate(["hr", "lr"]):
            vals = [100 * sel[(sel.engine == e) & (sel.level == level) & (sel.resolution == r)].accuracy.iloc[0] for e in engines]
            xs = [j + (i - 0.5) * (width + 0.02) for j in range(len(engines))]
            bars = ax.bar(xs, vals, width, color=COLORS[r], label=RES_LABEL[r], edgecolor="white", linewidth=1)
            for x, v in zip(xs, vals):
                ax.text(x, v + 1.2, f"{v:.1f}".replace(".", ","), ha="center", va="bottom", fontsize=8, color=INK)
        ax.set_xticks(range(len(engines)), [ENGINE_PLAIN[e].replace(" (", "\n(") for e in engines], fontsize=8.5, color=INK)
        style(ax)
        ax.set_ylabel("Acurácia exata (%)", color=INK)
        ax.set_ylim(0, 100)
        ax.legend(frameon=False, loc="upper right", fontsize=9)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(out / f"fig_acuracia_{split}_{panel}.{ext}", dpi=200)
        plt.close(fig)
        print(f"escrito: {out}/fig_acuracia_{split}_{panel}.pdf")


def fig_training(out: Path) -> None:
    # Um arquivo por painel (subfiguras (a) e (b) no LaTeX, pacote subcaption).
    h = pd.read_csv("outputs/ufpr_sr_crnn_v2_history.csv")
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.plot(h.epoch, h.train_loss, color=COLORS["hr"], lw=2, label="Treino")
    ax.plot(h.epoch, h.val_ctc_loss, color=COLORS["lr"], lw=2, label="Validação")
    ax.set_ylabel("Perda CTC", color=INK)
    ax.set_xlabel("Época", color=INK)
    ax.legend(frameon=False, fontsize=9)
    panels = [("a", fig, ax)]
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.plot(h.epoch, 100 * h.val_hr_exact, color=COLORS["hr"], lw=2, label="HR")
    ax.plot(h.epoch, 100 * h.val_lr_exact, color=COLORS["lr"], lw=2, label="LR")
    best = h.loc[((h.val_hr_exact + h.val_lr_exact) / 2).idxmax()]
    ax.axvline(best.epoch, color=MUTED, lw=1, ls="--")
    ax.text(best.epoch - 0.5, 4, f"época selecionada ({int(best.epoch)})", ha="right", fontsize=8, color=MUTED)
    ax.set_ylabel("Acurácia exata na validação (%)", color=INK)
    ax.set_xlabel("Época", color=INK)
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    panels.append(("b", fig, ax))
    for panel, fig, ax in panels:
        style(ax)
        ax.xaxis.grid(False)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(out / f"fig_crnn_treino_{panel}.{ext}", dpi=200)
        plt.close(fig)
        print(f"escrito: {out}/fig_crnn_treino_{panel}.pdf")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["validation", "testing"], default="testing")
    args = parser.parse_args()
    tables, figures = Path("docs/latex/tabelas"), Path("docs/latex/figures")
    figures.mkdir(parents=True, exist_ok=True)
    d = load_summary(args.split)
    print(f"motores encontrados ({args.split}): {engines_in(d)}")
    table_dataset(tables)
    table_overall(d, args.split, tables)
    table_layout(d, args.split, tables)
    table_correction(d, args.split, tables)
    table_confusions(args.split, "crnn", tables)
    table_mcnemar(args.split, tables)
    table_seeds(tables)
    table_time(tables)
    fig_accuracy(d, args.split, figures)
    fig_training(figures)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
