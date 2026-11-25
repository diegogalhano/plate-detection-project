#!/usr/bin/env python3
"""Métricas de reconhecimento de placas usadas em todos os experimentos do TCC.

Definições (todas sobre placas de 7 caracteres):
- exato: a sequência reconhecida é idêntica ao texto de referência;
- CER = (S + D + I) / N, com S, D, I pela distância de Levenshtein e N o
  número de caracteres de referência (somados sobre o conjunto);
- acurácia por caractere (posicional): fração das 7 posições em que o
  caractere reconhecido coincide com o de referência; posições ausentes
  na predição contam como erro;
- formato válido: a predição casa com a regex do layout Mercosul ou do
  layout brasileiro antigo.

A correção heurística (troca letra↔dígito por posição) é avaliada como
variante separada e nunca substitui o resultado bruto.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict

PATTERNS = {
    "mercosur": re.compile(r"^[A-Z]{3}[0-9][A-Z][0-9]{2}$"),
    "brazilian": re.compile(r"^[A-Z]{3}[0-9]{4}$"),
}
# L = letra, N = dígito
TEMPLATES = {"mercosur": "LLLNLNN", "brazilian": "LLLNNNN"}
TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "B": "8", "S": "5", "G": "6", "T": "7", "A": "4"}
TO_LETTER = {"0": "O", "1": "I", "2": "Z", "8": "B", "5": "S", "6": "G", "7": "T", "4": "A"}


def edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for i, char_left in enumerate(left, 1):
        current = [i]
        for j, char_right in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (char_left != char_right)))
        previous = current
    return previous[-1]


def positional_matches(expected: str, predicted: str) -> int:
    return sum(a == b for a, b in zip(expected, predicted))


def detect_layout(text: str) -> str:
    for layout, pattern in PATTERNS.items():
        if pattern.fullmatch(text):
            return layout
    return ""


def correct_by_template(text: str) -> str:
    """Troca letra↔dígito conforme o gabarito de posições (heurística).

    Sem conhecer o layout, testa os dois gabaritos e escolhe o que exige
    menos trocas; em empate, prefere o que já é válido. Predições com
    comprimento diferente de 7 são devolvidas sem alteração.
    """
    if len(text) != 7 or detect_layout(text):
        return text
    best = None
    for template in TEMPLATES.values():
        out, swaps, ok = [], 0, True
        for char, kind in zip(text, template):
            if kind == "N" and not char.isdigit():
                new = TO_DIGIT.get(char)
                swaps += 1
            elif kind == "L" and char.isdigit():
                new = TO_LETTER.get(char)
                swaps += 1
            else:
                new = char
            if new is None:
                ok = False
                break
            out.append(new)
        if ok and (best is None or swaps < best[0]):
            best = (swaps, "".join(out))
    return best[1] if best else text


def position_vote(predictions: list[str]) -> str:
    """Fusão por track: voto majoritário por posição entre leituras de 7 caracteres."""
    valid = [text for text in predictions if len(text) == 7]
    if not valid:
        return ""
    return "".join(Counter(text[i] for text in valid).most_common(1)[0][0] for i in range(7))


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    chars = sum(len(r["expected"]) for r in rows)
    dist = sum(edit_distance(r["expected"], r["recognized"]) for r in rows)
    pos = sum(positional_matches(r["expected"], r["recognized"]) for r in rows)
    out = {
        "n": n,
        "exact": sum(r["expected"] == r["recognized"] for r in rows),
        "accuracy": sum(r["expected"] == r["recognized"] for r in rows) / n,
        "cer": dist / chars,
        "char_accuracy": pos / chars,
        "valid_format": sum(bool(detect_layout(r["recognized"])) for r in rows) / n,
    }
    times = [float(r["time_ms"]) for r in rows if r.get("time_ms") not in (None, "")]
    if times:
        times.sort()
        out["time_ms_mean"] = sum(times) / len(times)
        out["time_ms_p95"] = times[min(len(times) - 1, int(0.95 * len(times)))]
    return out


def fuse_tracks(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["track"], row["resolution"])].append(row)
    fused = []
    for (track, resolution), frames in sorted(groups.items()):
        fused.append({
            "track": track, "layout": frames[0]["layout"], "resolution": resolution,
            "expected": frames[0]["expected"], "frames": len(frames),
            "recognized": position_vote([f["recognized"] for f in frames]),
        })
    return fused


def breakdown(rows: list[dict]) -> dict[tuple[str, str], dict]:
    """Métricas por (layout, resolução), com agregados 'all'."""
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        for layout in (row["layout"], "all"):
            for resolution in (row["resolution"], "all"):
                groups[(layout, resolution)].append(row)
    return {key: summarize(value) for key, value in sorted(groups.items())}
