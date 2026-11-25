#!/usr/bin/env python3
"""Reconhece o texto de placas veiculares a partir de recortes da placa (CRNN v2).

Entrada: um ou mais caminhos, cada um podendo ser
- uma imagem de placa recortada;
- uma pasta de imagens (cada imagem é lida isoladamente);
- com --track, uma pasta de track: vários quadros do mesmo veículo, cuja
  leitura é fundida por voto majoritário por posição. Se os nomes dos
  arquivos começarem por "hr-" ou "lr-" (convenção do UFPR-SR-Plates), os
  quadros de cada resolução são fundidos separadamente.

Saída: CSV por imagem (arquivo, leitura, layout_detectado, formato_valido,
confianca, tempo_ms) e, com --track, um segundo CSV com a leitura fundida de
cada track. layout_detectado é "mercosul", "antiga" ou "invalido", conforme
as expressões regulares dos dois layouts. A confiança é a média, sobre os
caracteres emitidos, da probabilidade máxima (softmax) no passo em que cada
caractere foi emitido. tempo_ms inclui leitura do arquivo, pré-processamento,
inferência e decodificação, com batch 1.

A correção heurística letra↔dígito (--corrigir) é opcional e vai para uma
coluna separada (leitura_corrigida); a leitura bruta nunca é alterada.

Exemplos:
  python scripts/reconhecer.py placa.png
  python scripts/reconhecer.py pasta_de_placas/ --saida outputs/leituras.csv
  python scripts/reconhecer.py track_01/ track_02/ --track --corrigir
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.plate_metrics import correct_by_template, detect_layout, position_vote  # noqa: E402
from scripts.train_mercosul_ocr import CHARSET, CRNN, ID_TO_CHAR, preprocess_image  # noqa: E402

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
LAYOUT_NAMES = {"mercosur": "mercosul", "brazilian": "antiga", "": "invalido"}


def layout_name(text: str) -> str:
    return LAYOUT_NAMES[detect_layout(text)]


def list_images(folder: Path, recursive: bool) -> list[Path]:
    pattern = "**/*" if recursive else "*"
    return sorted(p for p in folder.glob(pattern) if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def track_key(path: Path) -> tuple[str, str]:
    """Agrupa quadros por pasta e, se houver, pelo prefixo hr-/lr- do nome."""
    prefix = path.name.split("-", 1)[0].lower()
    return str(path.parent), prefix if prefix in {"hr", "lr"} else ""


class Recognizer:
    def __init__(self, weights: Path, device: torch.device):
        checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
        if checkpoint.get("charset") != CHARSET:
            raise ValueError(f"Checkpoint com alfabeto incompatível: {weights}")
        self.model = CRNN(len(CHARSET) + 1)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.to(device).eval()
        self.device = device

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    @torch.inference_mode()
    def read(self, path: Path) -> tuple[str, float, float]:
        """Devolve (leitura, confiança média, tempo em ms)."""
        self._sync()
        start = time.perf_counter()
        image = torch.from_numpy(preprocess_image(path)).float().div(255)[None, None].to(self.device)
        probs = self.model(image)[0].softmax(-1)
        best_prob, best_id = probs.max(-1)
        best_prob, best_id = best_prob.cpu().tolist(), best_id.cpu().tolist()
        chars, confs, previous = [], [], 0
        for token, prob in zip(best_id, best_prob):
            if token != 0 and token != previous:
                chars.append(ID_TO_CHAR[token])
                confs.append(prob)
            previous = token
        self._sync()
        elapsed_ms = (time.perf_counter() - start) * 1000
        return "".join(chars), (sum(confs) / len(confs) if confs else 0.0), elapsed_ms


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("entradas", nargs="+", type=Path, help="Imagens e/ou pastas de imagens")
    parser.add_argument("--track", action="store_true", help="Funde as leituras de cada pasta (track) por voto por posição")
    parser.add_argument("--recursivo", action="store_true", help="Procura imagens também nas subpastas")
    parser.add_argument("--corrigir", action="store_true", help="Acrescenta a coluna leitura_corrigida (heurística letra↔dígito)")
    parser.add_argument("--pesos", type=Path, default=PROJECT_ROOT / "weights" / "ufpr_sr_crnn_v2.pt")
    parser.add_argument("--saida", type=Path, default=Path("outputs/reconhecimento.csv"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    images: list[Path] = []
    for entry in args.entradas:
        if entry.is_dir():
            images.extend(list_images(entry, args.recursivo))
        elif entry.is_file() and entry.suffix.lower() in IMAGE_SUFFIXES:
            images.append(entry)
        else:
            print(f"Ignorado (não é imagem nem pasta): {entry}", file=sys.stderr)
    if not images:
        print("Nenhuma imagem encontrada.", file=sys.stderr)
        return 2

    use_cuda = args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA indisponível.", file=sys.stderr)
        return 2
    device = torch.device("cuda" if use_cuda else "cpu")
    try:
        recognizer = Recognizer(args.pesos, device)
        recognizer.read(images[0])  # aquecimento (não entra no tempo reportado)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Falha ao carregar o modelo ou ler a imagem: {exc}", file=sys.stderr)
        return 2

    rows = []
    for path in images:
        try:
            text, conf, ms = recognizer.read(path)
        except ValueError as exc:  # imagem ilegível
            print(f"Aviso: {exc}", file=sys.stderr)
            text, conf, ms = "", 0.0, 0.0
        row = {
            "arquivo": str(path), "leitura": text, "layout_detectado": layout_name(text),
            "formato_valido": int(bool(detect_layout(text))), "confianca": f"{conf:.4f}", "tempo_ms": f"{ms:.2f}",
        }
        if args.corrigir:
            row["leitura_corrigida"] = correct_by_template(text)
        rows.append(row)
    write_csv(args.saida, rows)

    valid = sum(r["formato_valido"] for r in rows)
    mean_ms = sum(float(r["tempo_ms"]) for r in rows) / len(rows)
    print(f"{len(rows)} imagens; formato válido em {valid} ({valid / len(rows):.1%}); "
          f"{mean_ms:.2f} ms/imagem ({device.type})")
    print(f"Leituras por imagem: {args.saida}")

    if args.track:
        groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for row in rows:
            groups[track_key(Path(row["arquivo"]))].append(row)
        track_rows = []
        for (folder, resolution), frames in sorted(groups.items()):
            fused = position_vote([f["leitura"] for f in frames])
            track_row = {
                "track": folder, "resolucao": resolution or "-", "quadros": len(frames),
                "leitura_fundida": fused, "layout_detectado": layout_name(fused),
                "formato_valido": int(bool(detect_layout(fused))),
                "confianca_media": f"{sum(float(f['confianca']) for f in frames) / len(frames):.4f}",
            }
            if args.corrigir:
                track_row["leitura_corrigida"] = correct_by_template(fused)
            track_rows.append(track_row)
        track_path = args.saida.with_name(f"{args.saida.stem}_tracks.csv")
        write_csv(track_path, track_rows)
        print(f"{len(track_rows)} grupos de track; leituras fundidas: {track_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
