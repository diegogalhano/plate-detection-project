#!/usr/bin/env python3
"""Avaliação unificada de reconhecedores de placa no UFPR-SR-Plates.

Todos os motores recebem as mesmas imagens (recortes do dataset) e são
medidos com as mesmas métricas (scripts/plate_metrics.py), por layout ×
resolução, por imagem e com fusão por track, com e sem correção heurística.

Padrão: split de VALIDAÇÃO. Use --split testing apenas uma vez, depois de
congelar todas as escolhas (modelo, pré-processamento, heurísticas).

Exemplo:
  python scripts/evaluate_recognizers.py --engines gplpr crnn --split validation
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from pathlib import Path

import cv2
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.plate_metrics import breakdown, correct_by_template, fuse_tracks  # noqa: E402
from scripts.train_mercosul_ocr import LAYOUT_CHOICES, normalize_plate, read_split_samples  # noqa: E402

ALLOWED = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


class GPLPREngine:
    name = "gplpr"

    def __init__(self, weights: Path, device):
        sys.path.insert(0, str(PROJECT_ROOT / "third_party" / "gplpr"))
        from models import make  # noqa: PLC0415
        from scripts.compare_gplpr_tesseract import decode_gplpr, preprocess_gplpr  # noqa: PLC0415
        self.pre, self.decode, self.device = preprocess_gplpr, decode_gplpr, device
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
        self.model = make(checkpoint["model"], load_model=True).to(device).eval()

    @torch.inference_mode()
    def read(self, path: Path) -> str:
        tensor = self.pre(cv2.imread(str(path))).unsqueeze(0).to(self.device)
        _, logits, _ = self.model(tensor)
        return self.decode(logits[0].cpu())


class CRNNEngine:
    name = "crnn"

    def __init__(self, weights: Path, device):
        from scripts.train_mercosul_ocr import CHARSET, CRNN, greedy_decode, preprocess_image  # noqa: PLC0415
        checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
        if checkpoint.get("charset") != CHARSET:
            raise ValueError("Checkpoint CRNN com alfabeto incompatível")
        self.model = CRNN(len(CHARSET) + 1)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.to(device).eval()
        self.pre, self.decode, self.device = preprocess_image, greedy_decode, device
        self.checkpoint_info = {k: v for k, v in checkpoint.items() if k != "model_state"}

    @torch.inference_mode()
    def read(self, path: Path) -> str:
        image = torch.from_numpy(self.pre(path)).float().div(255).unsqueeze(0).unsqueeze(0).to(self.device)
        return self.decode(self.model(image))[0]


class TesseractEngine:
    name = "tesseract"

    def __init__(self, *_):
        import pytesseract  # noqa: PLC0415
        pytesseract.get_tesseract_version()
        self.tess = pytesseract
        self.config = f"--psm 7 -c tessedit_char_whitelist={ALLOWED}"

    def read(self, path: Path) -> str:
        return normalize_plate(self.tess.image_to_string(cv2.imread(str(path)), config=self.config))


class EasyOCREngine:
    name = "easyocr"

    def __init__(self, _weights, device):
        import easyocr  # noqa: PLC0415
        self.reader = easyocr.Reader(["en"], gpu=device.type == "cuda", verbose=False)

    def read(self, path: Path) -> str:
        detections = self.reader.readtext(cv2.imread(str(path)), allowlist=ALLOWED, detail=1, paragraph=False)
        # Remove apenas as caixas "BRASIL"/"BR" da faixa Mercosul (mesmo filtro do baseline anterior).
        return normalize_plate("".join(d[1] for d in detections if normalize_plate(d[1]) not in {"BRASIL", "BR"}))


ENGINES = {"gplpr": GPLPREngine, "crnn": CRNNEngine, "tesseract": TesseractEngine, "easyocr": EasyOCREngine}


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=Path("data/UFPR-SR-plates"))
    parser.add_argument("--split", choices=["validation", "testing"], default="validation")
    parser.add_argument("--layouts", choices=sorted(LAYOUT_CHOICES), default="both")
    parser.add_argument("--engines", nargs="+", choices=sorted(ENGINES), default=["gplpr", "crnn"])
    parser.add_argument("--gplpr-weights", type=Path, default=Path("weights/gplpr_pretrained/Rodosol.pth"))
    parser.add_argument("--crnn-weights", type=Path, default=Path("weights/ufpr_sr_crnn_v2.pt"))
    parser.add_argument("--limit-tracks", type=int, default=0, help="0 = todas as tracks do split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/eval"))
    parser.add_argument("--tag", default="", help="Sufixo opcional para os arquivos de saída")
    args = parser.parse_args()

    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    samples = read_split_samples(args.dataset, args.split, LAYOUT_CHOICES[args.layouts])
    if args.limit_tracks > 0:
        tracks = sorted({s["track"] for s in samples})
        keep = set(random.Random(args.seed).sample(tracks, min(args.limit_tracks, len(tracks))))
        samples = [s for s in samples if s["track"] in keep]
    print(f"split={args.split}; layouts={args.layouts}; {len(samples)} imagens; "
          f"{len({s['track'] for s in samples})} tracks; dispositivo={device}", flush=True)

    tag = f"_{args.tag}" if args.tag else ""
    summary_rows = []
    for engine_name in args.engines:
        weights = {"gplpr": args.gplpr_weights, "crnn": args.crnn_weights}.get(engine_name)
        engine = ENGINES[engine_name](weights, device)
        if hasattr(engine, "checkpoint_info"):
            print(f"[{engine_name}] checkpoint: {engine.checkpoint_info}", flush=True)
        engine.read(args.dataset / samples[0]["filename"])  # aquecimento (não cronometrado)
        rows = []
        start_all = time.perf_counter()
        for i, sample in enumerate(samples, 1):
            path = args.dataset / sample["filename"]
            sync(device)
            t0 = time.perf_counter()
            raw = engine.read(path)
            sync(device)
            elapsed_ms = (time.perf_counter() - t0) * 1000
            rows.append({
                "engine": engine_name, "filename": sample["filename"], "track": sample["track"],
                "split": sample["split"], "layout": sample["layout"], "resolution": sample["resolution"],
                "expected": sample["plate"], "recognized": raw,
                "recognized_corrected": correct_by_template(raw), "time_ms": f"{elapsed_ms:.3f}",
            })
            if i % 2000 == 0 or i == len(samples):
                print(f"[{engine_name}] {i}/{len(samples)} ({time.perf_counter() - start_all:.0f}s)", flush=True)

        write_csv(args.output_dir / f"{args.split}_{engine_name}{tag}_images.csv", rows)
        corrected = [{**r, "recognized": r["recognized_corrected"]} for r in rows]
        variants = {"bruto": rows, "corrigido": corrected}
        for variant, vrows in variants.items():
            for level, level_rows in (("imagem", vrows), ("track", fuse_tracks(vrows))):
                for (layout, resolution), m in breakdown(level_rows).items():
                    summary_rows.append({
                        "engine": engine_name, "variant": variant, "level": level,
                        "layout": layout, "resolution": resolution, "n": m["n"], "exact": m["exact"],
                        "accuracy": f"{m['accuracy']:.4f}", "cer": f"{m['cer']:.4f}",
                        "char_accuracy": f"{m['char_accuracy']:.4f}", "valid_format": f"{m['valid_format']:.4f}",
                        "time_ms_mean": f"{m['time_ms_mean']:.3f}" if "time_ms_mean" in m else "",
                        "time_ms_p95": f"{m['time_ms_p95']:.3f}" if "time_ms_p95" in m else "",
                    })
        for r in summary_rows:
            if r["engine"] == engine_name and r["layout"] == "all" and r["variant"] == "bruto":
                print(f"  {engine_name} {r['level']:6s} {r['resolution']:3s}: exato {float(r['accuracy']):.2%} "
                      f"CER {float(r['cer']):.2%} caract. {float(r['char_accuracy']):.2%} "
                      f"{('t=' + r['time_ms_mean'] + ' ms') if r['time_ms_mean'] else ''}", flush=True)

    summary_path = args.output_dir / f"{args.split}_summary{tag}_{'_'.join(args.engines)}.csv"
    write_csv(summary_path, summary_rows)
    print(f"Resumo: {summary_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
