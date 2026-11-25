#!/usr/bin/env python3
"""Compare pretrained GP_LPR and Tesseract on UFPR-SR-Plates validation crops."""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "third_party" / "gplpr"))

from models import make as make_gplpr  # noqa: E402
from scripts.ocr_baseline import edit_distance, limit_tracks, normalize, read_split_labels  # noqa: E402


ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


def preprocess_gplpr(image: np.ndarray) -> torch.Tensor:
    """Match GP_LPR's RodoSol test wrapper: RGB, gray padding, bicubic 96x32."""
    height, width = image.shape[:2]
    min_ratio, max_ratio = 2.85, 3.15
    ratio = width / height
    border_w = border_h = 0
    if ratio < min_ratio:
        while ratio < min_ratio:
            border_w += 1
            ratio = (width + border_w) / height
    elif ratio > max_ratio:
        while ratio > max_ratio:
            border_h += 1
            ratio = width / (height + border_h)
    border_w //= 2
    border_h //= 2

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if border_w or border_h:
        rgb = cv2.copyMakeBorder(
            rgb, border_h, border_h, border_w, border_w,
            cv2.BORDER_CONSTANT, value=(127, 127, 127),
        )
    resized = Image.fromarray(rgb).resize((96, 32), Image.Resampling.BICUBIC)
    array = np.asarray(resized, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1)


def decode_gplpr(logits: torch.Tensor) -> str:
    # GP_LPR's converter prepends '-' at class 0 and omits blank predictions.
    indexes = logits.argmax(dim=1).tolist()
    return "".join(ALPHABET[index - 1] for index in indexes if index > 0)


def read_tesseract(image: np.ndarray, pytesseract) -> str:
    config = f"--psm 7 -c tessedit_char_whitelist={ALLOWLIST}"
    return normalize(pytesseract.image_to_string(image, config=config))


def summarize(rows: list[dict[str, str]], strategy: str) -> None:
    expected = [row["expected"] for row in rows]
    predicted = [row[f"{strategy}_prediction"] for row in rows]
    exact = sum(pred == truth for pred, truth in zip(predicted, expected))
    distance = sum(edit_distance(truth, pred) for pred, truth in zip(predicted, expected))
    character_total = sum(len(truth) for truth in expected)
    char_approx = max(0, character_total - distance) / character_total
    print(
        f"{strategy}: placas completas {exact}/{len(rows)} ({exact / len(rows):.1%}); "
        f"caracteres aprox. {char_approx:.1%}; "
        f"distância média {distance / len(rows):.2f}"
    )

    tracks: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        tracks[row["track"]].append(row)
    exact_tracks = 0
    for frames in tracks.values():
        expected_text = frames[0]["expected"]
        votes: list[Counter[str]] = [Counter() for _ in range(7)]
        for frame in frames:
            prediction = frame[f"{strategy}_prediction"]
            if len(prediction) == 7:
                for position, char in enumerate(prediction):
                    votes[position][char] += 1
        fused = "".join(vote.most_common(1)[0][0] if vote else "" for vote in votes)
        exact_tracks += fused == expected_text
    print(f"{strategy}: sequências exatas após votação {exact_tracks}/{len(tracks)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/UFPR-SR-plates"))
    parser.add_argument("--limit", type=int, default=10, help="Número de sequências (0=todas)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--weights", type=Path,
        default=Path("weights/gplpr_pretrained/Rodosol.pth"),
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path("outputs/ufpr_sr_validation_gplpr_tesseract.csv"),
    )
    args = parser.parse_args()

    if args.limit < 0:
        parser.error("--limit deve ser zero ou um inteiro positivo")
    if not args.weights.is_file():
        print(f"Pesos GP_LPR não encontrados: {args.weights}", file=sys.stderr)
        return 2

    try:
        import pytesseract
        pytesseract.get_tesseract_version()
    except Exception as exc:
        print(f"Tesseract/pytesseract indisponível: {exc}", file=sys.stderr)
        return 2

    samples, _ = read_split_labels(args.dataset, split="validation", resolution="hr")
    available_tracks = len({sample["track"] for sample in samples})
    samples = limit_tracks(samples, args.limit, args.seed)
    if not samples:
        print("Nenhuma amostra HR Mercosul encontrada na validação.", file=sys.stderr)
        return 2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # weights_only avoids unpickling arbitrary Python objects from downloaded weights.
    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
    model = make_gplpr(checkpoint["model"], load_model=True).to(device).eval()
    rows: list[dict[str, str]] = []

    for index, sample in enumerate(samples, 1):
        image_path = args.dataset / sample["filename"]
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"Imagem não pôde ser aberta: {image_path}", file=sys.stderr)
            continue
        tensor = preprocess_gplpr(image).unsqueeze(0).to(device)
        with torch.inference_mode():
            _, logits, _ = model(tensor)
        gplpr_prediction = decode_gplpr(logits[0].cpu())
        tesseract_prediction = read_tesseract(image, pytesseract)
        rows.append({
            "filename": sample["filename"],
            "track": sample["track"],
            "expected": sample["plate"],
            "gplpr_prediction": gplpr_prediction,
            "gplpr_edit_distance": str(edit_distance(sample["plate"], gplpr_prediction)),
            "gplpr_exact": str(gplpr_prediction == sample["plate"]),
            "tesseract_prediction": tesseract_prediction,
            "tesseract_edit_distance": str(edit_distance(sample["plate"], tesseract_prediction)),
            "tesseract_exact": str(tesseract_prediction == sample["plate"]),
        })
        if index % 10 == 0 or index == len(samples):
            print(f"Processadas {index}/{len(samples)} imagens")

    if not rows:
        print("Nenhuma imagem pôde ser processada.", file=sys.stderr)
        return 2

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(
        f"\nValidação: {len(rows)} imagens, "
        f"{len({row['track'] for row in rows})}/{available_tracks} sequências "
        f"selecionadas; resolução HR; dispositivo {device}."
    )
    summarize(rows, "gplpr")
    summarize(rows, "tesseract")
    print(f"CSV detalhado: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
