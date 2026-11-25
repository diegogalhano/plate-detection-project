#!/usr/bin/env python3
"""Evaluate OCR on a CSV plate dataset or the UFPR-SR-Plates dataset.

For UFPR-SR-Plates, the split file keeps all ten images of a plate track in
one split. Each image's text and path are read from its JSON annotation.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np


MERCOSUL = re.compile(r"^[A-Z]{3}[0-9][A-Z][0-9]{2}$")
ALLOWED = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
RECOGNITION_COLUMNS = {
    "raw": "recognized_raw",
    "filtered": "recognized_filtered",
    "roi": "recognized_roi",
    "plate_crop": "recognized_plate_crop",
}


def normalize(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance, implemented here to avoid another dependency."""
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        current = [i]
        for j, char_b in enumerate(b, 1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (char_a != char_b),
            ))
        previous = current
    return previous[-1]


def score_rows(expected: str, recognized: str) -> tuple[bool, int]:
    distance = edit_distance(expected, recognized)
    return expected == recognized, distance


def limit_tracks(
    samples: list[dict[str, str]], limit: int, seed: int,
) -> list[dict[str, str]]:
    """Select complete tracks reproducibly; CSV rows without tracks are individual samples."""
    if limit <= 0:
        return samples
    track_keys = sorted({sample.get("track") or sample["filename"] for sample in samples})
    selected = set(random.Random(seed).sample(track_keys, min(limit, len(track_keys))))
    return [
        sample for sample in samples
        if (sample.get("track") or sample["filename"]) in selected
    ]


def fuse_by_character(predictions: list[tuple[str, float]]) -> str:
    """Fuse fixed-length plate reads by weighted character-position voting."""
    valid = [
        (normalize(text), max(0.001, confidence))
        for text, confidence in predictions
        if len(normalize(text)) == 7
    ]
    if not valid:
        return ""

    fused = []
    for position in range(7):
        weights: dict[str, float] = defaultdict(float)
        votes: Counter[str] = Counter()
        for text, confidence in valid:
            char = text[position]
            weights[char] += confidence
            votes[char] += 1
        fused.append(max(weights, key=lambda char: (weights[char], votes[char], char)))
    return "".join(fused)


def write_track_fusion(rows: list[dict[str, str]], output_path: Path) -> None:
    """Write sequence-level position-vote results and report track metrics."""
    groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row.get("track"):
            groups[(row["track"], row.get("resolution", ""))].append(row)
    if not groups:
        return

    fieldnames = ["track", "split", "resolution", "expected", "frames"]
    for strategy in RECOGNITION_COLUMNS:
        fieldnames.extend([f"fused_{strategy}", f"{strategy}_exact", f"{strategy}_edit_distance"])

    totals = {strategy: {"exact": 0, "distance": 0, "chars": 0} for strategy in RECOGNITION_COLUMNS}
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for (track, resolution), frames in sorted(groups.items()):
            expected = frames[0]["expected"]
            if any(frame["expected"] != expected for frame in frames):
                raise ValueError(f"Rótulos divergentes dentro da sequência {track}")
            fused_row: dict[str, str | int | bool] = {
                "track": track,
                "split": frames[0].get("split", ""),
                "resolution": resolution,
                "expected": expected,
                "frames": len(frames),
            }
            for strategy, column in RECOGNITION_COLUMNS.items():
                prediction = fuse_by_character([
                    (frame[column], float(frame["ocr_confidence"])) for frame in frames
                ])
                exact, distance = score_rows(expected, prediction)
                fused_row[f"fused_{strategy}"] = prediction
                fused_row[f"{strategy}_exact"] = exact
                fused_row[f"{strategy}_edit_distance"] = distance
                totals[strategy]["exact"] += int(exact)
                totals[strategy]["distance"] += distance
                totals[strategy]["chars"] += len(expected)
            writer.writerow(fused_row)

    track_count = len(groups)
    print(f"\nVotação por posição entre quadros: {track_count} sequências")
    for strategy, values in totals.items():
        print(
            f"Fusão {strategy} — placas completas: "
            f"{values['exact'] / track_count:.2%} ({values['exact']}/{track_count}); "
            f"caracteres aprox.: {values['chars'] and (1 - values['distance'] / values['chars']):.2%}; "
            f"distância média: {values['distance'] / track_count:.3f}"
        )
    print(f"Resultados por sequência: {output_path.resolve()}")


def crop_main_text_line(image, detections):
    """Crop the largest elongated non-country text detection, with a margin."""
    height, width = image.shape[:2]
    candidates = []
    for detection in detections:
        points, text, confidence = detection
        normalized = normalize(text)
        if normalized in {"BRASIL", "BR"} or not 4 <= len(normalized) <= 10:
            continue

        x1 = max(0, int(min(point[0] for point in points)))
        y1 = max(0, int(min(point[1] for point in points)))
        x2 = min(width, int(max(point[0] for point in points)))
        y2 = min(height, int(max(point[1] for point in points)))
        box_width, box_height = x2 - x1, y2 - y1
        if box_width < 1 or box_height < 1:
            continue

        aspect_ratio = box_width / box_height
        if aspect_ratio < 1.2:
            continue
        # Prefer a long, substantial line of text over short labels/noise.
        score = box_width * box_height * min(len(normalized), 8)
        candidates.append((score, x1, y1, x2, y2))

    if not candidates:
        return None, None

    _, x1, y1, x2, y2 = max(candidates)
    margin_x = max(4, int((x2 - x1) * 0.12))
    margin_y = max(4, int((y2 - y1) * 0.45))
    x1, y1 = max(0, x1 - margin_x), max(0, y1 - margin_y)
    x2, y2 = min(width, x2 + margin_x), min(height, y2 + margin_y)
    return image[y1:y2, x1:x2], (x1, y1, x2, y2)


def crop_plate_contour(image, detections):
    """Find and perspective-correct a plate-like quadrilateral with OpenCV."""
    height, width = image.shape[:2]
    image_area = height * width
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 40, 140)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    # OCR text boxes provide a content-independent hint for where the plate
    # characters are. Their recognized text is not compared with the label.
    text_centers = []
    for points, text, _ in detections:
        normalized = normalize(text)
        if normalized in {"BRASIL", "BR"} or not 4 <= len(normalized) <= 10:
            continue
        text_centers.append((
            sum(point[0] for point in points) / len(points),
            sum(point[1] for point in points) / len(points),
        ))

    candidates = []
    min_area = max(160.0, image_area * 0.015)
    max_area = image_area * 0.75
    for contour in contours:
        rect = cv2.minAreaRect(contour)
        rect_w, rect_h = rect[1]
        if min(rect_w, rect_h) <= 0:
            continue
        ratio = max(rect_w, rect_h) / min(rect_w, rect_h)
        rect_area = rect_w * rect_h
        if not 1.7 <= ratio <= 6.5 or not min_area <= rect_area <= max_area:
            continue
        # Reject contours around individual characters or short text fragments.
        if max(rect_w, rect_h) < max(24.0, width * 0.25):
            continue
        if min(rect_w, rect_h) < max(9.0, height * 0.07):
            continue

        points = cv2.boxPoints(rect).astype("float32")
        x1 = max(0, int(points[:, 0].min()))
        y1 = max(0, int(points[:, 1].min()))
        x2 = min(width, int(points[:, 0].max()))
        y2 = min(height, int(points[:, 1].max()))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue

        # Prefer rectangular regions that contain a likely registration line.
        contains_text = any(x1 <= cx <= x2 and y1 <= cy <= y2 for cx, cy in text_centers)
        if text_centers and not contains_text:
            continue
        rectangularity = min(1.0, cv2.contourArea(contour) / rect_area)
        ratio_fit = math.exp(-0.45 * abs(math.log(ratio / 2.35)))
        score = (rect_area / image_area) * (0.5 + 0.5 * rectangularity) * ratio_fit
        if contains_text:
            score *= 2.0
        candidates.append((score, points, (x1, y1, x2, y2)))

    if not candidates:
        return None, None

    _, points, bounds = max(candidates, key=lambda candidate: candidate[0])
    sums = points.sum(axis=1)
    diffs = points[:, 1] - points[:, 0]
    ordered = [
        points[sums.argmin()],   # top-left
        points[diffs.argmin()],  # top-right
        points[sums.argmax()],   # bottom-right
        points[diffs.argmax()],  # bottom-left
    ]
    source = np.array(ordered, dtype="float32")
    target = np.array(
        [[0, 0], [519, 0], [519, 219], [0, 219]], dtype="float32"
    )
    transform = cv2.getPerspectiveTransform(source, target)
    warped = cv2.warpPerspective(image, transform, (520, 220))
    return warped, bounds


class TesseractReader:
    """Expose Tesseract word boxes in the same shape used by EasyOCR."""

    def __init__(self, pytesseract_module):
        self.pytesseract = pytesseract_module

    def readtext(self, image, allowlist=ALLOWED, detail=1, paragraph=False):
        config = f"--psm 7 -c tessedit_char_whitelist={allowlist}"
        data = self.pytesseract.image_to_data(
            image, config=config, output_type=self.pytesseract.Output.DICT,
        )
        detections = []
        for index, value in enumerate(data["text"]):
            text = normalize(value)
            try:
                confidence = float(data["conf"][index]) / 100.0
            except (TypeError, ValueError):
                confidence = -1.0
            if not text or confidence < 0:
                continue
            x, y = int(data["left"][index]), int(data["top"][index])
            width, height = int(data["width"][index]), int(data["height"][index])
            box = [[x, y], [x + width, y], [x + width, y + height], [x, y + height]]
            detections.append((box, text, confidence))
        return detections


def read_csv_labels(dataset: Path) -> tuple[list[dict[str, str]], int]:
    csv_path = dataset / "plates.csv"
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    required = {"filename", "plate"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"CSV deve conter as colunas {sorted(required)}: {csv_path}")

    selected = []
    skipped = 0
    for row in rows:
        label = normalize(row["plate"])
        if MERCOSUL.fullmatch(label):
            selected.append({"filename": row["filename"], "plate": label})
        else:
            skipped += 1
    return selected, skipped


def read_split_labels(
    dataset: Path,
    split: str = "testing",
    resolution: str = "hr",
) -> tuple[list[dict[str, str]], int]:
    """Read Mercosur plate images from UFPR-SR-Plates split and JSON files."""
    split_path = dataset / "split.txt"
    if split not in {"training", "validation", "testing", "all"}:
        raise ValueError(f"Split inválido: {split}")
    if resolution not in {"lr", "hr", "both"}:
        raise ValueError(f"Resolução inválida: {resolution}")

    dataset_root = dataset.resolve()
    selected: list[dict[str, str]] = []
    skipped = 0
    seen_tracks: set[str] = set()
    with split_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            fields = line.split(";", 2)
            if len(fields) != 3:
                raise ValueError(f"Linha {line_number} inválida em {split_path}")

            track_rel, indexed_plate, track_split = fields
            track_rel_path = Path(track_rel)
            if track_rel_path.is_absolute() or ".." in track_rel_path.parts:
                raise ValueError(f"Caminho de sequência inválido na linha {line_number}")
            track_dir = (dataset_root / track_rel_path).resolve()
            if dataset_root not in track_dir.parents:
                raise ValueError(f"Sequência fora do dataset na linha {line_number}")
            if track_dir.as_posix() in seen_tracks:
                raise ValueError(f"Sequência duplicada na linha {line_number}")
            seen_tracks.add(track_dir.as_posix())

            if track_split not in {"training", "validation", "testing"}:
                raise ValueError(f"Split desconhecido na linha {line_number}: {track_split}")
            if split != "all" and track_split != split:
                continue

            if "mercosur" not in track_dir.parts:
                skipped += 1
                continue

            track_images = 0
            for annotation_path in sorted(track_dir.glob("*.json")):
                stem = annotation_path.stem
                image_kind = stem.split("-", 1)[0]
                if image_kind not in {"lr", "hr"}:
                    continue
                if resolution != "both" and image_kind != resolution:
                    continue

                try:
                    annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    raise ValueError(f"Anotação inválida: {annotation_path}") from exc

                plate = normalize(str(annotation.get("plate", "")))
                if annotation.get("plate_layout") != "Mercosur" or not MERCOSUL.fullmatch(plate):
                    raise ValueError(f"Formato Mercosul inválido em {annotation_path}")
                if plate != normalize(indexed_plate):
                    raise ValueError(f"Texto diverge entre split.txt e {annotation_path}")

                image_rel = Path(str(annotation.get("imagePath", "")))
                if image_rel.is_absolute() or ".." in image_rel.parts:
                    raise ValueError(f"imagePath inválido em {annotation_path}")
                image_path = (dataset_root / image_rel).resolve()
                if dataset_root not in image_path.parents or not image_path.is_file():
                    raise ValueError(f"Imagem ausente ou fora do dataset: {image_rel}")
                if image_path.stem != stem or image_path.suffix.lower() != ".png":
                    raise ValueError(f"imagePath não corresponde à anotação: {annotation_path}")

                selected.append({
                    "filename": image_rel.as_posix(),
                    "plate": plate,
                    "split": track_split,
                    "track": track_rel_path.as_posix(),
                    "resolution": image_kind,
                })
                track_images += 1

            if track_images == 0:
                raise ValueError(f"Nenhuma anotação {resolution} encontrada em {track_dir}")

    return selected, skipped


def read_labels(
    dataset: Path,
    split: str = "testing",
    resolution: str = "hr",
) -> tuple[list[dict[str, str]], int]:
    """Read UFPR-SR-Plates split/JSON data or the older plates.csv format."""
    if (dataset / "split.txt").is_file():
        return read_split_labels(dataset, split=split, resolution=resolution)
    if (dataset / "plates.csv").is_file():
        return read_csv_labels(dataset)
    raise FileNotFoundError(
        f"Não encontrei split.txt ou plates.csv em {dataset}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/UFPR-SR-plates"),
        help="Pasta do dataset UFPR-SR-Plates ou pasta antiga com plates.csv",
    )
    parser.add_argument(
        "--split", choices=["training", "validation", "testing", "all"],
        default="testing", help="Split UFPR-SR-Plates (padrão: testing)",
    )
    parser.add_argument(
        "--resolution", choices=["lr", "hr", "both"], default="hr",
        help="Resolução UFPR-SR-Plates (padrão: HR)",
    )
    parser.add_argument(
        "--limit", type=int, default=0,
        help="Máximo de sequências a selecionar (0 = todas; mantém os quadros juntos)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed da seleção limitada")
    parser.add_argument("--gpu", action="store_true", help="Usar GPU se EasyOCR/CUDA estiver configurado")
    parser.add_argument(
        "--ocr-engine", choices=["easyocr", "tesseract"], default="easyocr",
        help="Motor de OCR (padrão: easyocr)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="CSV de resultados (por padrão, arquivo separado por motor OCR)",
    )
    args = parser.parse_args()
    if args.output is None:
        args.output = Path(f"outputs/ufpr_sr_plates_{args.ocr_engine}_results.csv")

    if args.ocr_engine == "easyocr":
        try:
            import easyocr
        except ImportError:
            print("EasyOCR não está instalado. Instale as dependências do projeto e tente novamente.", file=sys.stderr)
            return 2
    else:
        try:
            import pytesseract
            pytesseract.get_tesseract_version()
        except Exception as exc:
            print(
                "Tesseract indisponível. Instale o programa Tesseract no sistema e "
                "o pacote Python pytesseract. Detalhe: " + str(exc), file=sys.stderr,
            )
            return 2

    try:
        samples, skipped = read_labels(args.dataset, split=args.split, resolution=args.resolution)
    except (OSError, ValueError) as exc:
        print(f"Erro ao ler dataset: {exc}", file=sys.stderr)
        return 2
    if args.limit < 0:
        print("--limit deve ser 0 (todas) ou um inteiro positivo", file=sys.stderr)
        return 2
    available_tracks = len({sample.get("track") or sample["filename"] for sample in samples})
    samples = limit_tracks(samples, args.limit, args.seed)
    if not samples:
        print(
            f"Nenhuma placa Mercosul encontrada para split={args.split} "
            f"e resolução={args.resolution} em {args.dataset}",
            file=sys.stderr,
        )
        return 2

    print(
        f"Motor OCR: {args.ocr_engine}; amostras Mercosul: {len(samples)}; "
        f"sequências: {len({sample.get('track') or sample['filename'] for sample in samples})}/"
        f"{available_tracks}; "
        f"outros formatos ignorados: {skipped}; split: {args.split}; "
        f"resolução: {args.resolution}"
    )
    reader = (
        easyocr.Reader(["en"], gpu=args.gpu)
        if args.ocr_engine == "easyocr"
        else TesseractReader(pytesseract)
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)

    raw_exact = 0
    raw_chars_correct = 0
    filtered_exact = 0
    filtered_chars_correct = 0
    roi_exact = 0
    roi_chars_correct = 0
    plate_crop_exact = 0
    plate_crop_chars_correct = 0
    chars_total = 0
    raw_distances = 0
    filtered_distances = 0
    roi_distances = 0
    plate_crop_distances = 0
    roi_crops = 0
    plate_contour_crops = 0
    processed = 0
    track_results: list[dict[str, str]] = []
    start = time.perf_counter()

    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "filename", "track", "split", "resolution", "expected",
            "recognized_raw", "recognized_filtered",
            "recognized_roi", "crop_x1", "crop_y1", "crop_x2", "crop_y2",
            "recognized_plate_crop", "plate_crop_source", "plate_x1", "plate_y1",
            "plate_x2", "plate_y2",
            "raw_exact_match", "raw_edit_distance", "filtered_exact_match",
            "filtered_edit_distance", "roi_exact_match", "roi_edit_distance",
            "plate_crop_exact_match", "plate_crop_edit_distance",
            "ocr_confidence"
        ])
        writer.writeheader()

        for index, sample in enumerate(samples, 1):
            image_path = args.dataset / sample["filename"]
            image = cv2.imread(str(image_path))
            if image is None:
                print(f"Aviso: não foi possível abrir {image_path}; ignorada", file=sys.stderr)
                continue

            detections = reader.readtext(image, allowlist=ALLOWED, detail=1, paragraph=False)
            recognized_raw = normalize("".join(item[1] for item in detections))
            # Mercosul plates often include separate country identifiers above
            # or beside the registration. Exclude only those exact text boxes;
            # retain the raw result so the effect is measurable and reversible.
            plate_detections = [
                item for item in detections
                if normalize(item[1]) not in {"BRASIL", "BR"}
            ]
            recognized_filtered = normalize("".join(item[1] for item in plate_detections))
            roi, crop_coords = crop_main_text_line(image, detections)
            if roi is not None:
                roi_crops += 1
                roi_detections = reader.readtext(roi, allowlist=ALLOWED, detail=1, paragraph=False)
                roi_text_detections = [
                    item for item in roi_detections
                    if normalize(item[1]) not in {"BRASIL", "BR"}
                ]
                recognized_roi = normalize("".join(item[1] for item in roi_text_detections))
            else:
                recognized_roi = recognized_filtered

            plate_crop, plate_bounds = crop_plate_contour(image, detections)
            if plate_crop is not None:
                plate_contour_crops += 1
                plate_crop_source = "contour"
                crop_detections = reader.readtext(
                    plate_crop, allowlist=ALLOWED, detail=1, paragraph=False
                )
                crop_text_detections = [
                    item for item in crop_detections
                    if normalize(item[1]) not in {"BRASIL", "BR"}
                ]
                recognized_plate_crop = normalize("".join(item[1] for item in crop_text_detections))
            else:
                plate_crop_source = "full_image_fallback"
                plate_crop = None
                plate_bounds = None
                recognized_plate_crop = recognized_filtered
            confidence = (
                sum(float(item[2]) for item in detections) / len(detections)
                if detections else 0.0
            )
            expected = sample["plate"]
            raw_is_exact, raw_distance = score_rows(expected, recognized_raw)
            filtered_is_exact, filtered_distance = score_rows(expected, recognized_filtered)
            roi_is_exact, roi_distance = score_rows(expected, recognized_roi)
            plate_crop_is_exact, plate_crop_distance = score_rows(expected, recognized_plate_crop)
            raw_exact += int(raw_is_exact)
            filtered_exact += int(filtered_is_exact)
            roi_exact += int(roi_is_exact)
            plate_crop_exact += int(plate_crop_is_exact)
            raw_chars_correct += max(0, len(expected) - raw_distance)
            filtered_chars_correct += max(0, len(expected) - filtered_distance)
            roi_chars_correct += max(0, len(expected) - roi_distance)
            plate_crop_chars_correct += max(0, len(expected) - plate_crop_distance)
            chars_total += len(expected)
            raw_distances += raw_distance
            filtered_distances += filtered_distance
            roi_distances += roi_distance
            plate_crop_distances += plate_crop_distance
            processed += 1
            image_row = {
                "filename": sample["filename"],
                "track": sample.get("track", ""),
                "split": sample.get("split", ""),
                "resolution": sample.get("resolution", ""),
                "expected": expected,
                "recognized_raw": recognized_raw,
                "recognized_filtered": recognized_filtered,
                "recognized_roi": recognized_roi,
                "crop_x1": crop_coords[0] if crop_coords else "",
                "crop_y1": crop_coords[1] if crop_coords else "",
                "crop_x2": crop_coords[2] if crop_coords else "",
                "crop_y2": crop_coords[3] if crop_coords else "",
                "recognized_plate_crop": recognized_plate_crop,
                "plate_crop_source": plate_crop_source,
                "plate_x1": plate_bounds[0] if plate_bounds else "",
                "plate_y1": plate_bounds[1] if plate_bounds else "",
                "plate_x2": plate_bounds[2] if plate_bounds else "",
                "plate_y2": plate_bounds[3] if plate_bounds else "",
                "raw_exact_match": raw_is_exact,
                "raw_edit_distance": raw_distance,
                "filtered_exact_match": filtered_is_exact,
                "filtered_edit_distance": filtered_distance,
                "roi_exact_match": roi_is_exact,
                "roi_edit_distance": roi_distance,
                "plate_crop_exact_match": plate_crop_is_exact,
                "plate_crop_edit_distance": plate_crop_distance,
                "ocr_confidence": f"{confidence:.6f}",
            }
            writer.writerow(image_row)
            if sample.get("track"):
                track_results.append({
                    "track": sample["track"],
                    "split": sample["split"],
                    "resolution": sample["resolution"],
                    "expected": expected,
                    "recognized_raw": recognized_raw,
                    "recognized_filtered": recognized_filtered,
                    "recognized_roi": recognized_roi,
                    "recognized_plate_crop": recognized_plate_crop,
                    "ocr_confidence": f"{confidence:.6f}",
                })
            if index % 20 == 0 or index == len(samples):
                print(f"Processadas {index}/{len(samples)} imagens")

    elapsed = time.perf_counter() - start
    if not processed:
        print("Nenhuma imagem pôde ser processada.", file=sys.stderr)
        return 2

    print(f"\nResultados {args.ocr_engine} (sem treino/fine-tuning):")
    print(f"Imagens avaliadas: {processed}")
    print(f"Raw — placas completas: {raw_exact / processed:.2%} ({raw_exact}/{processed}); "
          f"caracteres aprox.: {raw_chars_correct / chars_total:.2%}; "
          f"distância média: {raw_distances / processed:.3f}")
    print(f"Filtrando detecções BRASIL/BR — placas completas: "
          f"{filtered_exact / processed:.2%} ({filtered_exact}/{processed}); "
          f"caracteres aprox.: {filtered_chars_correct / chars_total:.2%}; "
          f"distância média: {filtered_distances / processed:.3f}")
    print(f"Recortando a linha de texto — placas completas: "
          f"{roi_exact / processed:.2%} ({roi_exact}/{processed}); "
          f"caracteres aprox.: {roi_chars_correct / chars_total:.2%}; "
          f"distância média: {roi_distances / processed:.3f}")
    print(f"Recortes automáticos usados: {roi_crops}/{processed}")
    print(f"Recorte de placa por contorno — placas completas: "
          f"{plate_crop_exact / processed:.2%} ({plate_crop_exact}/{processed}); "
          f"caracteres aprox.: {plate_crop_chars_correct / chars_total:.2%}; "
          f"distância média: {plate_crop_distances / processed:.3f}")
    print(f"Contornos de placa encontrados: {plate_contour_crops}/{processed}; "
          f"fallback para imagem inteira: {processed - plate_contour_crops}")
    print(f"Tempo total: {elapsed:.1f} s; média: {elapsed / processed:.2f} s/imagem")
    print(f"Resultados detalhados: {args.output.resolve()}")
    if track_results:
        fusion_path = args.output.with_name(f"{args.output.stem}_track_fusion.csv")
        write_track_fusion(track_results, fusion_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
