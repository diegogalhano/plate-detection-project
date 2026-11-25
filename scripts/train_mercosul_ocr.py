#!/usr/bin/env python3
"""Train and evaluate a CTC recognizer (CRNN) using UFPR-SR-Plates annotations.

Supports the Mercosur layout and the older Brazilian (grey) layout. Model
selection uses only the official validation split; the testing split must be
evaluated once, after the configuration is frozen.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CHAR_TO_ID = {char: index + 1 for index, char in enumerate(CHARSET)}
ID_TO_CHAR = {value: key for key, value in CHAR_TO_ID.items()}
PLATE_PATTERNS = {
    "mercosur": re.compile(r"^[A-Z]{3}[0-9][A-Z][0-9]{2}$"),
    "brazilian": re.compile(r"^[A-Z]{3}[0-9]{4}$"),
}
JSON_LAYOUT = {"mercosur": "Mercosur", "brazilian": "Brazilian"}
LAYOUT_CHOICES = {"mercosur": ("mercosur",), "brazilian": ("brazilian",), "both": ("mercosur", "brazilian")}
INPUT_HEIGHT = 32
INPUT_WIDTH = 128


def normalize_plate(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def read_split_samples(dataset: Path, split: str, layouts=("mercosur",)) -> list[dict[str, str]]:
    """Read tracks of the requested layouts assigned to the official split."""
    root = dataset.resolve()
    split_file = root / "split.txt"
    samples = []
    seen_tracks = set()
    with split_file.open(encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, 1):
            if not raw_line.strip():
                continue
            fields = raw_line.strip().split(";", 2)
            if len(fields) != 3:
                raise ValueError(f"Linha {line_no} inválida em {split_file}")
            relative_track, indexed_plate, assigned_split = fields
            track_path = Path(relative_track)
            if track_path.is_absolute() or ".." in track_path.parts:
                raise ValueError(f"Caminho de sequência inválido na linha {line_no}")
            track_dir = (root / track_path).resolve()
            if root not in track_dir.parents:
                raise ValueError(f"Sequência fora do dataset na linha {line_no}")
            if assigned_split not in {"training", "validation", "testing"}:
                raise ValueError(f"Split desconhecido na linha {line_no}")
            layout = next((name for name in layouts if name in track_dir.parts), None)
            if assigned_split != split or layout is None:
                continue
            track_key = track_dir.as_posix()
            if track_key in seen_tracks:
                raise ValueError(f"Sequência duplicada no split: {track_path}")
            seen_tracks.add(track_key)

            annotations = sorted(track_dir.glob("*.json"))
            expected_stems = {f"{kind}-{i:03d}" for kind in ("lr", "hr") for i in range(1, 6)}
            if {p.stem for p in annotations} != expected_stems:
                raise ValueError(f"A sequência {track_path} não tem as 10 anotações esperadas")
            for annotation_path in annotations:
                annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
                plate = normalize_plate(str(annotation.get("plate", "")))
                if (
                    annotation.get("plate_layout") != JSON_LAYOUT[layout]
                    or not PLATE_PATTERNS[layout].fullmatch(plate)
                    or plate != normalize_plate(indexed_plate)
                ):
                    raise ValueError(f"Rótulo {layout} inválido em {annotation_path}")
                image_rel = Path(str(annotation.get("imagePath", "")))
                if image_rel.is_absolute() or ".." in image_rel.parts:
                    raise ValueError(f"imagePath inválido em {annotation_path}")
                image_path = (root / image_rel).resolve()
                if root not in image_path.parents or not image_path.is_file():
                    raise FileNotFoundError(f"Imagem ausente: {image_rel}")
                if image_path.stem != annotation_path.stem:
                    raise ValueError(f"Imagem e anotação não correspondem: {annotation_path}")
                samples.append({
                    "filename": image_rel.as_posix(),
                    "plate": plate,
                    "track": track_path.as_posix(),
                    "split": assigned_split,
                    "layout": layout,
                    "resolution": annotation_path.stem.split("-", 1)[0],
                })
    if not samples:
        raise ValueError(f"Nenhuma placa {layouts} encontrada no split {split}")
    return samples


def preprocess_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Imagem ilegível: {path}")
    height, width = image.shape
    scale = min(INPUT_WIDTH / width, INPUT_HEIGHT / height)
    resized_width = max(1, min(INPUT_WIDTH, round(width * scale)))
    resized_height = max(1, min(INPUT_HEIGHT, round(height * scale)))
    resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_CUBIC)
    canvas = np.full((INPUT_HEIGHT, INPUT_WIDTH), 255, dtype=np.uint8)
    x = (INPUT_WIDTH - resized_width) // 2
    y = (INPUT_HEIGHT - resized_height) // 2
    canvas[y:y + resized_height, x:x + resized_width] = resized
    return canvas


def cache_images(dataset: Path, samples: list[dict[str, str]]) -> np.ndarray:
    images = np.empty((len(samples), INPUT_HEIGHT, INPUT_WIDTH), dtype=np.uint8)
    for index, sample in enumerate(samples, 1):
        images[index - 1] = preprocess_image(dataset / sample["filename"])
        if index % 5000 == 0 or index == len(samples):
            print(f"Pré-processadas {index}/{len(samples)} imagens")
    return images


class PlateDataset(Dataset):
    def __init__(self, images: np.ndarray, samples: list[dict[str, str]], augment: bool):
        self.images = images
        self.samples = samples
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image = torch.from_numpy(self.images[index].copy()).unsqueeze(0).float() / 255.0
        if self.augment:
            contrast = 0.85 + random.random() * 0.3
            brightness = random.uniform(-0.08, 0.08)
            image = ((image - 0.5) * contrast + 0.5 + brightness).clamp_(0.0, 1.0)
            if random.random() < 0.35:
                image = (image + torch.randn_like(image) * 0.025).clamp_(0.0, 1.0)
        text = self.samples[index]["plate"]
        target = torch.tensor([CHAR_TO_ID[char] for char in text], dtype=torch.long)
        return image, target, text


def collate_batch(batch):
    images = torch.stack([item[0] for item in batch])
    texts = [item[2] for item in batch]
    targets = torch.cat([item[1] for item in batch])
    target_lengths = torch.tensor([len(item[1]) for item in batch], dtype=torch.long)
    return images, targets, target_lengths, texts


class CRNN(nn.Module):
    def __init__(self, class_count: int):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),
            nn.Conv2d(256, 256, (2, 1)), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
        )
        self.sequence = nn.LSTM(
            input_size=256, hidden_size=128, num_layers=2,
            dropout=0.15, bidirectional=True, batch_first=True,
        )
        self.classifier = nn.Linear(256, class_count)

    def forward(self, images):
        features = self.cnn(images).squeeze(2).transpose(1, 2)
        sequence, _ = self.sequence(features)
        return self.classifier(sequence)


def greedy_decode(logits: torch.Tensor) -> list[str]:
    predictions = logits.argmax(dim=2).cpu().tolist()
    decoded = []
    for sequence in predictions:
        chars = []
        previous = 0
        for token in sequence:
            if token != 0 and token != previous:
                chars.append(ID_TO_CHAR[token])
            previous = token
        decoded.append("".join(chars))
    return decoded


def edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for i, char_left in enumerate(left, 1):
        current = [i]
        for j, char_right in enumerate(right, 1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (char_left != char_right),
            ))
        previous = current
    return previous[-1]


def position_vote(predictions: list[str]) -> str:
    valid = [text for text in predictions if len(text) == 7]
    if not valid:
        return ""
    return "".join(
        Counter(text[position] for text in valid).most_common(1)[0][0]
        for position in range(7)
    )


@torch.inference_mode()
def evaluate(model, loader, samples, device, output: Path | None = None, criterion=None):
    model.eval()
    records = []
    sample_index = 0
    loss_sum = 0.0
    loss_samples = 0
    for images, _, _, texts in loader:
        logits = model(images.to(device))
        if criterion is not None:
            targets = torch.cat([
                torch.tensor([CHAR_TO_ID[char] for char in text], dtype=torch.long)
                for text in texts
            ])
            target_lengths = torch.tensor([len(text) for text in texts], dtype=torch.long)
            input_lengths = torch.full((len(texts),), logits.shape[1], dtype=torch.long)
            loss = criterion(logits.log_softmax(2).transpose(0, 1), targets, input_lengths, target_lengths)
            loss_sum += float(loss.item()) * len(texts)
            loss_samples += len(texts)
        predictions = greedy_decode(logits)
        for expected, predicted in zip(texts, predictions):
            sample = samples[sample_index]
            records.append({
                **{key: value for key, value in sample.items() if key != "plate"},
                "expected": expected,
                "recognized": predicted,
                "exact_match": expected == predicted,
                "edit_distance": edit_distance(expected, predicted),
            })
            sample_index += 1

    def summarize(rows, key_name):
        exact = sum(row["exact_match"] for row in rows)
        distance = sum(row["edit_distance"] for row in rows)
        chars = sum(len(row["expected"]) for row in rows)
        return {
            key_name: len(rows),
            "exact": exact,
            "accuracy": exact / len(rows),
            "cer": distance / chars,
            "char_accuracy": max(0.0, 1 - distance / chars),
            "mean_edit_distance": distance / len(rows),
        }

    def group_keys(row):
        return [(row["resolution"],), (row["layout"], row["resolution"])]

    per_resolution = defaultdict(list)
    for row in records:
        for key in group_keys(row):
            per_resolution["/".join(key)].append(row)
    per_resolution = {key: summarize(rows, "images") for key, rows in sorted(per_resolution.items())}

    track_groups = defaultdict(list)
    for row in records:
        track_groups[(row["track"], row["resolution"])].append(row)
    fused_rows = []
    for (track, resolution), frames in sorted(track_groups.items()):
        prediction = position_vote([row["recognized"] for row in frames])
        expected = frames[0]["expected"]
        fused_rows.append({
            "track": track, "layout": frames[0]["layout"], "resolution": resolution,
            "expected": expected, "frames": len(frames), "recognized": prediction,
            "exact_match": prediction == expected,
            "edit_distance": edit_distance(expected, prediction),
        })
    fusion = defaultdict(list)
    for row in fused_rows:
        for key in group_keys(row):
            fusion["/".join(key)].append(row)
    fusion = {key: summarize(rows, "tracks") for key, rows in sorted(fusion.items())}

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        fields = ["filename", "track", "split", "layout", "resolution", "expected", "recognized", "exact_match", "edit_distance"]
        with output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
        fusion_path = output.with_name(f"{output.stem}_track_fusion.csv")
        with fusion_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(fused_rows[0]))
            writer.writeheader()
            writer.writerows(fused_rows)
    average_loss = loss_sum / loss_samples if loss_samples else None
    return per_resolution, fusion, average_loss


def make_loader(dataset: Path, samples, batch_size: int, augment: bool):
    image_array = cache_images(dataset, samples)
    return DataLoader(
        PlateDataset(image_array, samples, augment), batch_size=batch_size,
        shuffle=augment, num_workers=0, collate_fn=collate_batch,
    )


def show_metrics(title: str, per_resolution, fusion):
    print(title)
    for resolution, values in per_resolution.items():
        print(
            f" {resolution.upper()}: placas exatas {values['exact']}/{values['images']} "
            f"({values['accuracy']:.2%}); CER {values['cer']:.2%}; "
            f"distância média {values['mean_edit_distance']:.3f}"
        )
    for resolution, values in fusion.items():
        print(
            f" Fusão {resolution.upper()}: placas exatas {values['exact']}/{values['tracks']} "
            f"({values['accuracy']:.2%}); CER {values['cer']:.2%}; "
            f"distância média {values['mean_edit_distance']:.3f}"
        )


def train(args) -> int:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {device}; batch: {args.batch_size}; épocas máximas: {args.epochs}")

    layouts = LAYOUT_CHOICES[args.layouts]
    training_samples = read_split_samples(args.dataset, "training", layouts)
    validation_samples = read_split_samples(args.dataset, "validation", layouts)
    if len({row["plate"] for row in training_samples} & {row["plate"] for row in validation_samples}):
        raise ValueError("Há texto de placa compartilhado entre treino e validação")
    print(f"Treino: {len(training_samples)} imagens; validação: {len(validation_samples)} imagens")
    train_loader = make_loader(args.dataset, training_samples, args.batch_size, augment=True)
    validation_loader = make_loader(args.dataset, validation_samples, args.batch_size, augment=False)

    model = CRNN(len(CHARSET) + 1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min" if args.select_by == "loss" else "max",
        factor=0.5, patience=2, min_lr=1e-5,
    )
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    best_score = None
    stale_epochs = 0
    history_path = args.history
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open("w", newline="", encoding="utf-8") as history_file:
        history_writer = csv.DictWriter(history_file, fieldnames=[
            "epoch", "train_loss", "val_ctc_loss", "val_hr_exact", "val_lr_exact",
            "val_hr_char_accuracy", "val_lr_char_accuracy",
            "val_hr_fused", "val_lr_fused", "learning_rate",
        ])
        history_writer.writeheader()

        for epoch in range(1, args.epochs + 1):
            model.train()
            loss_sum = 0.0
            seen = 0
            epoch_start = time.perf_counter()
            for images, targets, target_lengths, _texts in train_loader:
                images = images.to(device)
                if args.augment_noise:
                    images = (images + torch.randn_like(images) * 0.015).clamp_(0.0, 1.0)
                logits = model(images)
                log_probs = logits.log_softmax(2).transpose(0, 1)
                input_lengths = torch.full(
                    (images.shape[0],), logits.shape[1], dtype=torch.long,
                )
                loss = criterion(log_probs, targets.to(device), input_lengths, target_lengths)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                loss_sum += float(loss.item()) * images.shape[0]
                seen += images.shape[0]

            train_loss = loss_sum / max(1, seen)
            val_by_res, val_fusion, val_loss = evaluate(
                model, validation_loader, validation_samples, device, criterion=criterion,
            )
            # Acurácia exata média por imagem na validação (HR e LR têm o mesmo número de imagens).
            val_accuracy = (val_by_res.get("hr", {}).get("accuracy", 0) + val_by_res.get("lr", {}).get("accuracy", 0)) / 2
            score = val_loss if args.select_by == "loss" else val_accuracy
            scheduler.step(score)
            current_lr = optimizer.param_groups[0]["lr"]
            record = {
                "epoch": epoch,
                "train_loss": f"{train_loss:.6f}",
                "val_ctc_loss": f"{val_loss:.6f}",
                "val_hr_exact": f"{val_by_res.get('hr', {}).get('accuracy', 0):.6f}",
                "val_lr_exact": f"{val_by_res.get('lr', {}).get('accuracy', 0):.6f}",
                "val_hr_char_accuracy": f"{val_by_res.get('hr', {}).get('char_accuracy', 0):.6f}",
                "val_lr_char_accuracy": f"{val_by_res.get('lr', {}).get('char_accuracy', 0):.6f}",
                "val_hr_fused": f"{val_fusion.get('hr', {}).get('accuracy', 0):.6f}",
                "val_lr_fused": f"{val_fusion.get('lr', {}).get('accuracy', 0):.6f}",
                "learning_rate": f"{current_lr:.8f}",
            }
            history_writer.writerow(record)
            history_file.flush()
            elapsed = time.perf_counter() - epoch_start
            print(
                f"Época {epoch}/{args.epochs}: loss treino={train_loss:.4f}; "
                f"val CTC={val_loss:.4f}; "
                f"val exato HR={record['val_hr_exact']} (caract. {record['val_hr_char_accuracy']}); "
                f"LR={record['val_lr_exact']} (caract. {record['val_lr_char_accuracy']}); "
                f"fusão HR={record['val_hr_fused']}; LR={record['val_lr_fused']}; "
                f"{elapsed:.1f}s"
            )

            improved = best_score is None or (score < best_score if args.select_by == "loss" else score > best_score)
            if improved:
                best_score = score
                stale_epochs = 0
                args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
                torch.save({
                    "model_state": model.state_dict(),
                    "charset": CHARSET,
                    "input_height": INPUT_HEIGHT,
                    "input_width": INPUT_WIDTH,
                    "epoch": epoch,
                    "validation_ctc_loss": val_loss,
                    "validation_exact_accuracy": val_accuracy,
                    "selected_by": args.select_by,
                    "seed": args.seed,
                    "layouts": list(layouts),
                }, args.checkpoint)
                print(f"Melhor checkpoint salvo: {args.checkpoint}")
            else:
                stale_epochs += 1
                if stale_epochs >= args.patience:
                    print(f"Early stopping após {args.patience} épocas sem melhora")
                    break

    print(f"Histórico: {history_path.resolve()}")
    print(f"Checkpoint selecionado pela validação: {args.checkpoint.resolve()}")
    return 0


def evaluate_checkpoint(args) -> int:
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("charset") != CHARSET:
        raise ValueError("O checkpoint usa um alfabeto incompatível")
    model = CRNN(len(CHARSET) + 1)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    layouts = LAYOUT_CHOICES[args.layouts]
    samples = read_split_samples(args.dataset, args.split, layouts)
    print(f"Avaliação isolada: split={args.split}; layouts={layouts}; {len(samples)} imagens; dispositivo={device}")
    loader = make_loader(args.dataset, samples, args.batch_size, augment=False)
    by_resolution, fusion, _ = evaluate(model, loader, samples, device, args.output)
    show_metrics(f"Métricas no split {args.split}:", by_resolution, fusion)
    print(f"Predições por imagem: {args.output.resolve()}")
    print(f"Predições fusionadas: {args.output.with_name(f'{args.output.stem}_track_fusion.csv').resolve()}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["train", "evaluate"], default="train")
    parser.add_argument("--dataset", type=Path, default=Path("data/UFPR-SR-plates"))
    parser.add_argument("--layouts", choices=sorted(LAYOUT_CHOICES), default="both")
    parser.add_argument("--checkpoint", type=Path, default=Path("weights/ufpr_sr_crnn_v2.pt"))
    parser.add_argument("--history", type=Path, default=Path("outputs/ufpr_sr_crnn_v2_history.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs/ufpr_sr_crnn_v2_validation.csv"))
    parser.add_argument(
        "--split", choices=["validation", "testing"], default="validation",
        help="Use testing apenas uma vez, após congelar a configuração",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument(
        "--select-by", choices=["accuracy", "loss"], default="accuracy",
        help="Critério de seleção/early stopping na VALIDAÇÃO: acurácia exata média (HR+LR) ou loss CTC",
    )
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=min(6, torch.get_num_threads()))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--augment-noise", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1 or args.threads < 1:
        parser.error("epochs, batch-size, patience e threads devem ser positivos")
    try:
        return train(args) if args.mode == "train" else evaluate_checkpoint(args)
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"Falha no OCR CRNN: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
