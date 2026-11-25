#!/bin/bash
# Treino das sementes extras da CRNN v2 (item 3 da §9 do ESTADO).
cd "$(dirname "$0")/../.."
for S in 7 123; do
  .venv/bin/python -u scripts/train_mercosul_ocr.py --layouts both --device cuda --epochs 60 --patience 8 --select-by accuracy \
    --seed $S --checkpoint weights/ufpr_sr_crnn_v2_seed$S.pt --history outputs/logs/crnn_v2_seed${S}_history.csv \
    > outputs/logs/crnn_v2_seed${S}_train.log 2>&1
done
echo FIM > outputs/logs/crnn_v2_seeds.done
