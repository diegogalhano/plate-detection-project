#!/bin/bash
# Avaliação das sementes extras (validação e teste), conforme decisão registrada no ESTADO §7.
cd "$(dirname "$0")/../.."
for S in 7 123; do
  for SPLIT in validation testing; do
    .venv/bin/python -u scripts/evaluate_recognizers.py --engines crnn --split $SPLIT \
      --crnn-weights weights/ufpr_sr_crnn_v2_seed$S.pt --tag seed$S --output-dir outputs/eval/seeds
  done
done
echo FIM > outputs/logs/crnn_v2_seeds_eval.done
