"""Testes do código usado nos experimentos (métricas, CRNN e reconhecer.py).

Não usam o dataset. Executar a partir da raiz do projeto:
  .venv/bin/python -m unittest tests.test_plate_metrics -v
"""

import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import plate_metrics as pm  # noqa: E402
from scripts.reconhecer import Recognizer, layout_name, track_key  # noqa: E402
from scripts.train_mercosul_ocr import CHARSET, CRNN, INPUT_HEIGHT, INPUT_WIDTH, greedy_decode, preprocess_image  # noqa: E402


class TestMetricas(unittest.TestCase):
    def test_edit_distance(self):
        self.assertEqual(pm.edit_distance("ABC1D23", "ABC1D23"), 0)
        self.assertEqual(pm.edit_distance("ABC1D23", "ABC1023"), 1)  # substituição
        self.assertEqual(pm.edit_distance("ABC1D23", "ABC123"), 1)  # remoção
        self.assertEqual(pm.edit_distance("ABC1D23", "ABC1D234"), 1)  # inserção
        self.assertEqual(pm.edit_distance("ABC1D23", ""), 7)

    def test_positional_matches(self):
        self.assertEqual(pm.positional_matches("ABC1D23", "ABC1D23"), 7)
        self.assertEqual(pm.positional_matches("ABC1D23", "BC1D23"), 0)  # deslocamento penaliza todas
        self.assertEqual(pm.positional_matches("ABC1D23", "ABC"), 3)

    def test_detect_layout(self):
        self.assertEqual(pm.detect_layout("ABC1D23"), "mercosur")
        self.assertEqual(pm.detect_layout("ABC1234"), "brazilian")
        for invalid in ["ABC12D3", "AB1C234", "ABC1D2", "ABC1D234", "", "abc1d23"]:
            self.assertEqual(pm.detect_layout(invalid), "", invalid)

    def test_correct_by_template(self):
        self.assertEqual(pm.correct_by_template("ABC1D23"), "ABC1D23")  # já válida: inalterada
        self.assertEqual(pm.correct_by_template("A8C1D23"), "ABC1D23")  # 8→B na posição de letra
        self.assertEqual(pm.correct_by_template("ABC12O3"), "ABC1203")  # gabarito antigo exige 1 troca
        self.assertEqual(pm.correct_by_template("ABC1D2"), "ABC1D2")  # comprimento ≠ 7: inalterada

    def test_position_vote(self):
        self.assertEqual(pm.position_vote(["ABC1D23", "ABC1D23", "ABC1023", "XBC1D2"]), "ABC1D23")
        self.assertEqual(pm.position_vote(["ABC1D2", ""]), "")

    def test_summarize(self):
        rows = [
            {"expected": "ABC1D23", "recognized": "ABC1D23", "time_ms": "1"},
            {"expected": "ABC1234", "recognized": "ABC123", "time_ms": "3"},
        ]
        s = pm.summarize(rows)
        self.assertEqual(s["exact"], 1)
        self.assertAlmostEqual(s["accuracy"], 0.5)
        self.assertAlmostEqual(s["cer"], 1 / 14)
        self.assertAlmostEqual(s["char_accuracy"], 13 / 14)
        self.assertAlmostEqual(s["valid_format"], 0.5)
        self.assertAlmostEqual(s["time_ms_mean"], 2.0)

    def test_fuse_tracks_e_breakdown(self):
        rows = [
            {"track": "t1", "layout": "mercosur", "resolution": "hr", "expected": "ABC1D23", "recognized": r}
            for r in ["ABC1D23", "ABC1D28", "ABC1D23"]
        ] + [{"track": "t1", "layout": "mercosur", "resolution": "lr", "expected": "ABC1D23", "recognized": "XXX"}]
        fused = pm.fuse_tracks(rows)
        self.assertEqual(len(fused), 2)
        self.assertEqual({f["resolution"]: f["recognized"] for f in fused}, {"hr": "ABC1D23", "lr": ""})
        b = pm.breakdown(rows)
        self.assertEqual(b[("all", "all")]["n"], 4)
        self.assertEqual(b[("mercosur", "hr")]["exact"], 2)


class TestCRNNeReconhecer(unittest.TestCase):
    def test_saida_da_crnn(self):
        model = CRNN(len(CHARSET) + 1).eval()
        with torch.no_grad():
            logits = model(torch.zeros(2, 1, INPUT_HEIGHT, INPUT_WIDTH))
        self.assertEqual(tuple(logits.shape), (2, INPUT_WIDTH // 4, len(CHARSET) + 1))

    def test_greedy_decode_colapsa_repeticoes_e_brancos(self):
        ids = [0, 11, 11, 0, 11, 12, 12, 0, 1]  # A A _ A B B _ 0
        logits = torch.full((1, len(ids), len(CHARSET) + 1), -10.0)
        for t, i in enumerate(ids):
            logits[0, t, i] = 10.0
        self.assertEqual(greedy_decode(logits), ["AAB0"])

    def test_layout_name_e_track_key(self):
        self.assertEqual(layout_name("ABC1D23"), "mercosul")
        self.assertEqual(layout_name("ABC1234"), "antiga")
        self.assertEqual(layout_name("AB"), "invalido")
        self.assertEqual(track_key(Path("t/plate-1/hr-001.png")), ("t/plate-1", "hr"))
        self.assertEqual(track_key(Path("t/plate-1/foto.png")), ("t/plate-1", ""))

    def test_reconhecer_ponta_a_ponta_com_modelo_aleatorio(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            image = np.full((40, 90), 200, dtype=np.uint8)
            cv2.putText(image, "ABC1D23", (2, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 2)
            cv2.imwrite(str(tmp / "placa.png"), image)
            self.assertEqual(preprocess_image(tmp / "placa.png").shape, (INPUT_HEIGHT, INPUT_WIDTH))
            torch.manual_seed(0)
            torch.save({"model_state": CRNN(len(CHARSET) + 1).state_dict(), "charset": CHARSET}, tmp / "w.pt")
            text, conf, ms = Recognizer(tmp / "w.pt", torch.device("cpu")).read(tmp / "placa.png")
            self.assertIsInstance(text, str)
            self.assertTrue(set(text) <= set(CHARSET))
            self.assertTrue(0.0 <= conf <= 1.0)
            self.assertGreater(ms, 0.0)


if __name__ == "__main__":
    unittest.main()
