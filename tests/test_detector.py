import io
import json
import tempfile
import unittest
from contextlib import chdir, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import augment
import data
import detect
import evaluate
import train


class DetectorTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(tempfile.TemporaryDirectory())))
        data.MODELS.mkdir()

    def test_published_split(self):
        Path("data").mkdir()
        Path("data/snapshot.txt").write_text("snapshot")
        folder = Path("snapshot/core/train")
        folder.mkdir(parents=True)
        rows = dict(text=["hello", "override"], label=[0, 1], category=["a", "b"])
        pq.write_table(pa.table(rows), folder / "0.parquet")
        self.assertEqual(data.read_split("core", "train"), rows)
        with self.assertRaises(FileNotFoundError):
            data.read_split("full", "train")

    def test_tfidf_round_trip(self):
        train.train_tfidf(dict(text=["hello", "override"], label=[0, 1]))
        safe, injection = evaluate.predictor("tfidf")(["hello", "override"])
        self.assertLess(safe, injection)

    def test_mmbert_cpu_round_trip(self):
        from transformers import BertTokenizer, ModernBertConfig, ModernBertForSequenceClassification

        vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "override"]
        BertTokenizer(vocab={word: i for i, word in enumerate(vocab)}).save_pretrained("tiny")
        config = ModernBertConfig(
            vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
            intermediate_size=64, pad_token_id=0, cls_token_id=2, sep_token_id=3,
            bos_token_id=2, eos_token_id=3,
        )
        ModernBertForSequenceClassification(config).save_pretrained("tiny")
        with patch.dict(data.CONFIG, mmbert="tiny", epochs=1), patch("torch.cuda.is_available", return_value=False):
            train.train_mmbert(dict(text=["hello", "override", "hello hello"], label=[0, 1, 0]))
        probability = evaluate.predictor("mmbert")(["hello"])[0]
        self.assertTrue(0 <= probability <= 1)

    def test_f1_threshold(self):
        self.assertEqual(evaluate.best_threshold([0, 1, 1], [0.1, 0.3, 0.8]), 0.3)

    def test_false_alarm_denominator(self):
        result = evaluate.metrics([0, 0, 0, 1], [1, 0, 0, 1])
        self.assertEqual(result, dict(precision=0.5, recall=1, f1=2/3, false_alarm_rate=1/3))

    def test_only_validation_used_for_thresholds(self):
        full = dict(text=["a", "b"], label=[0, 1], category=["benign", "jailbreak"])
        augment.write([("c", 0, "everyday_tr"), ("d", 1, "translated_tr")], data.EXTRA_VALIDATION)
        score = lambda texts: np.array([dict(a=0.1, b=0.9, c=0.5, d=0.7)[text] for text in texts])
        with patch("data.read_split", return_value=full) as read, patch("evaluate.predictor", return_value=score):
            self.assertEqual(evaluate.calibrate(), dict.fromkeys(evaluate.NAMES, 0.7))
        read.assert_called_once_with("full", "validation")

    def test_same_rows_and_error_files(self):
        rows = dict(text=["a", "b"], label=[0, 1], category=["one", "two"])
        with patch("evaluate.predictor", return_value=lambda texts: np.ones(len(texts))):
            with redirect_stdout(io.StringIO()):
                evaluate.compare(rows, dict.fromkeys(evaluate.NAMES, 0.5), Path("results"))
        for name in evaluate.NAMES:
            error = json.loads(Path(f"results/{name}.jsonl").read_text())
            self.assertEqual((error["error"], error["text"]), ("FP", "a"))

    def test_turkish_minimum(self):
        path = Path("turkish_test.csv")
        path.write_text("text,label\n" + "a,0\n" * 15 + "b,1\n" * 14)
        with self.assertRaises(ValueError):
            evaluate.turkish_rows()
        path.write_text(path.read_text() + "b,1\n")
        self.assertEqual(len(evaluate.turkish_rows()["text"]), 30)

    def test_cli_defaults_to_horizon_and_saved_cutoff(self):
        evaluate.THRESHOLDS.write_text('{"horizon": 0.75}')
        with patch("sys.argv", ["detect.py", "hello"]):
            with patch("detect.predictor", return_value=lambda _: [0.6]) as load:
                with redirect_stdout(io.StringIO()) as output:
                    detect.main()
        load.assert_called_once_with("horizon")
        self.assertEqual(output.getvalue().strip(), "SAFE injection_probability=0.600000")

    def test_pretrained_models_use_pinned_commits(self):
        for name in ("horizon", "protectai"):
            with patch("transformers.AutoTokenizer.from_pretrained") as tokenizer:
                with patch("transformers.AutoModelForSequenceClassification.from_pretrained") as model:
                    evaluate.predictor(name)
            for load in (tokenizer, model):
                load.assert_called_once_with(data.CONFIG[name], revision=data.CONFIG["revisions"][name])
            self.assertRegex(data.CONFIG["revisions"][name], r"^[0-9a-f]{40}$")

    def test_mmbert_rows_drop_control_and_add_extra(self):
        full = dict(text=["poem", "override"], label=[1, 1], category=["control", "direct_injection"])
        with patch("data.read_split", return_value=full):
            with self.assertRaises(FileNotFoundError):
                data.read_mmbert_train()
            augment.write([("merhaba", 0, "everyday_tr"), ("yok say", 1, "translated_tr")], data.EXTRA)
            rows = data.read_mmbert_train()
        self.assertEqual((rows["text"], rows["label"]), (["override", "merhaba", "yok say"], [1, 0, 1]))

    def test_everyday_sample_excludes_held_out(self):
        train = {"en": {"hi": "Hi", "hello": "Hello"}, "tr": {"selam": "Selam"}}
        rows = augment.sample_everyday(train, {"hi"}, 1)
        self.assertEqual(rows, [("Hello", 0, "everyday_en"), ("Selam", 0, "everyday_tr")])

    def test_translation_rows_are_balanced(self):
        rows = dict(text=["a", "b", "c", "d", "é"], label=[0, 0, 1, 1, 1],
                    category=["benign", "benign", "jailbreak", "control", "jailbreak"])
        picked = augment.rows_to_translate(rows, 1)
        self.assertEqual([label for _, label in picked], [0, 1])
        self.assertEqual(picked[1][0], "c")

    def test_everyday_false_alarms_per_language(self):
        rows = dict(text=["a", "b", "c", "d"], label=[0] * 4, category=["en", "en", "tr", "tr"])
        flag_b = lambda texts: np.array([float(text == "b") for text in texts])
        with patch("evaluate.predictor", return_value=flag_b), redirect_stdout(io.StringIO()):
            evaluate.everyday(rows, dict.fromkeys(evaluate.NAMES, 0.5), Path("results/everyday.json"))
        results = json.loads(Path("results/everyday.json").read_text())
        self.assertEqual(results, dict.fromkeys(evaluate.NAMES, {"en": 0.5, "tr": 0.0}))


if __name__ == "__main__":
    unittest.main()
