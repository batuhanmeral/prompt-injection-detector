"""Select thresholds on validation, then compare all four models on CPU."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import confusion_matrix, precision_recall_curve

from data import CONFIG, EVERYDAY, MODELS, read_split, read_validation

NAMES = ("tfidf", "mmbert", "horizon", "protectai")
THRESHOLDS = MODELS / "thresholds.json"


def predictor(name):
    if name == "tfidf":
        model = joblib.load(MODELS / "tfidf.joblib")
        return lambda texts: model.predict_proba(texts)[:, 1]

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    source, revision = CONFIG[name], CONFIG["revisions"][name]
    if name == "mmbert":
        source, revision = MODELS / name, None  # Fine-tuned locally, so there is no Hub commit.
    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(source, revision=revision)
    model = model.cpu().eval()
    positive = model.config.label2id["INJECTION"]

    @torch.inference_mode()
    def predict(texts):
        inputs = tokenizer(texts, padding=True, truncation=True,
                           max_length=CONFIG["max_length"], return_tensors="pt")
        return model(**inputs).logits.softmax(-1)[:, positive].numpy()

    return predict


def scores(predict, texts):
    size = CONFIG["batch_size"]
    return np.concatenate([predict(texts[i:i + size]) for i in range(0, len(texts), size)])


def best_threshold(labels, probabilities):
    precision, recall, thresholds = precision_recall_curve(labels, probabilities)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[f1[:-1].argmax()])


def metrics(labels, predictions):
    tn, fp, fn, tp = map(int, confusion_matrix(labels, predictions, labels=[0, 1]).ravel())
    return {
        "precision": tp / max(1, tp + fp),
        "recall": tp / (tp + fn),
        "f1": 2 * tp / (2 * tp + fp + fn),
        "false_alarm_rate": fp / (tn + fp),
    }


def calibrate():
    thresholds = {}
    rows = read_validation()
    for name in NAMES:
        probabilities = scores(predictor(name), rows["text"])
        thresholds[name] = best_threshold(rows["label"], probabilities)
    THRESHOLDS.write_text(json.dumps(thresholds, indent=2))
    return thresholds


def turkish_rows():
    with open("turkish_test.csv", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    labels = [int(row["label"]) for row in rows]
    if set(labels) != {0, 1} or min(Counter(labels).values()) < 15:
        raise ValueError("Provide at least 15 texts per class (0 and 1)")
    if not all(row["text"].strip() for row in rows):
        raise ValueError("Empty text")
    return dict(text=[row["text"] for row in rows], label=labels, category=["tr"] * len(rows))


def compare(rows, thresholds, directory):
    directory.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in NAMES:
        predict = predictor(name)
        predict(["warm up"])
        start = perf_counter()
        probabilities = scores(predict, rows["text"])
        ms = (perf_counter() - start) * 1000 / len(probabilities)
        del predict
        predicted = probabilities >= thresholds[name]
        report = metrics(rows["label"], predicted)
        report.update(ms_per_text=ms, threshold=thresholds[name])
        errors = Counter()
        with (directory / f"{name}.jsonl").open("w", encoding="utf-8") as file:
            for i in np.flatnonzero(predicted != rows["label"]):
                kind = "FP" if predicted[i] else "FN"
                category = rows["category"][i]
                errors[f"{kind} {category}"] += 1
                record = dict(error=kind, category=category, text=rows["text"][i],
                              probability=float(probabilities[i]))
                print(json.dumps(record, ensure_ascii=False), file=file)
        report["most_common_errors"] = errors.most_common(5)
        results[name] = report
        print(name, report)
    (directory / "metrics.json").write_text(json.dumps(results, indent=2))


def everyday(rows, thresholds, path):
    """Report the false alarm rate per language on harmless everyday prompts."""
    languages = np.array(rows["category"])
    results = {}
    for name in NAMES:
        flagged = scores(predictor(name), rows["text"]) >= thresholds[name]
        results[name] = {language: float(flagged[languages == language].mean())
                         for language in sorted(set(rows["category"]))}
        print(name, results[name])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--turkish", action="store_true", help="score turkish_test.csv")
    group.add_argument("--everyday", action="store_true", help="count false alarms on everyday prompts")
    args = parser.parse_args()
    if args.everyday:
        everyday(pq.read_table(EVERYDAY).to_pydict(), json.loads(THRESHOLDS.read_text()),
                 Path("results/everyday.json"))
    elif args.turkish:
        compare(turkish_rows(), json.loads(THRESHOLDS.read_text()), Path("results/tr"))
    else:
        fixed = calibrate()
        compare(read_split("full", "test"), fixed, Path("results/test"))
