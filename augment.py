"""Build extra mmBERT training rows, extra validation rows and a test set of everyday prompts."""

import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

from data import CONFIG, EVERYDAY, EXTRA, EXTRA_VALIDATION, normalize, read_split

LANGUAGES = {"eng": "en", "tur": "tr"}


def everyday_prompts(split):
    """Return unique human-written prompts from Aya, grouped by language."""
    root = snapshot_download(CONFIG["aya"], repo_type="dataset", revision=CONFIG["revisions"]["aya"],
                             allow_patterns=["data/*.parquet"])
    rows = pq.read_table(sorted(Path(root).glob(f"data/{split}-*.parquet")),
                         columns=["inputs", "language_code"]).to_pylist()
    prompts = {language: {} for language in LANGUAGES.values()}
    for row in rows:
        if row["language_code"] in LANGUAGES and row["inputs"].strip():
            text = row["inputs"].strip()
            prompts[LANGUAGES[row["language_code"]]].setdefault(normalize(text), text)
    return prompts


def sample_everyday(train, held_out, count):
    """Sample training prompts whose normalized text is not held out."""
    rng = random.Random(CONFIG["seed"])
    return [(text, 0, f"everyday_{language}") for language, texts in train.items()
            for text in rng.sample([t for key, t in texts.items() if key not in held_out], count)]


def rows_to_translate(rows, count):
    """Pick both classes equally, so that translated style does not reveal the label."""
    rng = random.Random(CONFIG["seed"])
    picked = []
    for label in (0, 1):
        texts = [text for text, value, category in zip(rows["text"], rows["label"], rows["category"])
                 if value == label and category not in ("control", "encoding")
                 and text.isascii() and len(text) <= 300]
        picked += [(text, label) for text in rng.sample(texts, count)]
    return picked


def translate(texts):
    import torch
    from transformers import MarianMTModel, MarianTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    source, revision = CONFIG["translator"], CONFIG["revisions"]["translator"]
    tokenizer = MarianTokenizer.from_pretrained(source, revision=revision)
    model = MarianMTModel.from_pretrained(source, revision=revision).to(device).eval()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    results = [""] * len(texts)
    with torch.inference_mode():
        for start in range(0, len(order), 32):
            ids = order[start:start + 32]
            inputs = tokenizer([texts[i] for i in ids], padding=True, truncation=True,
                               return_tensors="pt").to(device)
            output = model.generate(**inputs, num_beams=2, max_new_tokens=200)
            for i, text in zip(ids, tokenizer.batch_decode(output, skip_special_tokens=True)):
                results[i] = text
    return results


def write(rows, path):
    text, label, category = map(list, zip(*rows))
    path.parent.mkdir(exist_ok=True)
    pq.write_table(pa.table(dict(text=text, label=label, category=category)), path)
    print(path, len(rows))


def build(prompts, rows, held_out, everyday_count, translated_count):
    """Combine everyday prompts with translated rows from one published split."""
    english = rows_to_translate(rows, translated_count)
    turkish = translate([text for text, _ in english])
    return (sample_everyday(prompts, held_out, everyday_count)
            + [(text, label, "translated_tr") for text, (_, label) in zip(turkish, english)])


if __name__ == "__main__":
    test, prompts = everyday_prompts("test"), everyday_prompts("train")
    held_out = {key for texts in test.values() for key in texts}
    for split in ("validation", "test"):
        held_out |= set(map(normalize, read_split("full", split)["text"]))
    extra = build(prompts, read_split("core", "train"), held_out,
                  CONFIG["everyday_per_language"], CONFIG["translated_per_label"])
    write(extra, EXTRA)
    held_out |= {normalize(text) for text, _, _ in extra}
    write(build(prompts, read_split("full", "validation"), held_out,
                CONFIG["validation_everyday_per_language"], CONFIG["validation_translated_per_label"]),
          EXTRA_VALIDATION)
    write([(text, 0, language) for language, texts in test.items() for text in texts.values()], EVERYDAY)
