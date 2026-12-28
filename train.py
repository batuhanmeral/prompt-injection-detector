"""Train local classifiers. Thresholds are selected separately in evaluate.py."""

import argparse

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from data import CONFIG, MODELS, read_mmbert_train, read_split


def train_tfidf(rows):
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), max_features=100_000, sublinear_tf=True),
        LogisticRegression(max_iter=500),
    )
    model.fit(rows["text"], rows["label"])
    joblib.dump(model, MODELS / "tfidf.joblib")
    return model


def train_mmbert(rows):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, set_seed

    set_seed(CONFIG["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    revision = CONFIG["revisions"]["mmbert"]
    tokenizer = AutoTokenizer.from_pretrained(CONFIG["mmbert"], revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        CONFIG["mmbert"], revision=revision, num_labels=2, attn_implementation="sdpa",
        id2label={0: "SAFE", 1: "INJECTION"}, label2id={"SAFE": 0, "INJECTION": 1},
    ).to(device)
    model.train()
    if device == "cuda":
        model.gradient_checkpointing_enable()
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["learning_rate"], foreach=False)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    batch = CONFIG["train_batch_size"]
    group = batch * CONFIG["accumulation"]
    for epoch in range(CONFIG["epochs"]):
        order = torch.randperm(len(rows["text"])).tolist()
        for start in range(0, len(order), group):
            indices = order[start:start + group]
            optimizer.zero_grad(set_to_none=True)
            # Weight the last partial batch by its actual number of examples.
            for offset in range(0, len(indices), batch):
                ids = indices[offset:offset + batch]
                inputs = tokenizer(
                    [rows["text"][i] for i in ids], padding=True, truncation=True,
                    max_length=CONFIG["max_length"], return_tensors="pt",
                ).to(device)
                labels = torch.tensor([rows["label"][i] for i in ids], device=device)
                with torch.autocast(device, enabled=device == "cuda"):
                    loss = model(**inputs, labels=labels).loss * len(ids) / len(indices)
                scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        print(f"Epoch {epoch + 1} complete")
    model.save_pretrained(MODELS / "mmbert")
    tokenizer.save_pretrained(MODELS / "mmbert")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["tfidf", "mmbert"])
    name = parser.parse_args().model
    MODELS.mkdir(exist_ok=True)
    if name == "tfidf":
        train_tfidf(read_split("core", "train"))
    else:
        train_mmbert(read_mmbert_train())
