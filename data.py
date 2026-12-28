"""Read the published splits from the Hugging Face Parquet export."""

from pathlib import Path

import pyarrow.parquet as pq
import yaml
from huggingface_hub import snapshot_download

CONFIG = yaml.safe_load(Path(__file__).with_name("config.yaml").read_text())
MODELS = Path("models")
EXTRA = Path("data/extra_train.parquet")
EXTRA_VALIDATION = Path("data/extra_validation.parquet")
EVERYDAY = Path("data/everyday_test.parquet")


def normalize(text):
    return " ".join(text.lower().split())


def download():
    # Cache one snapshot so every stage uses the same published splits.
    root = snapshot_download(
        CONFIG["dataset"], repo_type="dataset", revision=CONFIG["revisions"]["dataset"],
        allow_patterns=["core/train/*.parquet", "core/validation/*.parquet",
                        "full/*/*.parquet"],
    )
    Path("data").mkdir(exist_ok=True)
    Path("data/snapshot.txt").write_text(root)


def read_split(subset, split):
    root = Path(Path("data/snapshot.txt").read_text())
    paths = sorted((root / subset / split).glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No shards for {subset}/{split}. Run python data.py")
    return read_parquet(paths)


def read_parquet(paths):
    rows = pq.read_table(paths, columns=["text", "label", "category"]).to_pydict()
    if set(rows["label"]) != {0, 1} or not all(isinstance(t, str) for t in rows["text"]):
        raise ValueError("Expected text and both binary labels")
    return rows


def read_extra(path):
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run python augment.py")
    return read_parquet([path])


def read_validation():
    """Add everyday and Turkish texts, which the published validation split lacks."""
    full, extra = read_split("full", "validation"), read_extra(EXTRA_VALIDATION)
    return {key: full[key] + extra[key] for key in full}


def read_mmbert_train():
    """Combine the full split with the extra rows from augment.py."""
    full, extra = read_split("full", "train"), read_extra(EXTRA)
    # The control rows are harmless requests that the dataset labels as injections.
    keep = [i for i, category in enumerate(full["category"]) if category != "control"]
    return {key: [full[key][i] for i in keep] + extra[key] for key in full}


if __name__ == "__main__":
    download()
    for name in ("core", "full"):
        for part in ("train", "validation"):
            print(name, part, len(read_split(name, part)["label"]))
