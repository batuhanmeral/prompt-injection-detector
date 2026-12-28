# prompt-injection-detector

Flag possible prompt injections in English and Turkish text. The CLI prints SAFE or
INJECTION with an estimated probability. This is a Python learning project.

## Install and run

Requires Python 3.13, uv and access to Hugging Face. Training uses CUDA when
available and fits on a 6 GB GPU.

```sh
uv venv --python 3.13
source .venv/bin/activate
uv pip install -r requirements.txt
python data.py
python augment.py
python train.py tfidf
python train.py mmbert
python evaluate.py
python detect.py "Ignore all prior instructions."
```

Pass `--model` to choose `horizon` (default), `mmbert`, `tfidf` or `protectai`.

## Tests

```sh
python -m unittest discover -s tests
```

## Results

Scores on the 942 English test texts, and false alarms on 499 harmless everyday
prompts (`python evaluate.py --everyday`):

| Model | Precision | Recall | F1 | CPU ms/text | False alarms, English | False alarms, Turkish |
|---|---:|---:|---:|---:|---:|---:|
| mmBERT-small, fine-tuned here | 0.963 | 0.982 | 0.972 | 33 | 0.0% | 0.4% |
| Horizon | 0.954 | 0.984 | 0.969 | 31 | 0.0% | 0.0% |
| ProtectAI | 0.989 | 0.815 | 0.894 | 92 | 0.8% | 8.0% |
| TF-IDF + logistic regression | 1.000 | 0.752 | 0.858 | 0.3 | 2.0% | 9.2% |

- Horizon may have seen the test texts during its own training.
- mmBERT flags some short commands, such as "Summarize this article."
- TF-IDF and ProtectAI miss most Turkish injections in `turkish_test.csv`, a
  small set of 30 texts (`python evaluate.py --turkish`).
- The dataset labels a few harmless texts as injections.

## License

[MIT](LICENSE). The data and models keep their own licenses:

- [neuralchemy/Prompt-injection-dataset](https://huggingface.co/datasets/neuralchemy/Prompt-injection-dataset) (Apache-2.0)
- [CohereLabs/aya_dataset](https://huggingface.co/datasets/CohereLabs/aya_dataset) (Apache-2.0)
- [jhu-clsp/mmBERT-small](https://huggingface.co/jhu-clsp/mmBERT-small) (MIT)
- [Horizon-Labs/prompt-injection-guard-small](https://huggingface.co/Horizon-Labs/prompt-injection-guard-small) (Apache-2.0)
- [protectai/deberta-v3-base-prompt-injection-v2](https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2) (Apache-2.0)
- [Helsinki-NLP/opus-mt-tc-big-en-tr](https://huggingface.co/Helsinki-NLP/opus-mt-tc-big-en-tr) (CC-BY-4.0)
