# Swedish grammatical correctness scorer

Fine-tunes a Swedish BERT (`KBLab/bert-base-swedish-cased`) to give a score in [0, 1] for how grammatically correct a Swedish text is. Training data is clean Swedish text plus synthetic errors (see `corrupt.py`).

- Model: [`Ahmmmmmad/swedish-grammar-scorer`](https://huggingface.co/Ahmmmmmad/swedish-grammar-scorer)
- Dataset: [`Ahmmmmmad/swedish-grammar-scores`](https://huggingface.co/datasets/Ahmmmmmad/swedish-grammar-scores)

## Quick start

```bash
pip install -r requirements.txt
python predict.py --input test.jsonl --output scores.jsonl
```

`predict.py` downloads the model from the Hugging Face Hub on first use.

## Reproduce training from scratch

```bash
pip install -r requirements.txt

# 1. Build the dataset (seed 42): 5,000 Swedish Wikipedia articles from ScandiWiki,
#    plus the starter repo's data/train.jsonl (478 examples)
python build_dataset.py --hf-dataset alexandrainst/scandi-wiki --hf-data-dir sv \
  --hf-revision refs/convert/parquet --text-column text --max-docs 5000 \
  --extra-train path/to/starter/data/train.jsonl --out-dir data

# 2. Fine-tune (seed 42, 3 epochs; needs a GPU, e.g. a free Colab T4, about 40 minutes)
python train.py --train data/train.jsonl --val data/val.jsonl --epochs 3 --out-dir model
```

To evaluate, run the starter repo's `evaluate.py` from inside the starter repo:

```bash
python evaluate.py --repo path/to/swedish-grammar-scorer
```

## Results (organisers' 120 test examples)

| Model | Spearman | ROC-AUC | Samples/min | Hardware |
|---|---|---|---|---|
| Starter baseline | 0.528 | 0.783 | 714 | Laptop CPU (starter README) |
| This model | 0.789 | 0.956 | 632 | Google Colab, NVIDIA T4 GPU |

## How the data is made

1. Clean text is split into passages of 1-2 sentences (5-40 words).
2. About half of the passages also get a copy with 1-4 synthetic errors: word deletion, adjacent word swap, duplicated word, function-word confusion (en/ett, de/dem, ...), split compounds (särskrivning), typos, wrong -en/-et endings.
3. Score: 0.95 for clean text, `0.5 - 0.12 * errors` (minimum 0.05) for corrupted text, to match the starter data's scale. This is a heuristic, not a human label.
4. Train/validation splits are made per source article, so a passage and its corrupted copy stay together.

## Tests

```bash
python -m pytest tests
```

## Limitations

The errors are rule-based. The model misses errors where every word is a real Swedish word but the grammar between them is wrong, such as verb forms or definite forms. See the paper for examples.
