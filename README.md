# Swedish grammatical correctness scorer

Fine-tunes a Swedish encoder to output a score in [0, 1] for how grammatically correct a Swedish text is.
Training data is built from clean Swedish text plus synthetic errors (see `corrupt.py`).

- Model: `Ahmmmmmad/swedish-grammar-scorer`
- Dataset: `Ahmmmmmad/swedish-grammar-scores`

## Quick start

```bash
pip install -r requirements.txt
python predict.py --input test.jsonl --output scores.jsonl
```

## Reproduce training from scratch

```bash
pip install -r requirements.txt

# 1. Build the dataset from clean Swedish text (seed 42).
#    Option A: a local text file, one document per line
python build_dataset.py --source my_swedish_text.txt --out-dir data
#    Option B: a Hugging Face dataset (check its licence first)
python build_dataset.py --hf-dataset alexandrainst/scandi-wiki --hf-data-dir sv --hf-revision refs/convert/parquet --text-column text --max-docs 20000 --out-dir data

# 2. Fine-tune (seed 42, ~3 epochs; needs a GPU such as a free Colab T4)
python train.py --train data/train.jsonl --val data/val.jsonl --out-dir model

# 3. Check the output format and speed with the organisers' evaluate.py
python evaluate.py --repo .
```

`sample_sv.txt` is a tiny file for smoke-testing the pipeline only.

## How the data is made

1. Clean text is split into passages of 1-2 sentences (5-40 words).
2. About half of the passages get 1-5 synthetic errors: word deletion, adjacent word swap, duplicated word,
   function-word confusion (en/ett, de/dem, ...), split compounds (särskrivning), typos, wrong -en/-et endings.
3. The score is 0.95 for clean text, and `0.5 - 0.12 * errors` (floor 0.05) for corrupted text, matching the scale of the organisers' starter data.
   This is a heuristic, not a human label.
4. Train/validation splits are made per source document so a passage and its corrupted copy stay together.

## Tests

```bash
python -m pytest tests
```

## Known limitations

See `paper.md`.
