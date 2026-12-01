"""Build a labelled training set from clean Swedish text.

Clean passages become "good" examples. A random half also get 1-5 synthetic
errors (see corrupt.py) and become "poor" examples with a lower score.
Splits are made per source document so a good passage and its corrupted copy
never end up on different sides of the split.

Usage:
  python build_dataset.py --source sample_sv.txt --out-dir data          # local file, one doc per line
  python build_dataset.py --hf-dataset <name> --hf-config <cfg> --text-column text --max-docs 50000
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

from corrupt import corrupt, score_for

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
# Wikipedia dumps often keep the husk of removed templates, e.g. "Alingsås () är ..." or "( ; ...".
EMPTY_PAREN = re.compile(r"\(\s*[;,]?\s*\)|\(\s*;")


def is_clean(passage: str) -> bool:
    """Reject passages with removed-template artefacts or non-Latin characters (e.g. Greek)."""
    if EMPTY_PAREN.search(passage):
        return False
    return all(ord(c) <= 0x24F or 0x2000 <= ord(c) <= 0x206F for c in passage)


def passages(doc: str, rng: random.Random, min_words=5, max_words=40):
    sents = [s.strip() for s in SENT_SPLIT.split(doc) if s.strip()]
    i = 0
    while i < len(sents):
        k = rng.choice([1, 1, 1, 2])  # the starter data is mostly single short sentences
        chunk = " ".join(sents[i:i + k])
        i += k
        if min_words <= len(chunk.split()) <= max_words and is_clean(chunk):
            yield chunk


def read_docs(args):
    if args.source:
        with open(args.source, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield line.strip()
    else:
        from datasets import load_dataset  # lazy import: only needed for HF sources
        ds = load_dataset(args.hf_dataset, args.hf_config, data_dir=args.hf_data_dir, split="train", streaming=True, revision=args.hf_revision)
        ds = ds.shuffle(seed=args.seed, buffer_size=10_000)  # the dump starts with early, A-heavy articles
        for n, row in enumerate(ds):
            if n >= args.max_docs:
                break
            yield row[args.text_column]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source")
    ap.add_argument("--hf-dataset")
    ap.add_argument("--hf-config")
    ap.add_argument("--hf-data-dir", default=None, help="sub-folder of the dataset repo, e.g. sv")
    ap.add_argument("--hf-revision", default=None, help="e.g. refs/convert/parquet for datasets that still use a loading script")
    ap.add_argument("--text-column", default="text")
    ap.add_argument("--max-docs", type=int, default=50_000)
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--poor-fraction", type=float, default=0.5)
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--extra-train", help="extra labelled jsonl (e.g. the organisers' starter train.jsonl) copied into the train split")
    args = ap.parse_args()
    if not (args.source or args.hf_dataset):
        ap.error("give --source or --hf-dataset")

    rng = random.Random(args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = {"train": open(out / "train.jsonl", "w", encoding="utf-8"),
             "val": open(out / "val.jsonl", "w", encoding="utf-8")}
    counts = {"train": 0, "val": 0}

    for d, doc in enumerate(read_docs(args)):
        split = "val" if int(hashlib.md5(f"{args.seed}-{d}".encode()).hexdigest(), 16) % 1000 < args.val_fraction * 1000 else "train"
        for p, text in enumerate(passages(doc, rng)):
            rows = [(text, 0, [])]
            if rng.random() < args.poor_fraction:
                n = rng.randint(1, min(4, max(1, len(text.split()) // 6)))
                bad, errs = corrupt(text, n, rng)
                if errs and bad != text:
                    rows.append((bad, len(errs), errs))
            for j, (t, n_err, errs) in enumerate(rows):
                rec = {"id": f"{d}-{p}-{j}", "text": t, "score": score_for(n_err),
                       "label": "poor" if n_err else "good", "error": "; ".join(errs), "group": f"{d}-{p}"}
                files[split].write(json.dumps(rec, ensure_ascii=False) + "\n")
                counts[split] += 1
    if args.extra_train:
        with open(args.extra_train, encoding="utf-8") as src:
            for line in src:
                rec = json.loads(line)
                rec["id"] = "starter-" + str(rec["id"])
                files["train"].write(json.dumps(rec, ensure_ascii=False) + "\n")
                counts["train"] += 1
    for f in files.values():
        f.close()
    print(counts)


if __name__ == "__main__":
    main()
