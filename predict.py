"""Score Swedish texts for grammatical correctness.

  python predict.py --input test.jsonl --output scores.jsonl

Input lines:  {"id": ..., "text": "..."}
Output lines: {"id": ..., "score": <float in [0, 1]>}
"""
from __future__ import annotations

import argparse
import json

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Hugging Face model id of the fine-tuned model.
DEFAULT_MODEL = "Ahmmmmmad/swedish-grammar-scorer"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Hub id or local path")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-length", type=int, default=256)
    args = ap.parse_args()

    with open(args.input, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model).to(device).eval()

    # Sort by length so batches need little padding (faster), then restore the order.
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["text"]))
    scores = [0.0] * len(rows)
    with torch.inference_mode():
        for s in range(0, len(order), args.batch_size):
            ids = order[s:s + args.batch_size]
            enc = tok([rows[i]["text"] for i in ids], truncation=True, max_length=args.max_length,
                      padding=True, return_tensors="pt").to(device)
            out = torch.sigmoid(model(**enc).logits.squeeze(-1)).float().cpu().tolist()
            if isinstance(out, float):
                out = [out]
            for i, sc in zip(ids, out):
                scores[i] = min(1.0, max(0.0, sc))

    with open(args.output, "w", encoding="utf-8") as f:
        for r, sc in zip(rows, scores):
            f.write(json.dumps({"id": r["id"], "score": sc}) + "\n")


if __name__ == "__main__":
    main()
