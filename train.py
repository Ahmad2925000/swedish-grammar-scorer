"""Fine-tune a Swedish encoder to output a grammaticality score in [0, 1].

The model has a single-logit head; the score is sigmoid(logit). Training uses
binary cross-entropy against the soft targets in the data files.

Usage:
  python train.py --train data/train.jsonl --val data/val.jsonl --out-dir model
"""
from __future__ import annotations

import argparse
import json
import random

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def batches(rows, tok, bs, max_len, shuffle, device):
    def collate(items):
        enc = tok([r["text"] for r in items], truncation=True, max_length=max_len,
                  padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor([r["score"] for r in items], dtype=torch.float)
        return {k: v.to(device) for k, v in enc.items()}
    return DataLoader(rows, batch_size=bs, shuffle=shuffle, collate_fn=collate)


@torch.inference_mode()
def evaluate(model, loader):
    model.eval()
    preds, gold = [], []
    for b in loader:
        labels = b.pop("labels")
        preds += torch.sigmoid(model(**b).logits.squeeze(-1)).float().cpu().tolist()
        gold += labels.cpu().tolist()
    labels_bin = [int(g >= 0.9) for g in gold]
    return {"spearman": float(spearmanr(preds, gold)[0]), "auc": float(roc_auc_score(labels_bin, preds))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.jsonl")
    ap.add_argument("--val", default="data/val.jsonl")
    ap.add_argument("--base-model", default="KBLab/bert-base-swedish-cased")
    ap.add_argument("--out-dir", default="model")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(args.base_model, num_labels=1).to(device)

    train_rows, val_rows = load(args.train), load(args.val)
    tr = batches(train_rows, tok, args.batch_size, args.max_length, True, device)
    va = batches(val_rows, tok, args.batch_size * 2, args.max_length, False, device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = len(tr) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    # The free Colab T4 has no bfloat16 support, so fall back to float16 with loss scaling there.
    use_cuda = device == "cuda"
    amp_dtype = torch.bfloat16 if use_cuda and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda and amp_dtype == torch.float16)
    best = -1.0

    for epoch in range(args.epochs):
        model.train()
        for step, b in enumerate(tr):
            labels = b.pop("labels")
            with torch.autocast(device_type=device, dtype=amp_dtype, enabled=device == "cuda"):
                logits = model(**b).logits.squeeze(-1)
            loss = loss_fn(logits.float(), labels)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad()
            if step % 50 == 0:
                print(f"epoch {epoch} step {step}/{len(tr)} loss {loss.item():.4f}")
        metrics = evaluate(model, va)
        print(f"epoch {epoch} val {metrics}")
        if metrics["spearman"] > best:
            best = metrics["spearman"]
            model.save_pretrained(args.out_dir)
            tok.save_pretrained(args.out_dir)
    print(f"best val spearman {best:.4f}; saved to {args.out_dir}")


if __name__ == "__main__":
    main()
