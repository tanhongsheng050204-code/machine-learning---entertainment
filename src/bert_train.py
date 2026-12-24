"""Optional step: fine-tune DistilBERT, a language model that reads words in context.

Needs an NVIDIA graphics card, and:  pip install torch transformers
Run:  python -m src.bert_train export      (with the project's normal Python)
      python -m src.bert_train tokenize    (these two can use a separate GPU environment)
      python -m src.bert_train train

Uses the same training and validation reviews, and the same text cleaning, as the other
models. The test set is NOT used here.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

from src import config as C
from src.bert_model import MAX_TOKENS, shorten
from src.text import clean

os.environ.setdefault("USE_HUB_KERNELS", "0")  # do not download optional compiled add-ons
BASE = "distilbert-base-uncased"
OUT = C.RAW_DIR / "distilbert"
EPOCHS, BATCH, LR = 2, 32, 3e-5


def export(splits=("train", "val")):
    """Write the cleaned text as plain JSON lines, so the GPU environment needs no Parquet reader."""
    import pyarrow.parquet as pq
    OUT.mkdir(parents=True, exist_ok=True)
    files = {k: open(OUT / f"{k}.jsonl", "w", encoding="utf-8") for k in splits}
    meta = {k: [] for k in splits}
    f = pq.ParquetFile(C.DATA_DIR / "model_sample.parquet")
    for b in f.iter_batches(4000, columns=["split", "review_text", "is_spoiler", "n_words", "movie_id"]):
        d = b.to_pandas()
        for k, g in d[d.split.isin(splits)].groupby("split"):
            files[k].writelines(json.dumps(clean(t)) + "\n" for t in g.review_text)
            meta[k].append(g[["is_spoiler", "n_words", "movie_id"]])
    for k in splits:
        files[k].close()
        pd.concat(meta[k]).to_csv(OUT / f"{k}_meta.csv", index=False)
        print(k, sum(map(len, meta[k])), "reviews", flush=True)


def tokenize(splits=("train", "val")):
    from itertools import islice

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE)
    tok.save_pretrained(OUT / "tokenizer")
    for k in splits:
        ids, sizes = [], []
        with open(OUT / f"{k}.jsonl", encoding="utf-8") as f:
            while lines := [json.loads(x) for x in islice(f, 4000)]:
                enc = tok(lines, add_special_tokens=False, verbose=False)["input_ids"]
                ids.append(np.concatenate([np.asarray(e, np.uint16) for e in enc]))
                sizes += [len(e) for e in enc]
        np.save(OUT / f"{k}_ids.npy", np.concatenate(ids))
        np.save(OUT / f"{k}_ends.npy", np.r_[0, np.cumsum(sizes)])
        print(k, len(sizes), "reviews, share cut:", np.mean(np.array(sizes) > MAX_TOKENS - 2).round(3), flush=True)


class Reviews:
    def __init__(self, split):
        self.ids = np.load(OUT / f"{split}_ids.npy")
        self.ends = np.load(OUT / f"{split}_ends.npy")
        self.meta = pd.read_csv(OUT / f"{split}_meta.csv")
        self.y = self.meta.is_spoiler.to_numpy(np.float32)
        self.size = np.minimum(np.diff(self.ends), MAX_TOKENS - 2) + 2

    def batch(self, idx):
        import torch
        rows = [shorten(self.ids[self.ends[i]:self.ends[i + 1]]) for i in idx]
        x = np.zeros((len(rows), -(-max(map(len, rows)) // 32) * 32), np.int64)
        for r, v in zip(x, rows):
            r[:len(v)] = v
        x = torch.from_numpy(x).cuda()
        return x, (x != 0).long()


def score(model, data, batch=64):
    import torch
    model.eval()
    order, out = np.argsort(data.size), np.zeros(len(data.y))
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            x, m = data.batch(idx)
            out[idx] = model(input_ids=x, attention_mask=m).logits[:, 0].float().sigmoid().cpu().numpy()
    model.train()
    torch.cuda.empty_cache()  # otherwise training spills into slow shared memory
    return out


def report(data, s):
    from sklearn.metrics import average_precision_score, roc_auc_score

    from src.train import best_threshold
    y = data.y > 0
    thr, f1 = best_threshold(y, s)
    p, short = s >= thr, data.meta.n_words.to_numpy() <= 100
    return {"val_avg_precision": average_precision_score(y, s), "val_roc_auc": roc_auc_score(y, s), "val_f1": f1,
            "threshold": thr, "precision": (p & y).sum() / p.sum(), "recall": (p & y).sum() / y.sum(),
            "short_recall": (p & y & short).sum() / (y & short).sum(), "short_auc": roc_auc_score(y[short], s[short])}


def train(speed_test=False, limit=None):
    import torch
    from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup
    torch.manual_seed(C.SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    rng = np.random.default_rng(C.SEED)
    tr, va = Reviews("train"), Reviews("val")
    out = OUT / "smoke" if limit else OUT  # a tiny run, to check that everything works
    out.mkdir(exist_ok=True)
    model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=1).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01, fused=True)
    steps = limit or EPOCHS * (len(tr.y) // BATCH)
    sched = get_linear_schedule_with_warmup(opt, steps // 20, steps)
    loss_fn, step, t0, best, log, run = torch.nn.BCEWithLogitsLoss(), 0, time.time(), -1, [], 0.0
    for _ in range(EPOCHS):
        # Group reviews of similar length, so that little space is wasted on padding.
        order = rng.permutation(len(tr.y))
        groups = [g[np.argsort(tr.size[g])] for g in np.array_split(order, len(order) // (BATCH * 100))]
        batches = [g[i:i + BATCH] for g in groups for i in range(0, len(g) - BATCH + 1, BATCH)]
        for j in rng.permutation(len(batches)):
            if step >= steps:
                break
            x, m = tr.batch(batches[j])
            with torch.autocast("cuda", torch.bfloat16):
                loss = loss_fn(model(input_ids=x, attention_mask=m).logits[:, 0].float(),
                               torch.from_numpy(tr.y[batches[j]]).cuda())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 500 == 0:
                print(step, round((time.time() - t0) / 60, 1), "min", flush=True)
            if step % 100 == 0:
                run = loss.item() if not run else .9 * run + .1 * loss.item()
            if speed_test and step == 200:
                rate = step * BATCH / (time.time() - t0)
                print(f"{rate:.0f} reviews/s, {steps * BATCH / rate / 60:.0f} min, "
                      f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
                return
            if step % (steps // (2 if limit else 8)) == 0:
                s = score(model, va)
                r = {"step": step, "minutes": (time.time() - t0) / 60, "loss": run, **report(va, s)}
                log.append(r)
                print({k: round(float(v), 4) for k, v in r.items()}, flush=True)
                pd.DataFrame(log).to_csv(out / "log.csv", index=False)
                if r["val_avg_precision"] > best:
                    best = r["val_avg_precision"]
                    model.save_pretrained(out / "model")
                    np.save(out / "val_scores.npy", s)
                    (out / "best.json").write_text(json.dumps({k: float(v) for k, v in r.items()}))


if __name__ == "__main__":
    {"tokenize": tokenize, "export": export, "train": train, "speed": lambda: train(True), "smoke": lambda: train(limit=16)}[sys.argv[1]]()
