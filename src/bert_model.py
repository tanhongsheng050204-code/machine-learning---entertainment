"""DistilBERT as used by the app: runs on a normal processor, without PyTorch.

Make the app version after src.bert_train (steps marked GPU use the GPU environment):

  python -m src.bert_model convert        (GPU)  smaller ONNX copy with 8-bit weights
  python -m src.bert_model threshold             score validation reviews, set the threshold

The threshold and the test results come from this smaller copy, because it is the one in the app.
"""
import json
import re
import sys
import time

import numpy as np

from src import config as C
from src.text import clean

DIR = C.MODEL_DIR / "distilbert"
TRAINED = C.RAW_DIR / "distilbert"
MAX_TOKENS = 384
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def shorten(ids, limit=MAX_TOKENS):
    """Add the start and end marks. Long reviews keep the beginning and the end."""
    room = limit - 2
    if len(ids) > room:
        ids = [*ids[:room // 2], *ids[len(ids) - (room - room // 2):]]
    return [101, *ids, 102]


class BertModel:
    name = "DistilBERT"

    def __init__(self, folder=DIR, threads=0):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(folder / "model.onnx"), opt, providers=["CPUExecutionProvider"])
        path = folder / "settings.json"
        self.settings = json.loads(path.read_text()) if path.exists() else {}

    def score(self, texts, batch=16, progress=None):
        """Spoiler score from 0 to 1 for each text."""
        enc = self.tokenizer.encode_batch([clean(t) for t in texts], add_special_tokens=False)
        rows = [shorten(e.ids) for e in enc]
        out, order = np.zeros(len(rows)), np.argsort([len(r) for r in rows], kind="stable")
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            x = np.zeros((len(idx), max(len(rows[k]) for k in idx)), np.int64)
            for r, k in zip(x, idx):
                r[:len(rows[k])] = rows[k]
            logit = self.session.run(None, {"input_ids": x, "attention_mask": (x != 0).astype(np.int64)})[0][:, 0]
            out[idx] = 1 / (1 + np.exp(-logit.astype(float)))
            if progress:
                progress(min(i + batch, len(order)) / len(order))
        return out

    def explain(self, text, n=3, limit=40):
        """Sentences that raise the score most: how far it drops when each one is left out."""
        parts = [p for p in _SENTENCE.split(text.strip()) if p.strip()][:limit]
        if len(parts) < 2:
            return []
        s = self.score([text] + [" ".join(parts[:i] + parts[i + 1:]) for i in range(len(parts))])
        drop = s[0] - s[1:]
        return [(parts[i], float(drop[i])) for i in np.argsort(-drop)[:n] if drop[i] >= .02]


def convert():
    import shutil

    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoModelForSequenceClassification

    source = TRAINED / "smoke" if "--smoke" in sys.argv else TRAINED
    target = TRAINED / "smoke" / "app" if "--smoke" in sys.argv else DIR
    target.mkdir(parents=True, exist_ok=True)
    model = AutoModelForSequenceClassification.from_pretrained(source / "model", attn_implementation="eager").eval()

    class Logits(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.m = model

        def forward(self, input_ids, attention_mask):
            return self.m(input_ids=input_ids, attention_mask=attention_mask).logits

    x = torch.randint(1000, 2000, (2, 24))
    full = source / "model_full.onnx"
    torch.onnx.export(Logits(), (x, torch.ones_like(x)), str(full), input_names=["input_ids", "attention_mask"],
                      output_names=["logits"], opset_version=17, dynamo=False,
                      dynamic_axes={k: {0: "batch", 1: "tokens"} for k in ("input_ids", "attention_mask")})
    quantize_dynamic(str(full), str(target / "model.onnx"), weight_type=QuantType.QInt8, per_channel=True)
    shutil.copy(TRAINED / "tokenizer" / "tokenizer.json", target / "tokenizer.json")
    print(f"{full.stat().st_size / 1e6:.0f} MB -> {(target / 'model.onnx').stat().st_size / 1e6:.0f} MB")


def score_split(split):
    import pandas as pd
    d = pd.read_parquet(C.DATA_DIR / "model_sample.parquet", filters=[("split", "==", split)],
                        columns=["review_text", "is_spoiler"])
    t0, last = time.time(), [0]

    def show(f):
        if f - last[0] >= .1:
            last[0] = f
            print(f"{split} {f:.0%} {(time.time() - t0) / 60:.1f} min", flush=True)
    s = BertModel().score(d.review_text.tolist(), progress=show)
    np.save(TRAINED / f"{split}_scores_app.npy", s)
    return d.is_spoiler.to_numpy(), s


def threshold():
    import pandas as pd
    from sklearn.metrics import average_precision_score, roc_auc_score

    from src.train import best_accuracy_threshold, best_threshold
    y, s = score_split("val")
    thr, f1 = best_threshold(y, s)
    out = {"name": "DistilBERT", "threshold": thr, "accuracy_threshold": best_accuracy_threshold(y, s),
           "val_avg_precision": average_precision_score(y, s), "val_roc_auc": roc_auc_score(y, s), "val_f1": f1,
           "params": json.dumps({"epochs": 2, "learning_rate": 3e-5, "max_tokens": MAX_TOKENS})}
    pd.read_csv(TRAINED / "log.csv").round(4).to_csv(C.TABLE_DIR / "distilbert_training.csv", index=False)
    (DIR / "settings.json").write_text(json.dumps(out, indent=2))
    print(out)


if __name__ == "__main__":
    {"convert": convert, "threshold": threshold, "test": lambda: score_split("test")}[sys.argv[1]]()
