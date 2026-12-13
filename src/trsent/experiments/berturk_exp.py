"""Adım 3 — BERTurk ince ayarı (dbmdz/bert-base-turkish-cased).

Eğitim döngüsü PyTorch ile açıkça yazılmıştır:
  AdamW + lineer warmup/decay, dinamik padding, GPU varsa karışık hassasiyet (fp16),
  doğrulama Macro-F1'ine göre en iyi epoch seçimi (train'in fold==0 kısmı doğrulama).

Çıktılar:
  results/berturk/egitim_gecmisi.csv, test_ozet.csv, confusion.png, gurultu.csv
  results/predictions/test_berturk.csv, noisy_berturk.csv
  models/berturk/                       (git'e eklenmez)
"""
from __future__ import annotations

import json
import logging
import random
import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from ..config import ExpConfig, Paths
from ..data import LABEL2ID, LABELS, load_splits
from ..evaluate import metrics, plot_confusion, report
from ..preprocess import TRANSFORMER_CFG, preprocess_series

log = logging.getLogger(__name__)
MODEL_NAME = "dbmdz/bert-base-turkish-cased"


@dataclass
class BertConfig:
    model_name: str = MODEL_NAME
    max_len: int = 128
    batch_size: int = 32
    lr: float = 2e-5
    epochs: int = 3
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    seed: int = 42
    train_limit: int | None = None   # hızlı mod için
    eval_limit: int | None = None

    @classmethod
    def quick(cls, **kw):
        return cls(max_len=64, batch_size=16, epochs=1, train_limit=600, eval_limit=300, **kw)


def _set_seed(seed: int):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SentimentClassifier:
    """Tokenizer + model + eğitim/çıkarım. Demo da bu sınıfı kullanır."""

    def __init__(self, model_name_or_path: str, max_len: int = 128, device: str | None = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_len = max_len
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name_or_path, num_labels=len(LABELS),
            id2label=dict(enumerate(LABELS)), label2id=LABEL2ID).to(self.device)

    def _batches(self, texts, labels=None, batch_size=32, shuffle=False, seed=0):
        idx = np.arange(len(texts))
        if shuffle:
            np.random.default_rng(seed).shuffle(idx)
        for s in range(0, len(idx), batch_size):
            b = idx[s:s + batch_size]
            enc = self.tokenizer([texts[i] for i in b], truncation=True, max_length=self.max_len,
                                 padding=True, return_tensors="pt")  # dinamik padding
            enc = {k: v.to(self.device) for k, v in enc.items()}
            if labels is not None:
                enc["labels"] = self.torch.tensor([labels[i] for i in b], device=self.device)
            yield enc

    def fit(self, texts, labels, val_texts, val_labels, cfg: BertConfig) -> pd.DataFrame:
        torch = self.torch
        from transformers import get_linear_schedule_with_warmup
        _set_seed(cfg.seed)
        y = [LABEL2ID[l] for l in labels]
        no_decay = ("bias", "LayerNorm.weight", "norm.weight")
        groups = [
            {"params": [p for n, p in self.model.named_parameters() if not n.endswith(no_decay)],
             "weight_decay": cfg.weight_decay},
            {"params": [p for n, p in self.model.named_parameters() if n.endswith(no_decay)],
             "weight_decay": 0.0},
        ]
        opt = torch.optim.AdamW(groups, lr=cfg.lr)
        steps = cfg.epochs * int(np.ceil(len(texts) / cfg.batch_size))
        sched = get_linear_schedule_with_warmup(opt, int(cfg.warmup_ratio * steps), steps)
        use_amp = self.device == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        history, best_f1, best_state = [], -1.0, None
        for ep in range(1, cfg.epochs + 1):
            self.model.train(); t0 = time.perf_counter(); losses = []
            for batch in self._batches(texts, y, cfg.batch_size, shuffle=True, seed=cfg.seed + ep):
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    loss = self.model(**batch).loss
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); sched.step()
                losses.append(loss.item())
            pred = self.predict(val_texts, cfg.batch_size * 2)
            m = metrics(val_labels, pred)
            history.append({"epoch": ep, "train_loss": float(np.mean(losses)), "val_macro_f1": m["macro_f1"],
                            "val_micro_f1": m["micro_f1"], "epoch_s": time.perf_counter() - t0})
            log.info("epoch %d  loss=%.4f  val macroF1=%.4f  (%.0fs)", ep, history[-1]["train_loss"],
                     m["macro_f1"], history[-1]["epoch_s"])
            if m["macro_f1"] > best_f1:
                best_f1 = m["macro_f1"]
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return pd.DataFrame(history)

    def predict_proba(self, texts, batch_size: int = 64) -> np.ndarray:
        torch = self.torch
        self.model.eval(); out = []
        with torch.no_grad():
            for batch in self._batches(list(texts), batch_size=batch_size):
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.device == "cuda"):
                    logits = self.model(**batch).logits
                out.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(LABELS)))

    def predict(self, texts, batch_size: int = 64) -> list[str]:
        return [LABELS[i] for i in self.predict_proba(texts, batch_size).argmax(1)]

    def save(self, path):
        self.model.save_pretrained(path); self.tokenizer.save_pretrained(path)


def run_cv(train: pd.DataFrame, bcfg: BertConfig, prep, out) -> pd.DataFrame:
    """Klasik modellerle aynı 5 katmanda çapraz doğrulama (her katmanda sıfırdan ince ayar)."""
    rows = []
    for f in sorted(train["fold"].unique()):
        tr, va = train[train["fold"] != f], train[train["fold"] == f]
        clf = SentimentClassifier(bcfg.model_name, bcfg.max_len)
        t0 = time.perf_counter()
        hist = clf.fit(prep(tr["text"]), tr["label"].tolist(), prep(va["text"]), va["label"].tolist(), bcfg)
        best = hist.loc[hist["val_macro_f1"].idxmax()]
        p = clf.predict(prep(va["text"]))
        rows.append({"fold": int(f), "best_epoch": int(best["epoch"]), **metrics(va["label"], p),
                     "fit_s": time.perf_counter() - t0})
        log.info("CV fold %d macroF1=%.4f", f, rows[-1]["macro_f1"])
        del clf
    df = pd.DataFrame(rows)
    df.to_csv(out / "cv_berturk.csv", index=False)
    log.info("BERTurk 5-katlı CV: macroF1=%.4f ± %.4f", df["macro_f1"].mean(), df["macro_f1"].std(ddof=0))
    return df


def run(cfg: ExpConfig, paths: Paths, bcfg: BertConfig | None = None, cv: bool = False) -> None:
    from .classical_exp import robustness_table
    bcfg = bcfg or (BertConfig.quick(seed=cfg.seed) if cfg.quick else BertConfig(seed=cfg.seed))
    train, test = load_splits(paths.splits)
    noisy = pd.read_csv(paths.splits / "noisy_test.csv")
    if bcfg.train_limit:
        train = train.groupby("label", group_keys=False).sample(
            n=bcfg.train_limit // len(LABELS), random_state=cfg.seed)
    if bcfg.eval_limit:
        test = test.sample(min(bcfg.eval_limit, len(test)), random_state=cfg.seed)
        noisy = noisy[noisy["id"].isin(test["id"])]

    tr, va = train[train["fold"] != 0], train[train["fold"] == 0]
    prep = lambda s: preprocess_series(s, TRANSFORMER_CFG)
    out, pred_dir = paths.res("berturk"), paths.res("predictions")

    if cv:
        run_cv(train, bcfg, prep, out)

    clf = SentimentClassifier(bcfg.model_name, bcfg.max_len)
    log.info("BERTurk: %s | cihaz=%s | train=%d val=%d test=%d", bcfg.model_name, clf.device,
             len(tr), len(va), len(test))
    t0 = time.perf_counter()
    hist = clf.fit(prep(tr["text"]), tr["label"].tolist(), prep(va["text"]), va["label"].tolist(), bcfg)
    fit_s = time.perf_counter() - t0
    hist.to_csv(out / "egitim_gecmisi.csv", index=False)

    t0 = time.perf_counter()
    p = clf.predict(prep(test["text"]))
    infer_ms = (time.perf_counter() - t0) / max(len(test), 1) * 1000
    preds = test[["id", "label"]].assign(BERTurk=p)
    preds.to_csv(pred_dir / "test_berturk.csv", index=False)
    log.info("TEST BERTurk\n%s", report(test["label"], p))
    pd.DataFrame([{"model": "BERTurk", "aile": "transformer", **metrics(test["label"], p),
                   "fit_s": fit_s, "infer_ms_per_ex": infer_ms, "cihaz": clf.device,
                   **{f"cfg_{k}": v for k, v in asdict(bcfg).items()}}]).to_csv(out / "test_ozet.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.3, 4))
    plot_confusion(test["label"], p, "BERTurk", ax=ax)
    fig.tight_layout(); fig.savefig(out / "confusion.png", dpi=150); plt.close(fig)

    npred = noisy[["id", "label", "kind", "rate"]].assign(BERTurk=clf.predict(prep(noisy["text"])))
    npred.to_csv(pred_dir / "noisy_berturk.csv", index=False)
    robustness_table(preds, npred, ["BERTurk"]).to_csv(out / "gurultu.csv", index=False)

    mdir = paths.models / "berturk"
    clf.save(mdir)
    json.dump(asdict(bcfg), open(mdir / "trsent_config.json", "w"), indent=2)
    log.info("Model kaydedildi: %s", mdir)
