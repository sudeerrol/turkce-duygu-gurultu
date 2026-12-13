"""Adım 1 — veriyi indir, sabit bölünmeyi ve gürültülü test setlerini üret.

Çıktılar:
  data/splits/train.csv, test.csv, noisy_test.csv   (git'e eklenmez, deterministik olarak yeniden üretilir)
  results/data/veri_ozeti.json, sinif_dagilimi.png
"""
from __future__ import annotations

import hashlib
import json
import logging

import pandas as pd

from ..config import ExpConfig, Paths
from ..data import LABELS, load_hf_sentiment, make_splits, save_splits
from ..noise import NOISE_GRID, corrupt_texts, has_emoji

log = logging.getLogger(__name__)


def build_noisy_test(test_df: pd.DataFrame, seed: int) -> pd.DataFrame:
    parts = []
    for kind, rate in NOISE_GRID:
        base = test_df if kind != "drop_emoji" else test_df[test_df["text"].map(has_emoji)]
        if base.empty:
            continue
        parts.append(pd.DataFrame({"id": base["id"].values, "label": base["label"].values,
                                   "kind": kind, "rate": rate,
                                   "text": corrupt_texts(base["text"], kind, rate, seed=seed)}))
    return pd.concat(parts, ignore_index=True)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    d = df.assign(n_kelime=df["text"].str.split().str.len(),
                  emoji_var=df["text"].map(has_emoji),
                  mention_url_var=df["text"].str.contains(r"@\w+|https?://", regex=True))
    return (d.groupby("label").agg(adet=("text", "size"), ort_kelime=("n_kelime", "mean"),
                                   emoji_orani=("emoji_var", "mean"),
                                   mention_url_orani=("mention_url_var", "mean"))
             .reindex(LABELS).round(4))


def plot_distribution(df: pd.DataFrame, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    df["label"].value_counts().reindex(LABELS).plot.bar(ax=ax[0], color=["#c0392b", "#7f8c8d", "#27ae60"])
    ax[0].set_title("Sınıf dağılımı (ham veri)")
    n = df["text"].str.split().str.len().clip(upper=80)
    for lab in LABELS:
        ax[1].hist(n[df["label"] == lab], bins=40, alpha=.5, label=lab)
    ax[1].set_title("Kelime sayısı dağılımı"); ax[1].legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def run(cfg: ExpConfig, paths: Paths, df: pd.DataFrame | None = None) -> None:
    log.info("Veri yükleniyor: %s", cfg.dataset)
    df = df if df is not None else load_hf_sentiment(cfg.dataset)
    log.info("Ham veri: %d satır %s", len(df), df["label"].value_counts().to_dict())

    train, test = make_splits(df, cfg.n_per_class, cfg.test_size, cfg.n_folds, cfg.seed)
    save_splits(train, test, paths.splits)
    noisy = build_noisy_test(test, cfg.seed)
    noisy.to_csv(paths.splits / "noisy_test.csv", index=False)
    log.info("Bölünme: train=%d test=%d gürültülü=%d -> %s", len(train), len(test), len(noisy), paths.splits)

    out = paths.res("data")
    ozet = summarize(df)
    plot_distribution(df, out / "sinif_dagilimi.png")
    json.dump({"dataset": cfg.dataset, "ham_boyut": int(len(df)),
               "ham_dagilim": df["label"].value_counts().to_dict(),
               "n_per_class": cfg.n_per_class, "train": len(train), "test": len(test),
               "test_md5": hashlib.md5("\n".join(test["text"]).encode("utf-8")).hexdigest(),
               "test_emoji_orani": float(test["text"].map(has_emoji).mean()),
               "sinif_ozeti": ozet.reset_index().to_dict(orient="records"),
               "ornekler": {l: df[df.label == l]["text"].sample(min(5, (df.label == l).sum()),
                                                                 random_state=cfg.seed).tolist()
                            for l in LABELS}},
              open(out / "veri_ozeti.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    log.info("Sınıf özeti:\n%s", ozet)
