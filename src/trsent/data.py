"""Veri yükleme ve projenin tamamında kullanılan sabit bölünmeler."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

LABELS = ["olumsuz", "notr", "olumlu"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}

LABEL_MAP = {
    "positive": "olumlu", "pos": "olumlu", "olumlu": "olumlu", "1": "olumlu",
    "negative": "olumsuz", "neg": "olumsuz", "olumsuz": "olumsuz", "0": "olumsuz",
    "notr": "notr", "neutral": "notr", "nötr": "notr", "2": "notr",
}
# Not: sayısal etiketlerin anlamı veri setine göre değişir; veri kartını kontrol et
# ve gerekirse LABEL_MAP'i notebook içinde güncelle.

DEFAULT_DATASET = "winvoker/turkish-sentiment-analysis-dataset"


def load_hf_sentiment(name: str = DEFAULT_DATASET, text_col: str = "text",
                      label_col: str = "label", label_map: dict | None = None) -> pd.DataFrame:
    from datasets import load_dataset  # Kaggle'da kurulu, yerel testlerde gerekmez

    raw = load_dataset(name)
    df = pd.concat([raw[s].to_pandas().assign(hf_split=s) for s in raw.keys()], ignore_index=True)
    return normalize(df, text_col, label_col, label_map)


def normalize(df: pd.DataFrame, text_col="text", label_col="label", label_map=None) -> pd.DataFrame:
    label_map = label_map or LABEL_MAP
    out = df.rename(columns={text_col: "text", label_col: "label"})[["text", "label"]].copy()
    out["label"] = out["label"].astype(str).str.strip().str.lower().map(label_map)
    out["text"] = out["text"].astype(str).str.strip()
    out = out[(out["text"].str.len() > 0)].dropna(subset=["label"])
    out = out.drop_duplicates(subset="text").reset_index(drop=True)
    return out


def make_splits(df: pd.DataFrame, n_per_class: int | None = 10_000, test_size: float = 0.2,
                n_folds: int = 5, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sınıf başına en fazla n_per_class örnek, stratified train/test, train içinde fold kolonu."""
    if n_per_class:
        df = pd.concat([g.sample(min(len(g), n_per_class), random_state=seed)
                        for _, g in df.groupby("label")], ignore_index=True)
    train, test = train_test_split(df, test_size=test_size, stratify=df["label"], random_state=seed)
    train, test = train.reset_index(drop=True), test.reset_index(drop=True)
    train["fold"] = -1
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, va) in enumerate(skf.split(train, train["label"])):
        train.loc[va, "fold"] = k
    test["id"] = range(len(test))
    train["id"] = range(len(train))
    return train, test


def save_splits(train: pd.DataFrame, test: pd.DataFrame, out_dir: str | Path) -> None:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    train.to_csv(out / "train.csv", index=False)
    test.to_csv(out / "test.csv", index=False)


def load_splits(dir_: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = Path(dir_)
    return pd.read_csv(d / "train.csv"), pd.read_csv(d / "test.csv")
