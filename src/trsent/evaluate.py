"""Metrikler, anlamlılık testleri ve grafikler. Bütün model aileleri aynı tahmin
dosyası biçimini kullanır: kolonlar `id, label, <model_adi>`."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (classification_report, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

from .data import LABELS


def metrics(y_true, y_pred, labels=LABELS) -> dict:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=None,
                                                  zero_division=0)
    out = {"macro_f1": f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0),
           "micro_f1": f1_score(y_true, y_pred, average="micro", labels=labels, zero_division=0)}
    for i, l in enumerate(labels):
        out[f"P_{l}"], out[f"R_{l}"], out[f"F1_{l}"] = p[i], r[i], f[i]
    return out


def report(y_true, y_pred, labels=LABELS) -> str:
    return classification_report(y_true, y_pred, labels=labels, digits=4, zero_division=0)


def mcnemar(y_true, pred_a, pred_b) -> dict:
    """Kesin (binom) McNemar testi: iki model aynı örneklerde farklı mı hata yapıyor?"""
    y, a, b = map(np.asarray, (y_true, pred_a, pred_b))
    a_ok, b_ok = a == y, b == y
    n01 = int(np.sum(a_ok & ~b_ok))  # A doğru, B yanlış
    n10 = int(np.sum(~a_ok & b_ok))  # A yanlış, B doğru
    n = n01 + n10
    p = binomtest(n01, n, 0.5).pvalue if n > 0 else 1.0
    return {"a_right_b_wrong": n01, "a_wrong_b_right": n10, "p_value": p}


def bootstrap_f1_diff(y_true, pred_a, pred_b, n_boot=2000, seed=42, labels=LABELS) -> dict:
    """Eşleştirilmiş bootstrap ile Macro-F1(A) - Macro-F1(B) için %95 güven aralığı."""
    y, a, b = map(np.asarray, (y_true, pred_a, pred_b))
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = (f1_score(y[idx], a[idx], average="macro", labels=labels, zero_division=0)
                    - f1_score(y[idx], b[idx], average="macro", labels=labels, zero_division=0))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": float(f1_score(y, a, average="macro", labels=labels)
                          - f1_score(y, b, average="macro", labels=labels)),
            "ci_low": float(lo), "ci_high": float(hi)}


def pairwise_tests(pred_df: pd.DataFrame, models: list[str], label_col="label") -> pd.DataFrame:
    """Bütün model çiftleri için McNemar + Holm düzeltmesi."""
    rows = []
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            r = mcnemar(pred_df[label_col], pred_df[a], pred_df[b])
            rows.append({"A": a, "B": b, **r})
    df = pd.DataFrame(rows).sort_values("p_value").reset_index(drop=True)
    m = len(df)
    adj, running = [], 0.0
    for i, p in enumerate(df["p_value"]):
        running = max(running, min(1.0, (m - i) * p))
        adj.append(running)
    df["p_holm"] = adj
    df["anlamli_0.05"] = df["p_holm"] < 0.05
    return df


def plot_confusion(y_true, y_pred, title="", ax=None, labels=LABELS, normalize="true"):
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    if ax is None:
        _, ax = plt.subplots(figsize=(4.2, 3.8))
    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize=normalize)
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, colorbar=False, values_format=".2f",
                                                           cmap="Blues")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Tahmin"); ax.set_ylabel("Gerçek")
    if len(labels) > 3:
        ax.tick_params(axis="x", labelrotation=35)
    return ax
