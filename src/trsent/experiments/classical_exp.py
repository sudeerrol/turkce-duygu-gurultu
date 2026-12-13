"""Adım 2 — klasik modeller: ön işleme ablasyonu, 5-katlı CV (χ²/MI dahil),
test değerlendirmesi ve gürültü dayanıklılığı.

Çıktılar (results/classical/):
  ablasyon_onisleme.csv, cv_klasik.csv, test_ozet.csv, confusion.png,
  ayirt_edici_ozellikler.json, gurultu.csv, gurultu_typo.png
  results/predictions/test_klasik.csv, noisy_klasik.csv     (ortak tahmin biçimi)
  models/classical/<ad>.joblib                               (demo için; git'e eklenmez)
"""
from __future__ import annotations

import json
import logging

import joblib
import pandas as pd

from ..classical import fit_predict, run_cv, top_features
from ..config import ExpConfig, Paths
from ..data import load_splits
from ..evaluate import metrics, plot_confusion, report
from ..preprocess import PreprocessConfig, preprocess_series

log = logging.getLogger(__name__)

FULL = PreprocessConfig()
ABLATIONS = {
    "tam_hat": FULL,
    "kucuk_harf_yok": PreprocessConfig(lowercase=False),
    "uzatma_norm_yok": PreprocessConfig(normalize_elongation=False),
    "emoji_silinir": PreprocessConfig(emoji_mode="remove"),
    "hashtag_bolme_yok": PreprocessConfig(split_hashtags=False),
    "maskeleme_yok": PreprocessConfig(mask_url=False, mask_mention=False),
    "hic_onisleme_yok": PreprocessConfig(False, False, False, False, "keep", False),
}
FINAL = {  # tahmin kolonu adı: (özellik, model)
    "MNB_word": ("word", "MultinomialNB"),
    "BNB_word": ("word", "BernoulliNB"),
    "SVC_word": ("word", "LinearSVC"),
    "SVC_char": ("char", "LinearSVC"),
    "SVC_wordchar": ("word+char", "LinearSVC"),
}


def cv_grid(quick: bool):
    g = [(m, f, None, "chi2") for m in ["MultinomialNB", "LinearSVC"] for f in ["word", "char", "word+char"]]
    g += [("BernoulliNB", f, None, "chi2") for f in ["word", "char"]]
    ks = [5_000] if quick else [5_000, 20_000, 50_000]
    g += [(m, "word", k, s) for s in ["chi2", "mi"] for m in ["MultinomialNB", "LinearSVC"] for k in ks]
    return g


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def run(cfg: ExpConfig, paths: Paths) -> None:
    train, test = load_splits(paths.splits)
    noisy = pd.read_csv(paths.splits / "noisy_test.csv")
    out, pred_dir = paths.res("classical"), paths.res("predictions")
    plt = _plt()

    # 1) Ön işleme ablasyonu
    abl = []
    for name, pc in ABLATIONS.items():
        tmp = train.assign(clean=preprocess_series(train["text"], pc))
        r = run_cv(tmp, "word", "LinearSVC"); r["ablasyon"] = name; abl.append(r)
        log.info("ablasyon %-18s macroF1=%.4f ± %.4f", name, r["macro_f1"], r["macro_std"])
    pd.DataFrame(abl).to_csv(out / "ablasyon_onisleme.csv", index=False)

    train["clean"] = preprocess_series(train["text"], FULL)
    test["clean"] = preprocess_series(test["text"], FULL)

    # 2) 5-katlı CV ızgarası
    rows = []
    for m, f, k, s in cv_grid(cfg.quick):
        r = run_cv(train, f, m, k, s); rows.append(r)
        log.info("CV %-13s %-9s %-4s k=%-6s macroF1=%.4f ± %.4f", m, f, s if k else "-", k or "-",
                 r["macro_f1"], r["macro_std"])
    pd.DataFrame(rows).sort_values("macro_f1", ascending=False).to_csv(out / "cv_klasik.csv", index=False)

    # 3) Test değerlendirmesi
    preds = test[["id", "label"]].copy()
    summ, pipes = [], {}
    fig, axes = plt.subplots(1, len(FINAL), figsize=(4.3 * len(FINAL), 4))
    (paths.models / "classical").mkdir(parents=True, exist_ok=True)
    for ax, (name, (f, m)) in zip(axes, FINAL.items()):
        pipe, p, t = fit_predict(train, test["clean"], f, m)
        pipes[name], preds[name] = pipe, p
        summ.append({"model": name, "aile": "klasik", **metrics(test["label"], p), **t})
        log.info("TEST %s\n%s", name, report(test["label"], p))
        plot_confusion(test["label"], p, name, ax=ax)
        joblib.dump(pipe, paths.models / "classical" / f"{name}.joblib")
    fig.tight_layout(); fig.savefig(out / "confusion.png", dpi=150); plt.close(fig)
    preds.to_csv(pred_dir / "test_klasik.csv", index=False)
    pd.DataFrame(summ).to_csv(out / "test_ozet.csv", index=False)
    json.dump({n: top_features(pipes[n], 25) for n in ["MNB_word", "SVC_word"]},
              open(out / "ayirt_edici_ozellikler.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    # 4) Gürültü dayanıklılığı
    noisy_clean = preprocess_series(noisy["text"], FULL)
    npred = noisy[["id", "label", "kind", "rate"]].copy()
    for name, pipe in pipes.items():
        npred[name] = pipe.predict(noisy_clean)
    npred.to_csv(pred_dir / "noisy_klasik.csv", index=False)
    rob = robustness_table(preds, npred, list(FINAL))
    rob.to_csv(out / "gurultu.csv", index=False)
    plot_typo_curve(rob, list(FINAL), out / "gurultu_typo.png")
    log.info("Gürültü tablosu:\n%s",
             rob.pivot_table(index="model", columns=["kind", "rate"], values="macro_f1").round(4))


def robustness_table(clean_preds: pd.DataFrame, noisy_preds: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """Her model için temiz ve her gürültü seviyesindeki metrikler.
    drop_emoji, yalnızca emoji içeren alt kümenin TEMİZ sonucuyla karşılaştırılmalıdır."""
    rows = []
    emoji_ids = set(noisy_preds.loc[noisy_preds["kind"] == "drop_emoji", "id"])
    for m in models:
        rows.append({"model": m, "kind": "temiz", "rate": 0.0, **metrics(clean_preds["label"], clean_preds[m])})
        if emoji_ids:
            sub = clean_preds[clean_preds["id"].isin(emoji_ids)]
            rows.append({"model": m, "kind": "emoji_alt_kume_temiz", "rate": 0.0,
                         **metrics(sub["label"], sub[m])})
        for (kind, rate), g in noisy_preds.groupby(["kind", "rate"]):
            rows.append({"model": m, "kind": kind, "rate": rate, **metrics(g["label"], g[m])})
    return pd.DataFrame(rows)


def plot_typo_curve(rob: pd.DataFrame, models: list[str], path) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for m in models:
        d = rob[(rob.model == m) & rob.kind.isin(["temiz", "typo"])].sort_values("rate")
        ax.plot(d["rate"], d["macro_f1"], marker="o", label=m)
    ax.set_xlabel("Yazım hatası oranı (kelime başına)"); ax.set_ylabel("Macro-F1")
    ax.set_title("Yazım hatasına dayanıklılık"); ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
