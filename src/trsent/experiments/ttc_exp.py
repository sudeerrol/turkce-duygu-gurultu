"""Ek görev — TTC-3600 haber konu sınıflandırma (6 kategori × 600 haber).

Veri setinin yazarlarının SourceForge sayfasındaki "Original" sürümü kullanılır. Bu
sürüm ham metin değil, önceden hesaplanmış 7.507 kelimelik bir ağırlık matrisidir
(ARFF). Bu yüzden bu görevde yalnızca klasik modeller (MNB, BNB, LinearSVC) ve
χ² / MI özellik seçimi karşılaştırılır; karakter n-gram, BERTurk ve LLM için ham metin gerekir.

Çıktılar (results/ttc/):
  veri_ozeti.json, cv.csv, test_ozet.csv, confusion.png, ayirt_edici_ozellikler.json
  data/ttc3600/Original.arff, Original.txt      (indirilir; git'e eklenmez)
"""
from __future__ import annotations

import json
import logging
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer

from ..classical import MODELS, _mi
from ..config import ExpConfig, Paths
from ..evaluate import metrics, plot_confusion, report

log = logging.getLogger(__name__)

BASE = "https://sourceforge.net/projects/ttc-3600/files/1.%20Original"
FILES = {"Original.arff": f"{BASE}/Original.arff/download", "Original.txt": f"{BASE}/Original.txt/download"}
ENCODING = "iso-8859-9"
TOPICS = ["ekonomi", "kultursanat", "saglik", "siyaset", "spor", "teknoloji"]


def download(dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        path = dest / name
        if path.exists() and path.stat().st_size > 0:
            continue
        log.info("İndiriliyor: %s", url)
        req = urllib.request.Request(url, headers={"User-Agent": "trsent"})
        with urllib.request.urlopen(req, timeout=300) as r, open(path, "wb") as f:
            f.write(r.read())
    return dest / "Original.arff"


def load_ttc(arff: Path, names: Path | None = None):
    """ARFF'yi (seyrek matris, etiketler, özellik adları) olarak okur."""
    with open(arff, encoding=ENCODING) as f:
        for i, line in enumerate(f):
            if line.strip().upper() == "@DATA":
                break
        else:
            raise ValueError(f"@DATA satırı bulunamadı: {arff}")
    df = pd.read_csv(arff, skiprows=i + 1, header=None, encoding=ENCODING, skip_blank_lines=True)
    y = df.iloc[:, -1].astype(str).str.strip().values
    X = sparse.csr_matrix(df.iloc[:, :-1].to_numpy(dtype=np.float32))
    feat = np.array([f"f{j}" for j in range(X.shape[1])], dtype=object)
    if names and names.exists():
        rows = [l.split("\t") for l in names.read_text(encoding=ENCODING).splitlines() if "\t" in l]
        m = {int(k.removeprefix("feature")): v.strip() for k, v in rows if k.startswith("feature")}
        feat = np.array([m.get(j, f"f{j}") for j in range(X.shape[1])], dtype=object)
    return X, y, feat


def make_pipe(model: str, k: int | None, selector: str) -> Pipeline:
    # Satırlar L2-normalize edilir (TfidfVectorizer varsayılanı gibi); x>0 örüntüsü değişmez, BNB etkilenmez
    steps = [("norm", Normalizer())]
    if k:
        steps.append(("sel", SelectKBest(chi2 if selector == "chi2" else _mi, k=k)))
    return Pipeline(steps + [("clf", MODELS[model]())])


def grid(quick: bool):
    ks = [1_000] if quick else [500, 1_000, 3_000]
    g = [(m, None, "-") for m in MODELS]
    g += [(m, k, s) for s in ["chi2", "mi"] for m in MODELS for k in ks]
    return g


def run(cfg: ExpConfig, paths: Paths, arff: str | Path | None = None, names: str | Path | None = None) -> None:
    out = paths.res("ttc")
    if arff is None:
        arff = download(paths.data / "ttc3600")
        names = names or paths.data / "ttc3600" / "Original.txt"
    X, y, feat = load_ttc(Path(arff), Path(names) if names else None)
    labels = sorted(set(y))
    idx_tr, idx_te = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=cfg.seed)
    Xtr, ytr, Xte, yte = X[idx_tr], y[idx_tr], X[idx_te], y[idx_te]
    json.dump({"n_belge": int(X.shape[0]), "n_ozellik": int(X.shape[1]), "n_train": len(ytr), "n_test": len(yte),
               "sinif_sayilari": pd.Series(y).value_counts().sort_index().to_dict()},
              open(out / "veri_ozeti.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    log.info("TTC-3600: %d belge, %d özellik, kategoriler=%s", X.shape[0], X.shape[1], labels)

    skf = list(StratifiedKFold(n_splits=cfg.n_folds, shuffle=True, random_state=cfg.seed).split(Xtr, ytr))
    rows = []
    for model, k, sel in grid(cfg.quick):
        f1s = []
        for tr, va in skf:
            p = make_pipe(model, k, sel).fit(Xtr[tr], ytr[tr]).predict(Xtr[va])
            f1s.append(metrics(ytr[va], p, labels)["macro_f1"])
        rows.append({"model": model, "selector": sel, "k": k or 0, "macro_f1": float(np.mean(f1s)),
                     "macro_std": float(np.std(f1s)), "fold_macro": [round(v, 4) for v in f1s]})
        log.info("CV %-13s %-4s k=%-5s macroF1=%.4f ± %.4f", model, sel, k or "-", rows[-1]["macro_f1"],
                 rows[-1]["macro_std"])
    cv = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    cv.to_csv(out / "cv.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    summ, tops = [], {}
    fig, axes = plt.subplots(1, len(MODELS), figsize=(5.2 * len(MODELS), 4.8))
    for ax, (model, best) in zip(axes, cv.groupby("model", sort=False).head(1).set_index("model").iterrows()):
        k = int(best["k"]) or None
        pipe = make_pipe(model, k, best["selector"])
        t0 = time.perf_counter(); pipe.fit(Xtr, ytr); fit_s = time.perf_counter() - t0
        p = pipe.predict(Xte)
        log.info("TEST %s (%s k=%s)\n%s", model, best["selector"], k or "-", report(yte, p, labels))
        summ.append({"model": model, "selector": best["selector"], "k": k or 0, **metrics(yte, p, labels),
                     "fit_s": fit_s})
        plot_confusion(yte, p, f"{model} ({best['selector']}, k={k or 'tümü'})", ax=ax, labels=labels)
        names_ = feat[pipe.named_steps["sel"].get_support()] if k else feat
        clf = pipe.named_steps["clf"]
        # NB için ham log-olasılık her sınıfta sık geçen ortak kelimeleri öne çıkarır; ortalamadan fark alınır
        W = clf.coef_ if hasattr(clf, "coef_") else clf.feature_log_prob_ - clf.feature_log_prob_.mean(0)
        tops[model] = {c: names_[np.argsort(W[i])[::-1][:20]].tolist() for i, c in enumerate(clf.classes_)}
    fig.tight_layout(); fig.savefig(out / "confusion.png", dpi=150); plt.close(fig)
    pd.DataFrame(summ).to_csv(out / "test_ozet.csv", index=False)
    json.dump(tops, open(out / "ayirt_edici_ozellikler.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
