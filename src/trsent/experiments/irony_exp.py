"""İroni testi — eşleştirilmiş meydan okuma seti (resources/ironi_test.csv).

Her çiftte aynı olumlu açılış ("Harika, ...", "Süper hizmet, ...") bir kez ironik
(gerçek duygu olumsuz), bir kez samimi (gerçek duygu olumlu) bir cümlede geçer.
Yüzeydeki olumlu kelimelere dayanan bir model samimi cümleleri bilir, ironik
olanlarda yanılır; iki doğruluk arasındaki fark bu bağımlılığı ölçer.

Değerlendirilen modeller: kayıtlı klasik modeller, varsa BERTurk ve `--llm` ile
Claude (zero- ve few-shot).

Çıktılar (results/ironi/): tahminler.csv, ironi_ozet.csv, ironi.png
"""
from __future__ import annotations

import logging
import pandas as pd

from ..config import Paths
from ..evaluate import metrics
from ..preprocess import TRANSFORMER_CFG, preprocess_series

log = logging.getLogger(__name__)

def summarize(df: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    rows = []
    ir, sa = df[df["ironik"] == 1], df[df["ironik"] == 0]
    for m in models:
        ok = df[m] == df["label"]
        both = ok.groupby(df["cift"]).all()
        rows.append({"model": m,
                     "dogruluk_ironik": float((ir[m] == ir["label"]).mean()),
                     "dogruluk_samimi": float((sa[m] == sa["label"]).mean()),
                     "ironikte_olumlu_orani": float((ir[m] == "olumlu").mean()),
                     "cift_ikisi_dogru": float(both.mean()),
                     "macro_f1": metrics(df["label"], df[m])["macro_f1"]})
    out = pd.DataFrame(rows)
    out["fark_samimi_eksi_ironik"] = out["dogruluk_samimi"] - out["dogruluk_ironik"]
    return out


def classical_predictions(paths: Paths, texts) -> dict[str, list[str]]:
    import joblib
    from .classical_exp import FULL
    clean = preprocess_series(texts, FULL)
    return {p.stem: list(joblib.load(p).predict(clean))
            for p in sorted((paths.models / "classical").glob("*.joblib"))}


def berturk_predictions(paths: Paths, texts) -> dict[str, list[str]]:
    mdir = paths.models / "berturk"
    if not (mdir / "config.json").exists():
        return {}
    from .berturk_exp import SentimentClassifier
    return {"BERTurk": SentimentClassifier(str(mdir)).predict(preprocess_series(texts, TRANSFORMER_CFG))}


def llm_predictions(paths: Paths, texts, lcfg, client=None) -> dict[str, list[str]]:
    from ..data import load_splits
    from .llm_exp import LLMClassifier, build_system, pick_few_shot
    train, _ = load_splits(paths.splits)
    clf = LLMClassifier(lcfg, client=client, cache_path=paths.data / "llm_cache.jsonl")
    prep = preprocess_series(texts, TRANSFORMER_CFG)
    out = {"LLM_zero": clf.predict(prep, build_system(None))[0],
           "LLM_few": clf.predict(prep, build_system(pick_few_shot(train, lcfg.k_shot_per_class, lcfg.seed)))[0]}
    log.info("LLM API kullanımı: %s", clf.usage)
    return out


def run(paths: Paths, lcfg=None, irony_file=None, client=None) -> pd.DataFrame | None:
    df = pd.read_csv(irony_file or paths.root / "resources" / "ironi_test.csv")
    preds = classical_predictions(paths, df["text"])
    preds.update(berturk_predictions(paths, df["text"]))
    if lcfg is not None:
        preds.update(llm_predictions(paths, df["text"], lcfg, client))
    if not preds:
        log.error("Değerlendirilecek model yok. Önce `python main.py classical` (ve/veya berturk) çalıştırın.")
        return None
    for name, p in preds.items():
        df[name] = p
    out = paths.res("ironi")
    df.to_csv(out / "tahminler.csv", index=False)
    summ = summarize(df, list(preds))
    summ.to_csv(out / "ironi_ozet.csv", index=False)
    log.info("İroni testi (%d çift):\n%s", df["cift"].nunique(), summ.round(3).to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    x = np.arange(len(summ))
    fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(summ)), 4))
    ax.bar(x - 0.2, summ["dogruluk_samimi"], 0.4, label="Samimi (olumlu)")
    ax.bar(x + 0.2, summ["dogruluk_ironik"], 0.4, label="İronik (olumsuz)")
    ax.set_xticks(x, summ["model"], rotation=30, ha="right"); ax.set_ylim(0, 1.05)
    ax.set_ylabel("Doğruluk"); ax.set_title("Aynı olumlu açılış: samimi ve ironik cümleler")
    ax.legend(); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(out / "ironi.png", dpi=150); plt.close(fig)
    return summ
