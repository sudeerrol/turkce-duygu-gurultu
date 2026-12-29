"""İroni testi — eşleştirilmiş meydan okuma seti (resources/ironi_test.csv).

Her çiftte aynı olumlu açılış ("Harika, ...", "Süper hizmet, ...") bir kez ironik
(gerçek duygu olumsuz), bir kez samimi (gerçek duygu olumlu) bir cümlede geçer.
Yüzeydeki olumlu kelimelere dayanan bir model samimi cümleleri bilir, ironik
olanlarda yanılır; iki doğruluk arasındaki fark bu bağımlılığı ölçer.

Değerlendirilen modeller: kayıtlı klasik modeller, varsa BERTurk ve `--llm` ile
Claude (zero- ve few-shot).

Hata türleri (ironi_hatalar.csv, ironi_hata_turleri.csv):
  yuzey_olumlu   ironik cümleye "olumlu" — yüzeydeki övgü kelimelerine kanma
  notr_kacis     ironik ya da samimi cümleye "notr" — duyguyu yakalayamama
  asiri_olumsuz  samimi cümleye "olumsuz" — ironi yokken ironi / olumsuzluk görme

Çıktılar (results/ironi/): tahminler.csv, ironi_ozet.csv, ironi.png,
  ironi_hatalar.csv, ironi_hata_turleri.csv
"""
from __future__ import annotations

import logging
import pandas as pd

from ..config import Paths
from ..data import LABELS
from ..evaluate import metrics
from ..preprocess import TRANSFORMER_CFG, preprocess_series

log = logging.getLogger(__name__)

def error_type(ironik: int, pred: str) -> str | None:
    if ironik:
        return None if pred == "olumsuz" else "yuzey_olumlu" if pred == "olumlu" else "notr_kacis"
    return None if pred == "olumlu" else "asiri_olumsuz" if pred == "olumsuz" else "notr_kacis"


ERROR_TYPES = ["yuzey_olumlu", "notr_kacis", "asiri_olumsuz"]


def error_table(df: pd.DataFrame, models: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(cümle × model hata listesi, model × hata türü sayıları)."""
    from .compare_exp import family
    rows = []
    for m in models:
        for _, r in df.iterrows():
            t = error_type(r["ironik"], r[m])
            if t:
                rows.append({"cift": r["cift"], "ironik": r["ironik"], "text": r["text"], "label": r["label"],
                             "model": m, "aile": family(m), "tahmin": r[m], "hata_turu": t})
    errs = pd.DataFrame(rows, columns=["cift", "ironik", "text", "label", "model", "aile", "tahmin", "hata_turu"])
    counts = (errs.groupby(["model", "hata_turu"]).size().unstack(fill_value=0)
              .reindex(index=models, columns=ERROR_TYPES, fill_value=0).reset_index())
    counts.insert(1, "aile", counts["model"].map(family))
    counts["toplam_hata"] = counts[ERROR_TYPES].sum(axis=1)
    # Her cümlede kaç model yanıldı: bütün ailelerin yanıldığı cümleler en zor ironiler
    if not errs.empty:
        n_wrong = errs.groupby("text")["model"].nunique()
        errs["yanilan_model_sayisi"] = errs["text"].map(n_wrong)
    return errs, counts


def summarize(df: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    rows = []
    ir, sa = df[df["ironik"] == 1], df[df["ironik"] == 0]
    present = [l for l in LABELS if l in set(df["label"])]
    for m in models:
        ok = df[m] == df["label"]
        both = ok.groupby(df["cift"]).all()
        rows.append({"model": m,
                     "dogruluk_ironik": float((ir[m] == ir["label"]).mean()),
                     "dogruluk_samimi": float((sa[m] == sa["label"]).mean()),
                     "ironikte_olumlu_orani": float((ir[m] == "olumlu").mean()),
                     "ironikte_notr_orani": float((ir[m] == "notr").mean()),
                     "samimide_olumsuz_orani": float((sa[m] == "olumsuz").mean()),
                     "cift_ikisi_dogru": float(both.mean()),
                     # sette nötr örnek yok: Macro-F1 yalnızca setteki sınıflar (olumlu, olumsuz) üzerinden;
                     # "notr" tahminleri ilgili sınıfta kaçırılmış örnek sayılır
                     "macro_f1": metrics(df["label"], df[m], labels=present)["macro_f1"]})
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
    return write_outputs(paths, df, list(preds))


BASE_COLS = ["id", "cift", "ironik", "label", "text"]


def rebuild(paths: Paths, extra: list[str] | None = None) -> pd.DataFrame | None:
    """Kayıtlı tahminler.csv dosyasından tabloları yeniden üretir (model ve API gerekmez).
    `extra`: başka bir makinede (ör. Kaggle'da BERTurk ile) üretilmiş tahminler.csv dosyaları;
    model sütunları id üzerinden eklenir."""
    path = paths.results / "ironi" / "tahminler.csv"
    if not path.exists():
        log.error("Kayıtlı tahmin yok: %s", path)
        return None
    df = pd.read_csv(path)
    for f in extra or []:
        e = pd.read_csv(f)
        new = [c for c in e.columns if c not in BASE_COLS]
        df = df.drop(columns=[c for c in new if c in df.columns]).merge(e[["id", *new]], on="id", how="left")
    models = [c for c in df.columns if c not in BASE_COLS]
    return write_outputs(paths, df, models)


def write_outputs(paths: Paths, df: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    # klasik → BERTurk → LLM sırası
    order = {"klasik": 0, "transformer": 1, "llm": 2}
    from .compare_exp import family
    models = sorted(models, key=lambda m: order[family(m)])
    out = paths.res("ironi")
    df[[c for c in BASE_COLS if c in df.columns] + models].to_csv(out / "tahminler.csv", index=False)
    preds = dict.fromkeys(models)
    summ = summarize(df, list(preds))
    summ.to_csv(out / "ironi_ozet.csv", index=False)
    log.info("İroni testi (%d çift):\n%s", df["cift"].nunique(), summ.round(3).to_string(index=False))
    errs, counts = error_table(df, list(preds))
    errs.to_csv(out / "ironi_hatalar.csv", index=False)
    counts.to_csv(out / "ironi_hata_turleri.csv", index=False)
    log.info("İroni hata türleri:\n%s", counts.to_string(index=False))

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
