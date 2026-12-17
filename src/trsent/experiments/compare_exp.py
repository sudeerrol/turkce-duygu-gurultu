"""Aileler arası karşılaştırma: klasik, BERTurk ve LLM tahminlerini aynı test örneklerinde
karşılaştırır. Önceki adımların results/predictions/ altındaki ortak biçimli dosyalarını okur;
yeni model eğitmez, API çağırmaz.

LLM test kümesinin alt örnekleminde değerlendirildiği için iki karşılaştırma yapılır:
  tum_test   : tam test kümesi (klasik + BERTurk)
  llm_alt    : LLM'in değerlendirildiği id'ler (bütün modeller)

Çıktılar (results/karsilastirma/):
  ozet_<küme>.csv, mcnemar_<küme>.csv   McNemar (kesin) + Holm düzeltmesi, bütün çiftler
  bootstrap_<küme>.csv                  ailelerin en iyileri arasında Macro-F1 farkı, %95 GA
  gurultu_dusus.csv, gurultu_karsilastirma.png
  verimlilik.csv                        doğruluk – hız – maliyet (eğitim s, ms/örnek, USD/1000 örnek)

Hata analizi (her küme için, <küme> = tum_test | llm_alt):
  sinif_f1_<küme>.png                   sınıf bazında F1, bütün modeller
  hata_matrisi_<küme>.csv               model × gerçek × tahmin sayıları
  hata_ornekleri_<küme>.csv             her ailenin en iyi modeli için karışıklık çifti başına örnek metinler
  ortak_hatalar_<küme>.csv              ailelerin en iyilerinin hepsinin yanıldığı metinler
  hata_ortusme_<küme>.csv               hangi modeller doğru / yanlış: desen sayıları
  hata_ozellik_<küme>.csv               metin özelliğine göre hata oranı (emoji, uzatma, olumsuzluk, ...)
"""
from __future__ import annotations

import logging
import re

import numpy as np
import pandas as pd

from ..config import Paths
from ..data import LABELS
from ..evaluate import bootstrap_f1_diff, metrics, pairwise_tests
from ..noise import SLANG_WORDS, has_emoji
from ..preprocess import ELONG_RE, tr_lower

log = logging.getLogger(__name__)

PRED_FILES = {"klasik": "test_klasik.csv", "transformer": "test_berturk.csv", "llm": "test_llm.csv"}
NOISE_FILES = {"klasik": "classical", "transformer": "berturk", "llm": "llm"}


def family(model: str) -> str:
    return "llm" if model.startswith("LLM") else "transformer" if model == "BERTurk" else "klasik"


def load_predictions(pred_dir) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """(tam test tablosu, LLM alt küme tablosu) döndürür; olmayan aile atlanır."""
    full, llm = None, None
    for fam, fname in PRED_FILES.items():
        p = pred_dir / fname
        if not p.exists():
            continue
        df = pd.read_csv(p)
        if fam == "llm":
            llm = df
        else:
            full = df if full is None else full.merge(df, on=["id", "label"], how="inner")
    sub = None
    if llm is not None:
        sub = llm if full is None else full.merge(llm, on=["id", "label"], how="inner")
    return full, sub


def compare(df: pd.DataFrame, n_boot: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    models = [c for c in df.columns if c not in ("id", "label")]
    summ = pd.DataFrame([{"model": m, "aile": family(m), "n": len(df), **metrics(df["label"], df[m])}
                         for m in models]).sort_values("macro_f1", ascending=False)
    tests = pairwise_tests(df, models) if len(models) > 1 else pd.DataFrame()
    best = summ.groupby("aile", sort=False).head(1)["model"].tolist()
    boot = pd.DataFrame([{"A": a, "B": b, **bootstrap_f1_diff(df["label"], df[a], df[b], n_boot=n_boot, seed=seed)}
                         for i, a in enumerate(best) for b in best[i + 1:]])
    return summ, tests, boot


def noise_drops(results_dir) -> pd.DataFrame:
    """Her model ve gürültü koşulu için Macro-F1 ve temiz sonuca göre düşüş.
    drop_emoji, emoji içeren alt kümenin temiz sonucuyla karşılaştırılır."""
    parts = []
    for fam, sub in NOISE_FILES.items():
        p = results_dir / sub / "gurultu.csv"
        if p.exists():
            parts.append(pd.read_csv(p).assign(aile=fam))
    if not parts:
        return pd.DataFrame()
    rob = pd.concat(parts, ignore_index=True)
    rows = []
    for m, g in rob.groupby("model", sort=False):
        base = g.set_index("kind")["macro_f1"]
        for _, r in g[~g["kind"].isin(["temiz", "emoji_alt_kume_temiz"])].iterrows():
            ref = base.get("emoji_alt_kume_temiz" if r["kind"] == "drop_emoji" else "temiz")
            rows.append({"model": m, "aile": r["aile"], "kind": r["kind"], "rate": r["rate"],
                         "temiz_macro_f1": ref, "macro_f1": r["macro_f1"], "dusus": ref - r["macro_f1"]})
    return pd.DataFrame(rows)


def plot_drops(drops: pd.DataFrame, models: list[str], path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    d = drops[drops["model"].isin(models)].copy()
    d["kosul"] = d["kind"] + " " + d["rate"].map(lambda r: f"{r:g}")
    conds = list(dict.fromkeys(d["kosul"]))
    x, w = np.arange(len(conds)), 0.8 / max(len(models), 1)
    fig, ax = plt.subplots(figsize=(max(8, 0.9 * len(conds) * max(len(models), 1) / 2), 4.5))
    for i, m in enumerate(models):
        v = d[d["model"] == m].set_index("kosul").reindex(conds)["dusus"]
        ax.bar(x + (i - (len(models) - 1) / 2) * w, v, w, label=m)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x, conds, rotation=30, ha="right")
    ax.set_ylabel("Macro-F1 düşüşü (temiz − gürültülü)")
    ax.set_title("Gürültüye dayanıklılık: aileler arası karşılaştırma")
    ax.legend(); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# ---------------------------------------------------------------- verimlilik

def efficiency_table(results_dir, llm_alt_summ: pd.DataFrame | None = None) -> pd.DataFrame:
    """Her ailenin kendi test_ozet.csv dosyasından doğruluk, süre ve maliyet.
    Klasik ve BERTurk tam testte, LLM alt örneklemde ölçülür; ortak karşılaştırma için
    llm_alt kümesindeki Macro-F1 ayrı sütunda verilir. Yerel modellerin API maliyeti 0'dır
    (donanım maliyeti `cihaz` sütununda belirtilir)."""
    rows = []
    for fam, sub in NOISE_FILES.items():
        p = results_dir / sub / "test_ozet.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        for _, r in df.iterrows():
            if fam == "llm":
                row = {"egitim_s": 0.0, "cikarim_ms_ornek": r.get("cikarim_ms_ornek", np.nan),
                       "gecikme_ms_ornek": r.get("gecikme_ms_ornek", np.nan),
                       "maliyet_1000_ornek_usd": r.get("maliyet_1000_ornek_usd", np.nan),
                       "cihaz": f"API ({r.get('cfg_model', '?')}, {r.get('cfg_workers', '?')} paralel)",
                       "n_test": r.get("n_test", np.nan)}
            else:
                ms = r.get("infer_ms_per_ex", np.nan)
                row = {"egitim_s": r.get("fit_s", np.nan), "cikarim_ms_ornek": ms, "gecikme_ms_ornek": ms,
                       "maliyet_1000_ornek_usd": 0.0, "cihaz": r.get("cihaz", "cpu"), "n_test": np.nan}
            rows.append({"model": r["model"], "aile": fam, "macro_f1": r["macro_f1"], **row})
    out = pd.DataFrame(rows)
    if not out.empty and llm_alt_summ is not None:
        out = out.merge(llm_alt_summ[["model", "macro_f1"]].rename(columns={"macro_f1": "macro_f1_llm_alt"}),
                        on="model", how="left")
    return out


# ---------------------------------------------------------------- hata analizi

NEGATION_RE = re.compile(r"\b(değil\w*|yok|hiç|asla|hiçbir)\b")
CONTRAST_RE = re.compile(r"\b(ama|fakat|ancak|lakin|rağmen|oysa)\b")
TR_CHARS = set("çğıöşüÇĞİÖŞÜ")
_SLANG_SET = set(SLANG_WORDS.values())

# Hata oranının hangi metin özelliklerinde arttığını görmek için basit, açıklanabilir bayraklar
TEXT_FEATURES = {
    "emoji": has_emoji,
    "harf_uzatma": lambda t: bool(ELONG_RE.search(t)),
    "turkce_karakter_yok": lambda t: not (set(t) & TR_CHARS),
    "olumsuzluk": lambda t: bool(NEGATION_RE.search(tr_lower(t))),
    "zitlik_baglaci": lambda t: bool(CONTRAST_RE.search(tr_lower(t))),
    "kisaltma_argo": lambda t: bool(set(re.findall(r"\w+", tr_lower(t))) & _SLANG_SET),
    "soru": lambda t: "?" in t,
    "kisa_5_kelime": lambda t: len(t.split()) <= 5,
    "uzun_30_kelime": lambda t: len(t.split()) >= 30,
}


def best_per_family(summ: pd.DataFrame) -> list[str]:
    return summ.sort_values("macro_f1", ascending=False).groupby("aile", sort=False).head(1)["model"].tolist()


def confusion_long(df: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    rows = []
    for m in models:
        c = df.groupby(["label", m]).size()
        for (t, p), n in c.items():
            rows.append({"model": m, "gercek": t, "tahmin": p, "n": int(n), "hata": t != p})
    return pd.DataFrame(rows)


def error_examples(df: pd.DataFrame, models: list[str], per_pair: int = 10, seed: int = 42) -> pd.DataFrame:
    """Her model ve (gerçek, tahmin) karışıklık çifti için en fazla `per_pair` örnek.
    Diğer modellerin aynı metne verdiği tahminler de yan sütunlarda durur."""
    parts = []
    for m in models:
        wrong = df[df[m] != df["label"]]
        for (t, p), g in wrong.groupby(["label", m]):
            g = g.sample(min(len(g), per_pair), random_state=seed)
            parts.append(g[["id", "label", "text", *models]].assign(model=m, gercek=t, tahmin=p))
    if not parts:
        return pd.DataFrame(columns=["model", "gercek", "tahmin", "id", "text", *models])
    out = pd.concat(parts, ignore_index=True)
    return out[["model", "gercek", "tahmin", "id", "text", *models]]


def common_errors(df: pd.DataFrame, models: list[str], n: int = 50, seed: int = 42) -> pd.DataFrame:
    wrong = np.logical_and.reduce([df[m] != df["label"] for m in models])
    d = df[wrong]
    return d.sample(min(len(d), n), random_state=seed)[["id", "label", "text", *models]]


def overlap_patterns(df: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """'BERTurk doğru, SVC_char yanlış' gibi desenlerin sayısı."""
    ok = pd.DataFrame({m: df[m] == df["label"] for m in models})
    pat = ok.apply(lambda r: ", ".join(f"{m}:{'D' if v else 'Y'}" for m, v in r.items()), axis=1)
    c = pat.value_counts()
    return pd.DataFrame({"desen": c.index, "n": c.values, "oran": c.values / len(df)})


def feature_error_rates(df: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    texts = df["text"].fillna("").astype(str)
    rows = []
    for feat, fn in TEXT_FEATURES.items():
        mask = texts.map(fn).to_numpy(bool)
        if mask.sum() == 0:
            continue
        for m in models:
            wrong = (df[m] != df["label"]).to_numpy()
            rows.append({"ozellik": feat, "model": m, "n_var": int(mask.sum()), "n_yok": int((~mask).sum()),
                         "hata_var": float(wrong[mask].mean()),
                         "hata_yok": float(wrong[~mask].mean()) if (~mask).any() else np.nan})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["fark"] = out["hata_var"] - out["hata_yok"]
    return out


def plot_class_f1(summ: pd.DataFrame, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    models = summ["model"].tolist()
    x, w = np.arange(len(LABELS)), 0.8 / max(len(models), 1)
    fig, ax = plt.subplots(figsize=(max(7, 1.1 * len(models) + 3), 4.2))
    for i, m in enumerate(models):
        r = summ.set_index("model").loc[m]
        ax.bar(x + (i - (len(models) - 1) / 2) * w, [r[f"F1_{l}"] for l in LABELS], w, label=m)
    ax.set_xticks(x, LABELS); ax.set_ylim(0, 1.02); ax.set_ylabel("F1")
    ax.set_title("Sınıf bazında F1")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1)); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def error_analysis(df: pd.DataFrame, summ: pd.DataFrame, texts: pd.DataFrame | None, out, name: str,
                   seed: int = 42) -> None:
    models = summ["model"].tolist()
    best = best_per_family(summ)
    d = df.merge(texts, on="id", how="left") if texts is not None else df.assign(text=np.nan)
    plot_class_f1(summ, out / f"sinif_f1_{name}.png")
    confusion_long(d, models).to_csv(out / f"hata_matrisi_{name}.csv", index=False)
    error_examples(d, best, seed=seed).to_csv(out / f"hata_ornekleri_{name}.csv", index=False)
    common_errors(d, best, seed=seed).to_csv(out / f"ortak_hatalar_{name}.csv", index=False)
    overlap_patterns(d, best).to_csv(out / f"hata_ortusme_{name}.csv", index=False)
    if texts is not None:
        feature_error_rates(d, best).to_csv(out / f"hata_ozellik_{name}.csv", index=False)


def run(paths: Paths, n_boot: int = 2000, seed: int = 42) -> bool:
    out = paths.res("karsilastirma")
    full, sub = load_predictions(paths.results / "predictions")
    if full is None and sub is None:
        log.error("Tahmin dosyası yok. Önce classical / berturk / llm adımlarını çalıştırın.")
        return False
    texts_path = paths.splits / "test.csv"
    texts = pd.read_csv(texts_path)[["id", "text"]] if texts_path.exists() else None
    last_summ, summs = None, {}
    for name, df in [("tum_test", full), ("llm_alt", sub)]:
        if df is None:
            continue
        summ, tests, boot = compare(df, n_boot, seed)
        summ.to_csv(out / f"ozet_{name}.csv", index=False)
        tests.to_csv(out / f"mcnemar_{name}.csv", index=False)
        boot.to_csv(out / f"bootstrap_{name}.csv", index=False)
        log.info("[%s] n=%d\n%s", name, len(df), summ[["model", "aile", "macro_f1", "micro_f1"]].round(4)
                 .to_string(index=False))
        if not tests.empty:
            log.info("[%s] McNemar + Holm:\n%s", name, tests.round(4).to_string(index=False))
        error_analysis(df, summ, texts, out, name, seed=seed)
        last_summ = summs[name] = summ

    eff = efficiency_table(paths.results, summs.get("llm_alt"))
    if not eff.empty:
        eff.to_csv(out / "verimlilik.csv", index=False)
        log.info("Doğruluk – hız – maliyet:\n%s", eff.round(4).to_string(index=False))

    drops = noise_drops(paths.results)
    if not drops.empty:
        drops.to_csv(out / "gurultu_dusus.csv", index=False)
        # Her aileden, gürültü sonucu olan modeller arasında en iyisi
        ranked = last_summ[last_summ["model"].isin(set(drops["model"]))]
        models = ranked.groupby("aile", sort=False).head(1)["model"].tolist()
        plot_drops(drops, models, out / "gurultu_karsilastirma.png")
    return True
