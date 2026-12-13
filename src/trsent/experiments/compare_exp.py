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
"""
from __future__ import annotations

import logging

import pandas as pd

from ..config import Paths
from ..evaluate import bootstrap_f1_diff, metrics, pairwise_tests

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


def run(paths: Paths, n_boot: int = 2000, seed: int = 42) -> bool:
    out = paths.res("karsilastirma")
    full, sub = load_predictions(paths.results / "predictions")
    if full is None and sub is None:
        log.error("Tahmin dosyası yok. Önce classical / berturk / llm adımlarını çalıştırın.")
        return False
    last_summ = None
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
        last_summ = summ

    drops = noise_drops(paths.results)
    if not drops.empty:
        drops.to_csv(out / "gurultu_dusus.csv", index=False)
        # Her aileden, gürültü sonucu olan modeller arasında en iyisi
        ranked = last_summ[last_summ["model"].isin(set(drops["model"]))]
        models = ranked.groupby("aile", sort=False).head(1)["model"].tolist()
        plot_drops(drops, models, out / "gurultu_karsilastirma.png")
    return True
