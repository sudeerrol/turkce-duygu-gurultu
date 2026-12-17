"""Sonuç tablolarını results/ altındaki CSV/JSON dosyalarından üretir: reports/sonuclar.md.

Model eğitmez, API çağırmaz; hangi adımlar çalıştırıldıysa onların bölümlerini yazar.
Rapordaki sayılar elle kopyalanmaz, her zaman bu dosyadan alınır.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from ..config import Paths
from ..data import LABELS

log = logging.getLogger(__name__)


def md_table(df: pd.DataFrame, digits: int = 4) -> str:
    def fmt(v):
        if isinstance(v, float):
            return f"{v:.{digits}f}"
        return str(v).replace("|", "\\|")
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep, *rows])


def _read(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:  # ör. tek aile varken bootstrap tablosu boştur
        return None


def _n(v: int) -> str:
    return f"{v:,}".replace(",", ".")


def _img(rel: str, alt: str) -> str:
    return f"![{alt}](../results/{rel})"


def build(paths: Paths) -> str:
    r = paths.results
    parts = ["# Sonuç tabloları", "",
             "_Bu dosya `python main.py report` ile `results/` klasöründen otomatik üretilir; elle düzenlemeyin._", ""]
    metric_cols = ["macro_f1", "micro_f1"] + [f"F1_{l}" for l in LABELS]

    p = r / "data" / "veri_ozeti.json"
    if p.exists():
        d = json.load(open(p, encoding="utf-8"))
        parts += ["## 1. Veri", "",
                  f"- Veri seti: `{d['dataset']}`, ham boyut {_n(d['ham_boyut'])} satır",
                  f"- Sınıf başına en fazla {_n(d['n_per_class'])} örnek; eğitim {_n(d['train'])}, test {_n(d['test'])}",
                  f"- Test kümesinde emoji içeren metin oranı: {d['test_emoji_orani']:.3f}",
                  f"- Test kümesi parmak izi (`test_md5`): `{d['test_md5']}`", "",
                  md_table(pd.DataFrame(d["sinif_ozeti"])), "", _img("data/sinif_dagilimi.png", "Sınıf dağılımı"), ""]

    abl = _read(r / "classical" / "ablasyon_onisleme.csv")
    if abl is not None:
        base = abl.loc[abl["ablasyon"] == "tam_hat", "macro_f1"].iloc[0]
        abl = abl.assign(fark=abl["macro_f1"] - base)[["ablasyon", "macro_f1", "macro_std", "fark"]]
        parts += ["## 2. Ön işleme ablasyonu (LinearSVC, kelime TF-IDF, 5-katlı CV)", "",
                  "`fark`: tam hatta göre Macro-F1 değişimi (negatif = o adım faydalı).", "",
                  md_table(abl.sort_values("macro_f1", ascending=False)), ""]

    cv = _read(r / "classical" / "cv_klasik.csv")
    if cv is not None:
        parts += ["## 3. Klasik modeller: 5-katlı CV (en iyi 10)", "",
                  md_table(cv[["model", "feat", "selector", "k", "macro_f1", "macro_std", "micro_f1"]].head(10)), ""]
    bcv = _read(r / "berturk" / "cv_berturk.csv")
    if bcv is not None:
        parts += ["BERTurk 5-katlı CV: Macro-F1 = "
                  f"{bcv['macro_f1'].mean():.4f} ± {bcv['macro_f1'].std(ddof=0):.4f}", ""]

    tests = [t for t in (_read(r / f / "test_ozet.csv") for f in ("classical", "berturk", "llm")) if t is not None]
    if tests:
        t = pd.concat(tests, ignore_index=True)
        cols = ["model", "aile"] + [c for c in metric_cols if c in t.columns]
        if "n_test" in t.columns:
            cols.append("n_test")
        parts += ["## 4. Test sonuçları", "",
                  "LLM satırları test kümesinin sınıf-dengeli alt örneklemindedir (`n_test`); "
                  "aynı örneklerde karşılaştırma için 5. bölüme bakın.", "",
                  md_table(t[cols].sort_values("macro_f1", ascending=False)), ""]
        for f, name in (("classical", "Klasik"), ("berturk", "BERTurk"), ("llm", "LLM")):
            if (r / f / "confusion.png").exists():
                parts += [_img(f"{f}/confusion.png", f"{name} karmaşıklık matrisi"), ""]

    k = r / "karsilastirma"
    for name, title in (("tum_test", "tam test kümesi"), ("llm_alt", "LLM'in değerlendirildiği alt küme")):
        s = _read(k / f"ozet_{name}.csv")
        if s is None:
            continue
        parts += [f"## 5. Aileler arası karşılaştırma: {title} (n = {int(s['n'].iloc[0])})", "",
                  md_table(s[["model", "aile", "macro_f1", "micro_f1"]]), ""]
        mc = _read(k / f"mcnemar_{name}.csv")
        if mc is not None and not mc.empty:
            parts += ["McNemar (kesin) + Holm düzeltmesi:", "",
                      md_table(mc[["A", "B", "a_right_b_wrong", "a_wrong_b_right", "p_value", "p_holm", "anlamli_0.05"]]), ""]
        bs = _read(k / f"bootstrap_{name}.csv")
        if bs is not None and not bs.empty:
            parts += ["Ailelerin en iyileri arasında Macro-F1 farkı (A − B), eşleştirilmiş bootstrap %95 GA:", "",
                      md_table(bs), ""]

    eff = _read(k / "verimlilik.csv")
    if eff is not None and not eff.empty:
        cols = [c for c in ["model", "aile", "macro_f1", "macro_f1_llm_alt", "egitim_s", "cikarim_ms_ornek",
                            "gecikme_ms_ornek", "maliyet_1000_ornek_usd", "cihaz"] if c in eff.columns]
        parts += ["## 5b. Doğruluk – hız – maliyet", "",
                  "`cikarim_ms_ornek`: toplam çıkarım süresi / örnek sayısı (LLM'de paralel istekler ve önbellek "
                  "isabetleri dahil duvar saati). `gecikme_ms_ornek`: LLM'de tek bir API isteğinin ortalama yanıt "
                  "süresi. `maliyet_1000_ornek_usd`: LLM için token sayılarından hesaplanan tahmini API ücreti "
                  "(önbellekten gelen yanıtlar da sayılır); yerel modellerde 0, donanım `cihaz` sütununda.", "",
                  md_table(eff[cols]), ""]

    for name, title in (("tum_test", "tam test kümesi"), ("llm_alt", "LLM alt kümesi")):
        hm = _read(k / f"hata_ozellik_{name}.csv")
        ex = _read(k / f"hata_ornekleri_{name}.csv")
        ov = _read(k / f"hata_ortusme_{name}.csv")
        if hm is None and ex is None:
            continue
        parts += [f"## 5c. Hata analizi: {title}", "",
                  _img(f"karsilastirma/sinif_f1_{name}.png", "Sınıf bazında F1"), ""]
        if ov is not None and not ov.empty:
            parts += ["Ailelerin en iyi modelleri hangi örneklerde birlikte doğru / yanlış (D = doğru, Y = yanlış):", "",
                      md_table(ov, 3), ""]
        if hm is not None and not hm.empty:
            piv = hm.pivot_table(index="ozellik", columns="model", values="fark", sort=False).reset_index()
            nvar = hm.groupby("ozellik", sort=False)["n_var"].first().reset_index()
            parts += ["Metin özelliğine göre hata oranı farkı (özellik var − yok; pozitif = o özellik "
                      "hatayı artırıyor):", "", md_table(nvar.merge(piv, on="ozellik"), 3), ""]
        if ex is not None and not ex.empty:
            show = ex.groupby(["model", "gercek", "tahmin"], sort=False).head(2)
            show = show.assign(text=show["text"].astype(str).str.slice(0, 120))
            parts += [f"Hatalı örnekler (her karışıklık çiftinden 2; tamamı `results/karsilastirma/"
                      f"hata_ornekleri_{name}.csv`):", "", md_table(show[["model", "gercek", "tahmin", "text"]]), ""]

    drops = _read(k / "gurultu_dusus.csv")
    if drops is not None and not drops.empty:
        drops = drops.assign(kosul=drops["kind"] + " " + drops["rate"].map(lambda v: f"{v:g}"))
        piv = drops.pivot_table(index="model", columns="kosul", values="dusus", sort=False).reset_index()
        parts += ["## 6. Gürültü dayanıklılığı", "",
                  "Temiz sonuca göre Macro-F1 düşüşü (pozitif = kötüleşme). `drop_emoji`, emoji içeren alt "
                  "kümenin temiz sonucuyla karşılaştırılır.", "", md_table(piv, 3), "",
                  _img("karsilastirma/gurultu_karsilastirma.png", "Gürültü karşılaştırması"), ""]

    ir = _read(r / "ironi" / "ironi_ozet.csv")
    if ir is not None:
        parts += ["## 7. İroni testi (30 eşleştirilmiş çift)", "",
                  "`fark_samimi_eksi_ironik` büyüdükçe model yüzeydeki olumlu kelimelere daha çok dayanıyor demektir.", "",
                  md_table(ir[["model", "dogruluk_samimi", "dogruluk_ironik", "fark_samimi_eksi_ironik",
                               "ironikte_olumlu_orani", "cift_ikisi_dogru"]], 3), "",
                  _img("ironi/ironi.png", "İroni testi"), ""]
        it = _read(r / "ironi" / "ironi_hata_turleri.csv")
        if it is not None:
            parts += ["Hata türleri: `yuzey_olumlu` ironik cümleye olumlu (övgü kelimelerine kanma), `notr_kacis` "
                      "nötr deme, `asiri_olumsuz` samimi cümleye olumsuz.", "", md_table(it), ""]
            ih = _read(r / "ironi" / "ironi_hatalar.csv")
            if ih is not None and not ih.empty:
                hard = (ih.sort_values("yanilan_model_sayisi", ascending=False)
                        .drop_duplicates("text").head(5)[["text", "label", "yanilan_model_sayisi"]])
                parts += ["En çok modelin yanıldığı cümleler:", "", md_table(hard), ""]

    tt = _read(r / "ttc" / "test_ozet.csv")
    if tt is not None:
        tcv = _read(r / "ttc" / "cv.csv")
        parts += ["## 8. Ek görev: TTC-3600 konu sınıflandırma", ""]
        if tcv is not None:
            parts += ["5-katlı CV (her modelin en iyi 3 ayarı):", "",
                      md_table(tcv.groupby("model", sort=False).head(3)[["model", "selector", "k", "macro_f1", "macro_std"]]), ""]
        parts += ["Test (%20):", "", md_table(tt[["model", "selector", "k", "macro_f1", "micro_f1"]]), "",
                  _img("ttc/confusion.png", "TTC-3600 karmaşıklık matrisi"), ""]
    return "\n".join(parts).rstrip() + "\n"


def run(paths: Paths) -> Path:
    out = paths.root / "reports"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "sonuclar.md"
    path.write_text(build(paths), encoding="utf-8")
    log.info("Yazıldı: %s", path)
    return path
