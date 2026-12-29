"""LLM deneyini gerçek API'ye gitmeden, sahte bir istemciyle test eder."""
import json
import random
from types import SimpleNamespace

import pandas as pd
import pytest

pytest.importorskip("anthropic")

from trsent.cli import main  # noqa: E402
from trsent.config import ExpConfig, Paths  # noqa: E402
from trsent.experiments import llm_exp  # noqa: E402


class FakeMessages:
    def __init__(self, parent):
        self.parent = parent

    def create(self, **kw):
        self.parent.calls.append(kw)
        text = kw["messages"][0]["content"]
        if "REFUSE" in text:
            return SimpleNamespace(stop_reason="refusal", content=[], usage=None)
        label = ("olumlu" if any(w in text for w in ("güzel", "harika", "😍")) else
                 "olumsuz" if any(w in text for w in ("berbat", "kötü", "😡")) else "notr")
        return SimpleNamespace(stop_reason="end_turn",
                               content=[SimpleNamespace(type="text", text=json.dumps({"etiket": label}))],
                               usage=SimpleNamespace(input_tokens=50, output_tokens=5, cache_read_input_tokens=1000,
                                                    cache_creation_input_tokens=0))


class FakeClient:
    def __init__(self):
        self.calls = []
        self.messages = FakeMessages(self)
        self.beta = SimpleNamespace(messages=FakeMessages(self))


def test_classifier_parse_cache_and_fallback(tmp_path):
    # varsayılan Haiku'da sunucu taraflı fallback yok; Opus'ta istek fallback ile gönderilir
    assert llm_exp.LLMConfig().model == "claude-haiku-5-5"
    haiku = FakeClient()
    llm_exp.LLMClassifier(llm_exp.LLMConfig(workers=1), client=haiku, cache_path=tmp_path / "h.jsonl").predict(
        ["çok güzel"], llm_exp.build_system(None))
    assert "betas" not in haiku.calls[0] and "fallbacks" not in haiku.calls[0]

    cfg = llm_exp.LLMConfig(model="claude-opus-5-5", workers=2)
    client = FakeClient()
    clf = llm_exp.LLMClassifier(cfg, client=client, cache_path=tmp_path / "c.jsonl")
    labels, status = clf.predict(["çok güzel", "berbat", "REFUSE bu"], llm_exp.build_system(None))
    assert labels == ["olumlu", "olumsuz", "hata"] and status == ["ok", "ok", "ret"]
    assert all(c["betas"] == [llm_exp.FALLBACK_BETA] and c["fallbacks"] == "default" for c in client.calls)
    assert client.calls[0]["output_config"]["format"]["schema"]["properties"]["etiket"]["enum"]

    clf2 = llm_exp.LLMClassifier(cfg, client=FakeClient(), cache_path=tmp_path / "c.jsonl")
    assert clf2.predict(["çok güzel"], llm_exp.build_system(None))[0] == ["olumlu"]
    assert clf2.usage["api_istegi"] == 0 and clf2.usage["onbellekten"] == 1


def test_no_fallback_for_other_models():
    client = FakeClient()
    clf = llm_exp.LLMClassifier(llm_exp.LLMConfig(model="claude-haiku-5-5"), client=client)
    clf.classify("güzel", "x")
    assert "fallbacks" not in client.calls[0]


def test_run_end_to_end(tmp_path):
    random.seed(0)
    words = {"positive": "güzel harika 😍", "negative": "berbat kötü 😡", "notr": "tarih şehir nüfus"}
    rows = [(" ".join(random.choices(w.split(), k=2) + ["ürün", "kargo", f"k{i}"]), l)
            for l, w in words.items() for i in range(120)]
    csv = tmp_path / "veri.csv"
    pd.DataFrame(rows, columns=["text", "label"]).to_csv(csv, index=False)
    assert main(["prepare", "--root", str(tmp_path), "--data-file", str(csv), "--quick"]) == 0

    paths = Paths(tmp_path)
    llm_exp.run(ExpConfig(quick=True), paths, llm_exp.LLMConfig.quick(n_test_per_class=5, noise=True),
                client=FakeClient())
    preds = pd.read_csv(paths.results / "predictions" / "test_llm.csv")
    assert list(preds.columns) == ["id", "label", "LLM_zero", "LLM_few"] and len(preds) == 15
    summ = pd.read_csv(paths.results / "llm" / "test_ozet.csv")
    assert set(summ["model"]) == {"LLM_zero", "LLM_few"} and (summ["macro_f1"] > 0.9).all()
    assert (paths.results / "llm" / "gurultu.csv").exists()
    assert len(json.load(open(paths.results / "llm" / "few_shot_ornekleri.json", encoding="utf-8"))) == 9


def test_cli_requires_api_key(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    (tmp_path / "data/splits").mkdir(parents=True)
    (tmp_path / "data/splits/train.csv").write_text("text,label\n")
    assert main(["llm", "--root", str(tmp_path), "--quick"]) == 1


def test_irony_with_llm(tmp_path):
    import shutil
    from pathlib import Path as P
    from trsent.experiments import irony_exp
    random.seed(0)
    rows = [(f"güzel ürün k{i}", "positive") for i in range(60)] + [(f"berbat ürün k{i}", "negative") for i in range(60)] \
        + [(f"tarih şehir k{i}", "notr") for i in range(60)]
    csv = tmp_path / "veri.csv"
    pd.DataFrame(rows, columns=["text", "label"]).to_csv(csv, index=False)
    assert main(["prepare", "--root", str(tmp_path), "--data-file", str(csv), "--quick"]) == 0
    (tmp_path / "resources").mkdir()
    shutil.copy(P(__file__).resolve().parents[1] / "resources" / "ironi_test.csv", tmp_path / "resources")
    summ = irony_exp.run(Paths(tmp_path), llm_exp.LLMConfig(workers=2), client=FakeClient()).set_index("model")
    assert {"LLM_zero", "LLM_few"} <= set(summ.index)


def test_compare_classical_and_llm(tmp_path):
    from trsent.experiments import compare_exp
    assert main(["compare", "--root", str(tmp_path)]) == 1  # tahmin yok
    random.seed(0)
    words = {"positive": "güzel harika 😍", "negative": "berbat kötü 😡", "notr": "tarih şehir nüfus"}
    filler = "bu bir ve ama çok ürün kargo".split() + [f"k{i}" for i in range(300)]
    rows = [(" ".join(random.choices(w.split(), k=2) + random.choices(filler, k=6)), l)
            for l, w in words.items() for _ in range(150)]
    csv = tmp_path / "veri.csv"
    pd.DataFrame(rows, columns=["text", "label"]).to_csv(csv, index=False)
    assert main(["all", "--root", str(tmp_path), "--data-file", str(csv), "--quick"]) == 0
    llm_exp.run(ExpConfig(quick=True), Paths(tmp_path), llm_exp.LLMConfig.quick(n_test_per_class=10, noise=True),
                client=FakeClient())
    assert main(["compare", "--root", str(tmp_path), "--n-boot", "50"]) == 0
    out = tmp_path / "results" / "karsilastirma"
    full = pd.read_csv(out / "ozet_tum_test.csv")
    sub = pd.read_csv(out / "ozet_llm_alt.csv")
    assert set(full["aile"]) == {"klasik"} and set(sub["aile"]) == {"klasik", "llm"} and (sub["n"] == 30).all()
    mc = pd.read_csv(out / "mcnemar_llm_alt.csv")
    assert len(mc) == 7 * 6 // 2 and (mc["p_holm"] >= mc["p_value"]).all()
    assert len(pd.read_csv(out / "bootstrap_llm_alt.csv")) == 1
    drops = pd.read_csv(out / "gurultu_dusus.csv")
    assert {"klasik", "llm"} == set(drops["aile"])
    assert (out / "gurultu_karsilastirma.png").exists()
    assert compare_exp.family("BERTurk") == "transformer"

    eff = pd.read_csv(out / "verimlilik.csv")
    assert set(eff["aile"]) == {"klasik", "llm"} and eff["macro_f1_llm_alt"].notna().all()
    assert (eff.loc[eff["aile"] == "klasik", "maliyet_1000_ornek_usd"] == 0).all()
    assert (eff.loc[eff["aile"] == "llm", "maliyet_1000_ornek_usd"] > 0).all()
    for name in ("tum_test", "llm_alt"):
        assert (out / f"sinif_f1_{name}.png").exists()
        hm = pd.read_csv(out / f"hata_matrisi_{name}.csv")
        assert hm.groupby("model")["n"].sum().eq(full["n"].iloc[0] if name == "tum_test" else 30).all()
        ex = pd.read_csv(out / f"hata_ornekleri_{name}.csv")
        assert (ex["gercek"] != ex["tahmin"]).all() and ex["text"].notna().all()
        assert pd.read_csv(out / f"hata_ortusme_{name}.csv")["n"].sum() == (full["n"].iloc[0] if name == "tum_test" else 30)
        feats = pd.read_csv(out / f"hata_ozellik_{name}.csv")
        assert "emoji" in set(feats["ozellik"]) and feats["hata_var"].between(0, 1).all()

    assert main(["report", "--root", str(tmp_path)]) == 0
    text = (tmp_path / "reports" / "sonuclar.md").read_text(encoding="utf-8")
    assert "## 5b. Doğruluk – hız – maliyet" in text and "## 5c. Hata analizi: LLM alt kümesi" in text


def test_cost_counts_cached_hits_too(tmp_path):
    cfg = llm_exp.LLMConfig(model="claude-sonnet-5-5", workers=1)
    sysmsg = llm_exp.build_system(None)
    clf = llm_exp.LLMClassifier(cfg, client=FakeClient(), cache_path=tmp_path / "c.jsonl")
    b = clf.equiv_snapshot(); clf.predict(["güzel", "berbat"], sysmsg)
    first = clf.efficiency(b, clf.equiv_snapshot())
    # 2 örnek × (50 girdi × 2$ + 5 çıktı × 10$ + 1000 önbellek × 0.10$) / 1e6
    assert first["tahmini_maliyet_usd"] == pytest.approx(2 * (100 + 50 + 100) / 1e6)
    assert first["maliyet_1000_ornek_usd"] == pytest.approx(0.25)
    # ikinci çalıştırma önbellekten gelir ama eşdeğer maliyet aynı kalır
    clf2 = llm_exp.LLMClassifier(cfg, client=FakeClient(), cache_path=tmp_path / "c.jsonl")
    b = clf2.equiv_snapshot(); clf2.predict(["güzel", "berbat"], sysmsg)
    again = clf2.efficiency(b, clf2.equiv_snapshot())
    assert clf2.usage["api_istegi"] == 0
    assert again["tahmini_maliyet_usd"] == pytest.approx(first["tahmini_maliyet_usd"])
    assert again["gecikme_ms_ornek"] >= 0
    assert llm_exp.estimate_cost("bilinmeyen-model", {"input_tokens": 10}) != \
        llm_exp.estimate_cost("bilinmeyen-model", {"input_tokens": 10})  # NaN
