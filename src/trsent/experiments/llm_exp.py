"""Adım 4 — Büyük dil modeli (Claude API) ile zero-shot ve few-shot sınıflandırma.

İnce ayar yapılmaz: model yalnızca talimatla (zero-shot) ya da talimata eklenen,
eğitim kümesinden sabit tohumla seçilmiş örneklerle (few-shot) etiketler.
API ücretli olduğu için test kümesinin sınıf-dengeli bir alt örneklemi kullanılır
(varsayılan sınıf başına 200 → 600 metin). Gürültü dayanıklılığı few-shot ayarıyla,
aynı alt örneklemin gürültülü kopyaları üzerinde ölçülür.

Yanıtlar `data/llm_cache.jsonl` dosyasında önbelleklenir: komut yarıda kesilir ya da
tekrar çalıştırılırsa daha önce sorulan metinler için yeniden ücret ödenmez.

Çıktılar:
  results/llm/test_ozet.csv (Macro-F1, süre, token ve tahmini USD maliyet), confusion.png, gurultu.csv, few_shot_ornekleri.json
  results/predictions/test_llm.csv, noisy_llm.csv
  data/llm_cache.jsonl                         (git'e eklenmez)
"""
from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from ..config import ExpConfig, Paths
from ..data import LABELS, load_splits
from ..evaluate import metrics, plot_confusion, report
from ..preprocess import TRANSFORMER_CFG, preprocess_series

log = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-haiku-5-5"  # raporlanan sonuçlar bu modelle üretildi
# Sunucu tarafı ret yedeği (refusal fallback) yalnızca bu modellerde var
FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5", "claude-fable-5-2", "claude-fable-5-1"}
FALLBACK_BETA = "server-side-fallback-2026-07-01"

TOKEN_KEYS = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")

# USD / milyon token: (girdi, çıktı, önbellekten okuma, önbelleğe yazma)
# Kaynak: Anthropic fiyat tablosu (Kasım 2026). Önbelleğe yazma = 1,25 × girdi (5 dk önbellek).
# Fiyat değişirse yalnızca bu tabloyu güncelleyin; bilinmeyen modelde maliyet NaN yazılır.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00, 0.20, 5.00),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10, 2.50),
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
}


def estimate_cost(model: str, tokens: dict) -> float:
    """Token sayılarından tahmini USD maliyet."""
    if model not in PRICES:
        return float("nan")
    return sum(tokens.get(k, 0) * p for k, p in zip(TOKEN_KEYS, PRICES[model])) / 1e6


FAIL = "hata"  # yanıt alınamayan örneklerin tahmini; metriklerde yanlış sayılır

OUTPUT_FORMAT = {
    "type": "json_schema",
    "schema": {
        "type": "object",
        "properties": {"etiket": {"type": "string", "enum": LABELS}},
        "required": ["etiket"],
        "additionalProperties": False,
    },
}

INSTRUCTION = """Sen Türkçe sosyal medya metinlerinin duygusunu etiketleyen bir uzmansın.
Her metni şu üç sınıftan birine ata:
- olumlu: memnuniyet, övgü, sevinç, beğeni
- olumsuz: şikâyet, öfke, hayal kırıklığı, eleştiri
- notr: belirgin bir duygu taşımayan bilgi, haber, tanım veya soru

Metinlerde yazım hataları, Türkçe karakter kaybı (ş yerine s gibi), harf uzatma ve emoji
bulunabilir; bunları yazarın kastettiği anlama göre yorumla. İroni veya alay varsa
yüzeydeki kelimelere değil kastedilen duyguya göre karar ver. <url> ve <user>
maskelenmiş bağlantı ve kullanıcı adlarıdır."""


@dataclass
class LLMConfig:
    model: str = DEFAULT_MODEL
    effort: str = "low"             # sınıflandırma için düşük çaba yeterli ve ucuz
    n_test_per_class: int = 200
    k_shot_per_class: int = 3
    noise: bool = True
    workers: int = 8
    max_tokens: int = 2048
    seed: int = 42

    @classmethod
    def quick(cls, **kw):
        kw.setdefault("n_test_per_class", 20)
        kw.setdefault("noise", False)
        return cls(**kw)


def pick_few_shot(train: pd.DataFrame, k: int, seed: int, min_len=20, max_len=200) -> list[dict]:
    """Her sınıftan k kısa örnek; sırası sınıflar arasında karıştırılır (etiket sırası ipucu vermesin)."""
    pool = train[train["text"].str.len().between(min_len, max_len)]
    if pool.groupby("label").size().reindex(LABELS, fill_value=0).min() < k:
        pool = train
    shots = pd.concat([g.sample(min(len(g), k), random_state=seed) for _, g in pool.groupby("label")])
    shots = shots.sample(frac=1, random_state=seed)
    return [{"text": t, "label": l} for t, l in zip(preprocess_series(shots["text"], TRANSFORMER_CFG),
                                                      shots["label"])]


def build_system(shots: list[dict] | None) -> str:
    if not shots:
        return INSTRUCTION
    ex = "\n\n".join(f"Metin: {s['text']}\nEtiket: {s['label']}" for s in shots)
    return f"{INSTRUCTION}\n\nÖrnekler:\n\n{ex}"


class LLMClassifier:
    """Claude API ile tek metin sınıflandırma; disk önbelleği ve eşzamanlı istekler."""

    def __init__(self, cfg: LLMConfig, client=None, cache_path: str | Path | None = None):
        if client is None:
            import anthropic
            client = anthropic.Anthropic(max_retries=5)
        self.cfg, self.client = cfg, client
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache: dict[str, dict] = {}
        # usage: bu çalıştırmada gerçekten ödenen istekler.
        # equiv: önbellekten gelenler dahil "her örnek API'ye sorulsaydı" eşdeğeri; maliyet ve
        # gecikme tablosu bundan hesaplanır, böylece komutu yeniden çalıştırmak sonucu değiştirmez.
        self.usage = {"api_istegi": 0, **{k: 0 for k in TOKEN_KEYS}, "onbellekten": 0}
        self.equiv = {"ornek": 0, **{k: 0 for k in TOKEN_KEYS}, "gecikme_s": 0.0, "gecikme_n": 0}
        self._lock = threading.Lock()
        if self.cache_path and self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    self.cache[r["key"]] = r

    def _key(self, system: str, text: str) -> str:
        raw = json.dumps([self.cfg.model, self.cfg.effort, system, text], ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _call(self, system: str, text: str):
        kwargs = dict(
            model=self.cfg.model, max_tokens=self.cfg.max_tokens,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": f"Metin: {text}"}],
            output_config={"effort": self.cfg.effort, "format": OUTPUT_FORMAT},
        )
        if self.cfg.model in FALLBACK_MODELS:
            return self.client.beta.messages.create(betas=[FALLBACK_BETA], fallbacks="default", **kwargs)
        return self.client.messages.create(**kwargs)

    @staticmethod
    def _parse(resp) -> tuple[str, str]:
        if resp.stop_reason == "refusal":
            return FAIL, "ret"
        if resp.stop_reason == "max_tokens":
            return FAIL, "kesildi"
        text = next((b.text for b in resp.content if b.type == "text"), "")
        try:
            label = json.loads(text)["etiket"]
        except (json.JSONDecodeError, KeyError, TypeError):
            return FAIL, "gecersiz_yanit"
        return (label, "ok") if label in LABELS else (FAIL, "gecersiz_yanit")

    def classify(self, text: str, system: str) -> tuple[str, str]:
        import anthropic
        key = self._key(system, text)
        with self._lock:
            if key in self.cache:
                self.usage["onbellekten"] += 1
                r = self.cache[key]
                self._add_equiv(r)
                return r["label"], r["status"]
        t0 = time.perf_counter()
        try:
            resp = self._call(system, text)
        except (anthropic.RateLimitError, anthropic.InternalServerError, anthropic.APIConnectionError) as e:
            # SDK kendi denemelerini tüketti; önbelleğe yazılmaz, sonraki çalıştırmada yeniden sorulur
            log.warning("API hatası (%s): %s", type(e).__name__, str(e)[:200])
            return FAIL, "api_hatasi"
        latency = time.perf_counter() - t0
        label, status = self._parse(resp)
        u = getattr(resp, "usage", None)
        tokens = {k: int(getattr(u, k, 0) or 0) for k in TOKEN_KEYS}
        with self._lock:
            self.usage["api_istegi"] += 1
            for k, v in tokens.items():
                self.usage[k] += v
            rec = {"key": key, "label": label, "status": status, **tokens, "sure_s": round(latency, 4)}
            self._add_equiv(rec)
            self.cache[key] = rec
            if self.cache_path:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.cache_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return label, status

    def _add_equiv(self, rec: dict) -> None:
        """Kilit altında çağrılır. Eski önbellek kayıtlarında token yoksa 0 sayılır."""
        self.equiv["ornek"] += 1
        for k in TOKEN_KEYS:
            self.equiv[k] += int(rec.get(k, 0) or 0)
        if rec.get("sure_s") is not None:
            self.equiv["gecikme_s"] += rec["sure_s"]
            self.equiv["gecikme_n"] += 1

    def equiv_snapshot(self) -> dict:
        with self._lock:
            return dict(self.equiv)

    def efficiency(self, before: dict, after: dict) -> dict:
        """İki anlık görüntü arasındaki örnekler için token, maliyet ve gecikme özeti."""
        d = {k: after[k] - before[k] for k in after}
        n = max(d["ornek"], 1)
        cost = estimate_cost(self.cfg.model, d)
        lat_n = d["gecikme_n"]
        return {**{k: d[k] for k in TOKEN_KEYS},
                "tahmini_maliyet_usd": cost,
                "maliyet_1000_ornek_usd": cost / n * 1000,
                # tek isteğin ortalama yanıt süresi (paralellikten bağımsız)
                "gecikme_ms_ornek": d["gecikme_s"] / lat_n * 1000 if lat_n else float("nan")}

    def predict(self, texts, system: str) -> tuple[list[str], list[str]]:
        texts = list(texts)
        done = [0]

        def one(t):
            r = self.classify(t, system)
            with self._lock:
                done[0] += 1
                if done[0] % 100 == 0 or done[0] == len(texts):
                    log.info("  %d / %d", done[0], len(texts))
            return r

        with ThreadPoolExecutor(max_workers=self.cfg.workers) as ex:
            out = list(ex.map(one, texts))
        return [o[0] for o in out], [o[1] for o in out]


def sample_test(test: pd.DataFrame, n_per_class: int, seed: int) -> pd.DataFrame:
    parts = [g.sample(min(len(g), n_per_class), random_state=seed) for _, g in test.groupby("label")]
    return pd.concat(parts).sort_values("id").reset_index(drop=True)


def run(cfg: ExpConfig, paths: Paths, lcfg: LLMConfig | None = None, client=None) -> None:
    from .classical_exp import robustness_table
    lcfg = lcfg or (LLMConfig.quick(seed=cfg.seed) if cfg.quick else LLMConfig(seed=cfg.seed))
    train, test = load_splits(paths.splits)
    test = sample_test(test, lcfg.n_test_per_class, lcfg.seed)
    noisy = pd.read_csv(paths.splits / "noisy_test.csv")
    noisy = noisy[noisy["id"].isin(test["id"])].reset_index(drop=True)
    out, pred_dir = paths.res("llm"), paths.res("predictions")
    prep = lambda s: preprocess_series(s, TRANSFORMER_CFG)

    shots = pick_few_shot(train, lcfg.k_shot_per_class, lcfg.seed)
    json.dump(shots, open(out / "few_shot_ornekleri.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    modes = {"LLM_zero": build_system(None), "LLM_few": build_system(shots)}

    clf = LLMClassifier(lcfg, client=client, cache_path=paths.data / "llm_cache.jsonl")
    planned = 2 * len(test) + (len(noisy) if lcfg.noise else 0)
    log.info("LLM: model=%s effort=%s | test=%d metin | planlanan istek=%d (önbellekte olanlar ücretsiz)",
             lcfg.model, lcfg.effort, len(test), planned)

    preds, summ = test[["id", "label"]].copy(), []
    for name, system in modes.items():
        log.info("%s çalışıyor...", name)
        before, t0 = clf.equiv_snapshot(), time.perf_counter()
        p, st = clf.predict(prep(test["text"]), system)
        sec = time.perf_counter() - t0
        eff = clf.efficiency(before, clf.equiv_snapshot())
        preds[name] = p
        log.info("TEST %s\n%s", name, report(test["label"], p))
        summ.append({"model": name, "aile": "llm", **metrics(test["label"], p),
                     "n_test": len(test), "basarisiz": sum(s != "ok" for s in st),
                     "sure_s": sec,  # duvar saati; workers kadar paralel istek, önbellek isabetleri dahil
                     "cikarim_ms_ornek": sec / max(len(test), 1) * 1000,
                     **eff, **{f"cfg_{k}": v for k, v in asdict(lcfg).items()}})
    preds.to_csv(pred_dir / "test_llm.csv", index=False)

    if lcfg.noise and not noisy.empty:
        log.info("Gürültülü test (LLM_few): %d metin", len(noisy))
        p, _ = clf.predict(prep(noisy["text"]), modes["LLM_few"])
        npred = noisy[["id", "label", "kind", "rate"]].assign(LLM_few=p)
        npred.to_csv(pred_dir / "noisy_llm.csv", index=False)
        robustness_table(preds, npred, ["LLM_few"]).to_csv(out / "gurultu.csv", index=False)

    pd.DataFrame(summ).assign(**{f"toplam_{k}": v for k, v in clf.usage.items()}).to_csv(
        out / "test_ozet.csv", index=False)
    log.info("API kullanımı: %s", clf.usage)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(modes), figsize=(4.3 * len(modes), 4))
    for ax, name in zip(axes, modes):
        plot_confusion(test["label"], preds[name], name, ax=ax)
    fig.tight_layout(); fig.savefig(out / "confusion.png", dpi=150); plt.close(fig)
