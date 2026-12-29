"""Komut satırı arayüzü:  python main.py <adım> [seçenekler]

Adımlar:
  prepare     Veriyi indir, sabit bölünmeyi ve gürültülü test setlerini üret
  classical   Klasik modeller: ablasyon, 5-katlı CV, test, gürültü dayanıklılığı
  berturk     BERTurk ince ayarı + test + gürültü dayanıklılığı (GPU önerilir)
  llm         Claude API ile zero-shot / few-shot sınıflandırma (.env içinde ANTHROPIC_API_KEY)
  compare     Aileler arası karşılaştırma: McNemar + Holm, bootstrap GA, gürültü düşüşü grafiği
  ironi       İroni testi: eşleştirilmiş ironik/samimi cümlelerde bütün kayıtlı modeller
  ttc         Ek görev: TTC-3600 haber konu sınıflandırma (klasik modeller)
  all         prepare + classical
  report      results/ klasöründen sonuç tablolarını üret (reports/sonuclar.md)
  demo        Tarayıcıda demo arayüzü (Gradio): bütün modeller + gürültü ekleme
  predict     Tek bir metin için tahmin (eğitilmiş klasik model ile)
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

from .config import ExpConfig, Paths


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--root", default=".", help="Proje kök dizini (varsayılan: bulunulan dizin)")
    p.add_argument("--quick", action="store_true",
                   help="Hızlı mod: sınıf başına 2.000 örnek ve kısaltılmış ızgara (~3-5 dk)")
    p.add_argument("--n-per-class", type=int, default=None, help="Sınıf başına örnek sayısı (varsayılan 10.000)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-file", default=None,
                   help="İnternet yoksa: text,label kolonlu yerel CSV (HF yerine kullanılır)")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="main.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, help_ in [("prepare", "Veri hazırlama"), ("classical", "Klasik model deneyleri"),
                        ("all", "prepare + classical")]:
        _common(sub.add_parser(name, help=help_))
    bp = sub.add_parser("berturk", help="BERTurk ince ayarı (GPU önerilir; --quick CPU'da ~5 dk)")
    _common(bp)
    bp.add_argument("--model-name", default="dbmdz/bert-base-turkish-cased")
    bp.add_argument("--epochs", type=int, default=None)
    bp.add_argument("--batch-size", type=int, default=None)
    bp.add_argument("--max-len", type=int, default=None)
    bp.add_argument("--lr", type=float, default=None)
    bp.add_argument("--cv", action="store_true", help="Ayrıca 5-katlı çapraz doğrulama yap (5x süre)")
    lp = sub.add_parser("llm", help="Claude API ile zero/few-shot sınıflandırma (ücretli API)")
    _common(lp)
    lp.add_argument("--model", default=None, help="Claude modeli (varsayılan: claude-haiku-5-5)")
    lp.add_argument("--effort", default=None, choices=["low", "medium", "high", "xhigh", "max"])
    lp.add_argument("--n-test", type=int, default=None,
                    help="Sınıf başına test örneği (varsayılan 200; --quick ile 20)")
    lp.add_argument("--k-shot", type=int, default=None, help="Few-shot için sınıf başına örnek (varsayılan 3)")
    lp.add_argument("--workers", type=int, default=None, help="Eşzamanlı istek sayısı (varsayılan 8)")
    lp.add_argument("--no-noise", action="store_true", help="Gürültülü test setini atla (maliyeti azaltır)")
    cp = sub.add_parser("compare", help="Klasik / BERTurk / LLM karşılaştırması (önceki adımların tahminleri)")
    cp.add_argument("--root", default="."); cp.add_argument("--seed", type=int, default=42)
    cp.add_argument("--n-boot", type=int, default=2000, help="Bootstrap tekrar sayısı")
    ip = sub.add_parser("ironi", help="İroni testi (kayıtlı modeller; --llm ile Claude da)")
    ip.add_argument("--root", default=".")
    ip.add_argument("--llm", action="store_true", help="Claude ile zero/few-shot da değerlendir (ücretli API)")
    ip.add_argument("--model", default=None, help="--llm için Claude modeli (varsayılan: claude-haiku-5-5)")
    ip.add_argument("--effort", default=None, choices=["low", "medium", "high", "xhigh", "max"])
    ip.add_argument("--kayitli", action="store_true",
                    help="Model çalıştırma; results/ironi/tahminler.csv'den tabloları yeniden üret")
    ip.add_argument("--ekle", nargs="*", default=None,
                    help="--kayitli ile: başka makinede üretilmiş tahminler.csv dosyalarını ekle (ör. Kaggle BERTurk)")
    tp = sub.add_parser("ttc", help="TTC-3600 konu sınıflandırma (veri SourceForge'dan indirilir)")
    tp.add_argument("--root", default="."); tp.add_argument("--quick", action="store_true")
    tp.add_argument("--seed", type=int, default=42)
    tp.add_argument("--ttc-file", default=None, help="İnternet yoksa: yerel Original.arff yolu")
    tp.add_argument("--ttc-names", default=None, help="İsteğe bağlı: özellik adları (Original.txt)")
    rp = sub.add_parser("report", help="Sonuç tablolarını üret: reports/sonuclar.md")
    rp.add_argument("--root", default=".")
    dp = sub.add_parser("demo", help="Gradio demo arayüzü (pip install gradio)")
    dp.add_argument("--root", default="."); dp.add_argument("--port", type=int, default=7860)
    dp.add_argument("--share", action="store_true", help="Geçici herkese açık Gradio bağlantısı oluştur")
    dp.add_argument("--llm", action="store_true", help="Arayüzde 'Claude'a da sor' seçeneğini göster")
    pr = sub.add_parser("predict", help="Tek metin tahmini")
    pr.add_argument("text"); pr.add_argument("--root", default=".")
    pr.add_argument("--model", default="SVC_wordchar")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    paths = Paths(Path(args.root))
    try:
        from dotenv import load_dotenv
        load_dotenv(paths.root / ".env")
    except ImportError:
        pass

    if args.cmd == "predict":
        import joblib
        from .preprocess import preprocess
        mp = paths.models / "classical" / f"{args.model}.joblib"
        if not mp.exists():
            print(f"Model bulunamadı: {mp}. Önce `python main.py all --quick` çalıştırın.", file=sys.stderr)
            return 1
        print(joblib.load(mp).predict([preprocess(args.text)])[0])
        return 0

    if args.cmd == "report":
        from .experiments import report_exp
        report_exp.run(paths)
        return 0
    if args.cmd == "demo":
        try:
            import gradio  # noqa: F401
        except ImportError:
            print("Demo için: pip install gradio", file=sys.stderr)
            return 1
        from . import demo
        lcfg = None
        if args.llm:
            import os
            from .experiments.llm_exp import LLMConfig
            if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
                print("ANTHROPIC_API_KEY bulunamadı (.env).", file=sys.stderr)
                return 1
            lcfg = LLMConfig()
        return demo.run(paths, lcfg, args.port, args.share)
    if args.cmd == "compare":
        from .experiments import compare_exp
        return 0 if compare_exp.run(paths, args.n_boot, args.seed) else 1
    if args.cmd == "ironi":
        from .experiments import irony_exp
        if args.kayitli:
            return 0 if irony_exp.rebuild(paths, args.ekle) is not None else 1
        lcfg = None
        if args.llm:
            import os
            from .experiments.llm_exp import LLMConfig
            if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
                print("ANTHROPIC_API_KEY bulunamadı (.env).", file=sys.stderr)
                return 1
            if not (paths.splits / "train.csv").exists():
                print("Few-shot örnekleri için önce `python main.py prepare` çalıştırın.", file=sys.stderr)
                return 1
            lcfg = LLMConfig(**{k: v for k, v in [("model", args.model), ("effort", args.effort)] if v})
        return 0 if irony_exp.run(paths, lcfg) is not None else 1

    cfg = ExpConfig(seed=args.seed, quick=args.quick)
    if args.cmd == "ttc":
        from .experiments import ttc_exp
        ttc_exp.run(cfg, paths, args.ttc_file, args.ttc_names)
        logging.info("Bitti. Sonuçlar: %s", paths.results / "ttc")
        return 0
    if args.n_per_class:
        cfg.n_per_class = args.n_per_class
    t0 = time.time()
    if args.cmd in ("prepare", "all"):
        from .experiments import prepare
        df = None
        if args.data_file:
            import pandas as pd
            from .data import normalize
            df = normalize(pd.read_csv(args.data_file))
        prepare.run(cfg, paths, df)
    if args.cmd in ("classical", "all"):
        if not (paths.splits / "train.csv").exists():
            print("Bölünme bulunamadı. Önce `python main.py prepare` çalıştırın.", file=sys.stderr)
            return 1
        from .experiments import classical_exp
        classical_exp.run(cfg, paths)
    if args.cmd == "berturk":
        if not (paths.splits / "train.csv").exists():
            print("Bölünme bulunamadı. Önce `python main.py prepare` çalıştırın.", file=sys.stderr)
            return 1
        from .experiments import berturk_exp
        bcfg = (berturk_exp.BertConfig.quick if cfg.quick else berturk_exp.BertConfig)(
            seed=cfg.seed, model_name=args.model_name)
        for k in ("epochs", "batch_size", "max_len", "lr"):
            if getattr(args, k) is not None:
                setattr(bcfg, k, getattr(args, k))
        berturk_exp.run(cfg, paths, bcfg, cv=args.cv)
    if args.cmd == "llm":
        import os
        if not (paths.splits / "train.csv").exists():
            print("Bölünme bulunamadı. Önce `python main.py prepare` çalıştırın.", file=sys.stderr)
            return 1
        if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
            print("ANTHROPIC_API_KEY bulunamadı. .env.example dosyasını .env olarak kopyalayıp "
                  "anahtarınızı yazın.", file=sys.stderr)
            return 1
        from .experiments import llm_exp
        lkw = {k: v for k, v in [("model", args.model), ("effort", args.effort), ("n_test_per_class", args.n_test),
                                 ("k_shot_per_class", args.k_shot), ("workers", args.workers)] if v is not None}
        if args.no_noise:
            lkw["noise"] = False
        lcfg = (llm_exp.LLMConfig.quick if cfg.quick else llm_exp.LLMConfig)(seed=cfg.seed, **lkw)
        llm_exp.run(cfg, paths, lcfg)
    logging.info("Bitti (%.1f dk). Sonuçlar: %s", (time.time() - t0) / 60, paths.results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
