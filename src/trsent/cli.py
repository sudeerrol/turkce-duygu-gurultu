"""Komut satırı arayüzü:  python main.py <adım> [seçenekler]

Adımlar:
  prepare     Veriyi indir, sabit bölünmeyi ve gürültülü test setlerini üret
  classical   Klasik modeller: ablasyon, 5-katlı CV, test, gürültü dayanıklılığı
  berturk     BERTurk ince ayarı + test + gürültü dayanıklılığı (GPU önerilir)
  all         prepare + classical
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
    pr = sub.add_parser("predict", help="Tek metin tahmini")
    pr.add_argument("text"); pr.add_argument("--root", default=".")
    pr.add_argument("--model", default="SVC_wordchar")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    paths = Paths(Path(args.root))

    if args.cmd == "predict":
        import joblib
        from .preprocess import preprocess
        mp = paths.models / "classical" / f"{args.model}.joblib"
        if not mp.exists():
            print(f"Model bulunamadı: {mp}. Önce `python main.py all --quick` çalıştırın.", file=sys.stderr)
            return 1
        print(joblib.load(mp).predict([preprocess(args.text)])[0])
        return 0

    cfg = ExpConfig(seed=args.seed, quick=args.quick)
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
    logging.info("Bitti (%.1f dk). Sonuçlar: %s", (time.time() - t0) / 60, paths.results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
