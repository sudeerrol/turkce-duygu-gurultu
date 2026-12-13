"""Projenin ana giriş noktası.

Örnekler:
    python main.py all --quick        # hızlı uçtan uca çalıştırma (~5 dk, CPU)
    python main.py all                # tam deney (sınıf başına 10.000 örnek)
    python main.py predict "kargo yine gecikti berbat"
"""
import sys
from pathlib import Path

# Paket `pip install -e .` ile kurulmamış olsa bile src/ altından çalışsın
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from trsent.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
