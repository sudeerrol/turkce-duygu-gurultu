"""Proje genelindeki ayarlar. Bütün yollar çalışma dizinine (repo kökü) göre GÖRELİdir."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

SEED = 42


@dataclass
class Paths:
    root: Path = Path(".")

    @property
    def data(self) -> Path: return self.root / "data"
    @property
    def splits(self) -> Path: return self.data / "splits"
    @property
    def models(self) -> Path: return self.root / "models"
    @property
    def results(self) -> Path: return self.root / "results"

    def res(self, sub: str) -> Path:
        p = self.results / sub
        p.mkdir(parents=True, exist_ok=True)
        return p


@dataclass
class ExpConfig:
    dataset: str = "winvoker/turkish-sentiment-analysis-dataset"
    n_per_class: int = 10_000
    test_size: float = 0.2
    n_folds: int = 5
    seed: int = SEED
    quick: bool = False  # değerlendiriciler için hızlı mod: küçük örneklem, kısaltılmış ızgara

    def __post_init__(self):
        if self.quick:
            self.n_per_class = min(self.n_per_class, 2_000)
