import random

import pandas as pd

from trsent.cli import main


def test_end_to_end_quick(tmp_path):
    random.seed(0)
    words = {"positive": "güzel harika süper 😍", "negative": "berbat kötü rezalet 😡", "notr": "tarih şehir nüfus"}
    filler = "bu bir ve ama çok ürün kargo".split() + [f"k{i}" for i in range(500)]
    rows = [(" ".join(random.choices(w.split(), k=2) + random.choices(filler, k=8)), l)
            for l, w in words.items() for _ in range(150)]
    csv = tmp_path / "veri.csv"
    pd.DataFrame(rows, columns=["text", "label"]).to_csv(csv, index=False)

    assert main(["predict", "test", "--root", str(tmp_path)]) == 1  # model henüz yok
    assert main(["prepare", "--root", str(tmp_path), "--data-file", str(csv), "--quick"]) == 0
    assert (tmp_path / "data/splits/noisy_test.csv").exists()
