import random

import pandas as pd
import pytest

from trsent.cli import main
from trsent.config import Paths
from trsent.demo import DemoPredictor


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("demo")
    random.seed(0)
    words = {"positive": "güzel harika süper", "negative": "berbat kötü rezalet", "notr": "tarih şehir nüfus"}
    filler = "bu bir ve ama çok ürün kargo".split() + [f"k{i}" for i in range(300)]
    rows = [(" ".join(random.choices(w.split(), k=2) + random.choices(filler, k=6)), l)
            for l, w in words.items() for _ in range(150)]
    pd.DataFrame(rows, columns=["text", "label"]).to_csv(tmp / "veri.csv", index=False)
    assert main(["all", "--root", str(tmp), "--data-file", str(tmp / "veri.csv"), "--quick"]) == 0
    return tmp


def test_predictor_compare(root):
    pred = DemoPredictor(Paths(root))
    assert "SVC_wordchar" in pred.model_names
    noisy, df = pred.compare("çok güzel ürün", noise="asciify", rate=1.0)
    assert noisy == "cok guzel urun"
    assert list(df.columns) == ["model", "temiz", "gürültülü", "değişti"] and len(df) == len(pred.model_names)
    assert pred.compare("berbat", noise="yok")[0] == "berbat"
    assert pred.compare("   ")[1].empty


def test_ui_builds(root):
    pytest.importorskip("gradio")
    from trsent.demo import build_ui
    assert build_ui(DemoPredictor(Paths(root)), allow_llm=False) is not None
