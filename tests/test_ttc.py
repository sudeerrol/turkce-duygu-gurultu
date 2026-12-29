"""TTC-3600 adımını küçük, sentetik bir ARFF dosyasıyla (indirme olmadan) test eder."""
import json

import numpy as np
import pandas as pd

from trsent.cli import main


def _write_arff(tmp_path, n_per=40, n_feat=30):
    rng = np.random.default_rng(0)
    classes = ["ekonomi", "kultursanat", "saglik", "siyaset", "spor", "teknoloji"]
    lines = ["@RELATION\tTTC-3600", ""]
    lines += [f"@ATTRIBUTE\tfeature{j}\tREAL" for j in range(n_feat)]
    lines += [f"@ATTRIBUTE\tfeature{n_feat}\t{{{','.join(classes)},}}", "", "@DATA"]
    for ci, c in enumerate(classes):
        for _ in range(n_per):
            x = rng.random(n_feat) * (rng.random(n_feat) < 0.2)
            x[ci * 5:(ci + 1) * 5] += rng.random(5) * 3  # her sınıfa ait 5 belirgin özellik
            lines.append(",".join(f"{v:.3f}" for v in x) + f",{c}")
    arff = tmp_path / "Original.arff"
    arff.write_text("\r\n".join(lines) + "\r\n", encoding="iso-8859-9")
    names = tmp_path / "Original.txt"
    names.write_text("\r\n".join([f"feature{j}\tkelime{j}" for j in range(n_feat)] + [f"feature{n_feat}\tclass"]),
                     encoding="iso-8859-9")
    return arff, names


def test_ttc_quick(tmp_path):
    arff, names = _write_arff(tmp_path)
    assert main(["ttc", "--root", str(tmp_path), "--quick", "--ttc-file", str(arff), "--ttc-names", str(names)]) == 0
    out = tmp_path / "results" / "ttc"
    summ = pd.read_csv(out / "test_ozet.csv")
    assert set(summ["model"]) == {"MultinomialNB", "BernoulliNB", "LinearSVC"}
    assert (summ["macro_f1"] > 0.8).all()
    assert json.load(open(out / "veri_ozeti.json"))["n_belge"] == 240
    tops = json.load(open(out / "ayirt_edici_ozellikler.json", encoding="utf-8"))
    assert tops["LinearSVC"]["spor"][0] in {f"kelime{j}" for j in range(20, 25)}
