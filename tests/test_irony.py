import random
import shutil
from pathlib import Path

import pandas as pd

from trsent.cli import main
from trsent.experiments.irony_exp import error_table, summarize

REPO = Path(__file__).resolve().parents[1]


def test_irony_set_is_paired():
    df = pd.read_csv(REPO / "resources" / "ironi_test.csv")
    assert df.groupby("cift")["ironik"].apply(lambda g: sorted(g) == [0, 1]).all()
    assert (df.loc[df.ironik == 1, "label"] == "olumsuz").all()
    assert (df.loc[df.ironik == 0, "label"] == "olumlu").all()
    # Çiftin iki cümlesi aynı açılış kelimeleriyle başlar
    first = df.assign(w=df["text"].str.split(",").str[0]).groupby("cift")["w"].nunique()
    assert (first == 1).all()


def test_summarize_surface_word_model():
    df = pd.DataFrame({"cift": [1, 1, 2, 2], "ironik": [1, 0, 1, 0],
                       "label": ["olumsuz", "olumlu", "olumsuz", "olumlu"]})
    df["hep_olumlu"] = "olumlu"
    df["mukemmel"] = df["label"]
    s = summarize(df, ["hep_olumlu", "mukemmel"]).set_index("model")
    assert s.loc["hep_olumlu", "dogruluk_samimi"] == 1 and s.loc["hep_olumlu", "dogruluk_ironik"] == 0
    assert s.loc["hep_olumlu", "ironikte_olumlu_orani"] == 1 and s.loc["hep_olumlu", "cift_ikisi_dogru"] == 0
    assert s.loc["mukemmel", "fark_samimi_eksi_ironik"] == 0 and s.loc["mukemmel", "cift_ikisi_dogru"] == 1


def test_irony_error_types():
    df = pd.DataFrame({"cift": [1, 1, 2, 2], "ironik": [1, 0, 1, 0], "text": list("abcd"),
                       "label": ["olumsuz", "olumlu", "olumsuz", "olumlu"]})
    df["SVC_word"] = ["olumlu", "olumlu", "notr", "olumsuz"]
    df["BERTurk"] = df["label"]
    df["LLM_few"] = ["olumlu", "olumlu", "olumsuz", "olumlu"]
    errs, counts = error_table(df, ["SVC_word", "BERTurk", "LLM_few"])
    c = counts.set_index("model")
    assert c.loc["SVC_word", ["yuzey_olumlu", "notr_kacis", "asiri_olumsuz"]].tolist() == [1, 1, 1]
    assert c.loc["BERTurk", "toplam_hata"] == 0 and c.loc["LLM_few", "aile"] == "llm"
    assert errs.loc[errs["text"] == "a", "yanilan_model_sayisi"].iloc[0] == 2


def test_irony_cli_with_classical_models(tmp_path):
    (tmp_path / "resources").mkdir()
    shutil.copy(REPO / "resources" / "ironi_test.csv", tmp_path / "resources")
    assert main(["ironi", "--root", str(tmp_path)]) == 1  # henüz model yok
    random.seed(0)
    words = {"positive": "güzel harika süper", "negative": "berbat kötü rezalet", "notr": "tarih şehir nüfus"}
    filler = "bu bir ve ama çok ürün kargo".split() + [f"k{i}" for i in range(300)]
    rows = [(" ".join(random.choices(w.split(), k=2) + random.choices(filler, k=6)), l)
            for l, w in words.items() for _ in range(150)]
    csv = tmp_path / "veri.csv"
    pd.DataFrame(rows, columns=["text", "label"]).to_csv(csv, index=False)
    assert main(["all", "--root", str(tmp_path), "--data-file", str(csv), "--quick"]) == 0
    assert main(["ironi", "--root", str(tmp_path)]) == 0
    summ = pd.read_csv(tmp_path / "results" / "ironi" / "ironi_ozet.csv")
    assert {"SVC_wordchar", "MNB_word"} <= set(summ["model"])
    assert (tmp_path / "results" / "ironi" / "ironi.png").exists()
    counts = pd.read_csv(tmp_path / "results" / "ironi" / "ironi_hata_turleri.csv")
    assert set(counts["model"]) == set(summ["model"]) and (counts["aile"] == "klasik").all()
    assert (tmp_path / "results" / "ironi" / "ironi_hatalar.csv").exists()


def test_irony_rebuild_merges_extra_predictions(tmp_path):
    out = tmp_path / "results" / "ironi"; out.mkdir(parents=True)
    df = pd.read_csv(REPO / "resources" / "ironi_test.csv")
    df.assign(SVC_word="olumlu").to_csv(out / "tahminler.csv", index=False)
    df[["id", "cift", "ironik", "label", "text"]].assign(BERTurk=df["label"]).to_csv(tmp_path / "kaggle.csv", index=False)
    assert main(["ironi", "--root", str(tmp_path), "--kayitli", "--ekle", str(tmp_path / "kaggle.csv")]) == 0
    s = pd.read_csv(out / "ironi_ozet.csv").set_index("model")
    assert list(s.index) == ["SVC_word", "BERTurk"]
    assert s.loc["BERTurk", "macro_f1"] == 1 and s.loc["SVC_word", "dogruluk_ironik"] == 0
