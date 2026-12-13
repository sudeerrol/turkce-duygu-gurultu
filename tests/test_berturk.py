"""BERTurk eğitim döngüsünü indirme gerektirmeyen küçük, rastgele bir BERT ile test eder."""
import pytest

transformers = pytest.importorskip("transformers")
pytest.importorskip("torch")

from trsent.experiments.berturk_exp import BertConfig, SentimentClassifier  # noqa: E402


@pytest.fixture
def tiny_model(tmp_path):
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "güzel", "harika", "berbat", "kötü", "tarih", "şehir", "bu"]
    (tmp_path / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    tok = transformers.BertTokenizerFast(str(tmp_path / "vocab.txt"), do_lower_case=True)
    model = transformers.BertForSequenceClassification(transformers.BertConfig(
        vocab_size=len(vocab), hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=64, num_labels=3))
    tok.save_pretrained(tmp_path); model.save_pretrained(tmp_path)
    return str(tmp_path)


def test_fit_predict_save(tiny_model, tmp_path):
    texts = ["bu güzel", "harika", "berbat", "bu kötü", "tarih", "şehir"] * 5
    labels = ["olumlu", "olumlu", "olumsuz", "olumsuz", "notr", "notr"] * 5
    clf = SentimentClassifier(tiny_model, max_len=16, device="cpu")
    hist = clf.fit(texts, labels, texts, labels, BertConfig(epochs=2, batch_size=8, lr=1e-3))
    assert len(hist) == 2 and {"train_loss", "val_macro_f1"} <= set(hist.columns)
    pred = clf.predict(texts)
    assert len(pred) == len(texts) and set(pred) <= {"olumlu", "olumsuz", "notr"}
    clf.save(tmp_path / "out")
    assert (tmp_path / "out" / "config.json").exists()
