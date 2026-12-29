import random

from trsent.preprocess import PreprocessConfig, preprocess, split_hashtag, tr_lower
from trsent.noise import NOISE_GRID, asciify, corrupt_texts, drop_emoji, elongate, slang, typo


def test_tr_lower():
    assert tr_lower("IĞDIR İSTANBUL") == "ığdır istanbul"


def test_mask_and_hashtag():
    out = preprocess("@ahmet bak #HarikaBirGün https://t.co/x")
    assert out == "<user> bak harika bir gün <url>"


def test_elongation_keeps_two():
    assert preprocess("çoooook güzeeeel") == "çook güzeel"


def test_emoji_modes():
    assert ":enraged_face:" in preprocess("berbat 😡")
    assert preprocess("berbat 😡", PreprocessConfig(emoji_mode="remove")) == "berbat"
    assert "😡" in preprocess("berbat 😡", PreprocessConfig(emoji_mode="keep"))


def test_split_hashtag():
    assert split_hashtag("HarikaBirGün") == "Harika Bir Gün"
    assert split_hashtag("kargo") == "kargo"


def test_noise_deterministic_and_changes_text():
    s = ["bu ürün gerçekten çok güzel ve kullanışlı"] * 3
    a = corrupt_texts(s, "typo", 0.5, seed=1)
    b = corrupt_texts(s, "typo", 0.5, seed=1)
    assert a == b and a[0] != s[0]


def test_asciify():
    assert asciify("güzel şık çiçek", 1.0) == "guzel sik cicek"


def test_elongate_and_drop_emoji():
    out = elongate("harika", 1.0, random.Random(0))
    assert len(out) > len("harika")
    assert drop_emoji("süper 😍 ürün") == "süper ürün"
    assert typo("ab", 1.0) is not None


def test_slang_rules_and_case():
    out = slang("Teşekkürler, TAMAM değil bence; geldin mi? Bir şey biliyorum", 1.0)
    assert out == "Tşk, TMM diil bnce; geldinmi? Bişey biliyom"
    # kurala uymayan kelime aynen kalır, rate=0 hiçbir şeyi değiştirmez
    assert slang("kargo hızlı", 1.0) == "kargo hızlı"
    assert slang("tamam değil", 0.0) == "tamam değil"


def test_slang_in_grid_and_deterministic():
    assert ("slang", 1.0) in NOISE_GRID
    texts = ["merhaba nasılsın kardeşim çok güzel"] * 3
    assert corrupt_texts(texts, "slang", 0.5) == corrupt_texts(texts, "slang", 0.5)
