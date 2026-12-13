"""Kontrollü gürültü enjeksiyonu (dayanıklılık deneyleri).

Her fonksiyon ham metin alır, bozulmuş metin döndürür. `rate` kelime başına
bozulma olasılığıdır. Tekrarlanabilirlik için her çağrıya bir `random.Random`
nesnesi verilir.
"""
from __future__ import annotations

import random
import re

import emoji

# Türkçe Q klavyede komşu tuşlar (küçük harf)
_ROWS = ["qwertyuıopğü", "asdfghjklşi", "zxcvbnmöç"]
KEYBOARD_NEIGHBORS: dict[str, str] = {}
for r, row in enumerate(_ROWS):
    for c, ch in enumerate(row):
        n = []
        if c > 0:
            n.append(row[c - 1])
        if c < len(row) - 1:
            n.append(row[c + 1])
        for rr in (r - 1, r + 1):
            if 0 <= rr < len(_ROWS) and c < len(_ROWS[rr]):
                n.append(_ROWS[rr][c])
        KEYBOARD_NEIGHBORS[ch] = "".join(n)

ASCII_MAP = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
VOWELS = set("aeıioöuüAEIİOÖUÜ")
WORD_RE = re.compile(r"\w+", re.UNICODE)


def _map_words(text: str, rate: float, rng: random.Random, fn, min_len: int = 3) -> str:
    def repl(m):
        w = m.group(0)
        if len(w) >= min_len and not w.isdigit() and rng.random() < rate:
            return fn(w, rng)
        return w
    return WORD_RE.sub(repl, text)


def _typo_word(w: str, rng: random.Random) -> str:
    i = rng.randrange(len(w))
    op = rng.choice(["swap", "delete", "insert", "substitute"])
    if op == "swap" and len(w) > 1:
        i = min(i, len(w) - 2)
        return w[:i] + w[i + 1] + w[i] + w[i + 2:]
    if op == "delete" and len(w) > 1:
        return w[:i] + w[i + 1:]
    nb = KEYBOARD_NEIGHBORS.get(w[i].lower(), "")
    if not nb:
        return w
    ch = rng.choice(nb)
    if op == "insert":
        return w[:i] + ch + w[i:]
    return w[:i] + ch + w[i + 1:]


def typo(text: str, rate: float = 0.2, rng: random.Random | None = None) -> str:
    """Yazım hatası: harf yer değiştirme, silme, komşu tuş ekleme/değiştirme."""
    return _map_words(text, rate, rng or random.Random(0), _typo_word)


def asciify(text: str, rate: float = 1.0, rng: random.Random | None = None) -> str:
    """Türkçe karakter kaybı: 'güzel' -> 'guzel'. Sosyal medyada çok yaygın."""
    rng = rng or random.Random(0)
    return _map_words(text, rate, rng, lambda w, _: w.translate(ASCII_MAP), min_len=1)


def _elongate_word(w: str, rng: random.Random) -> str:
    idx = [i for i, ch in enumerate(w) if ch in VOWELS] or [len(w) - 1]
    i = rng.choice(idx)
    return w[: i + 1] + w[i] * rng.randint(2, 5) + w[i + 1:]


def elongate(text: str, rate: float = 0.2, rng: random.Random | None = None) -> str:
    """Harf uzatma: 'güzel' -> 'güzeeeel'."""
    return _map_words(text, rate, rng or random.Random(0), _elongate_word)


def drop_emoji(text: str, rate: float = 1.0, rng: random.Random | None = None) -> str:
    """Emojileri siler (rate parametresi arayüz uyumu için)."""
    return re.sub(r"\s+", " ", emoji.replace_emoji(text, replace=" ")).strip()


def has_emoji(text: str) -> bool:
    return emoji.emoji_count(text) > 0


CORRUPTIONS = {
    "typo": typo,
    "asciify": asciify,
    "elongate": elongate,
    "drop_emoji": drop_emoji,
}


def corrupt_texts(texts, kind: str, rate: float, seed: int = 42) -> list[str]:
    fn = CORRUPTIONS[kind]
    rng = random.Random(f"{kind}-{rate}-{seed}")
    return [fn(str(t), rate, rng) for t in texts]


# Deneyde kullanılacak standart ızgara
NOISE_GRID = [
    ("typo", 0.1), ("typo", 0.2), ("typo", 0.3),
    ("asciify", 0.5), ("asciify", 1.0),
    ("elongate", 0.2), ("elongate", 0.4),
    ("drop_emoji", 1.0),
]
