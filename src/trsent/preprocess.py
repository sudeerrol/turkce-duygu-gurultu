"""Türkçe sosyal medya metinleri için ön işleme hattı.

Her adım ayrı bir bayrakla açılıp kapatılabilir; böylece ablasyon deneyleri
("harf uzatma normalizasyonu kapalıyken Macro-F1 ne oluyor?") tek satırla yapılır.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict

import emoji

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#(\w+)")
ELONG_RE = re.compile(r"(\w)\1{2,}")  # aynı harfin 3+ tekrarı
MULTI_WS = re.compile(r"\s+")
HASHTAG_PART_RE = re.compile(
    r"[A-ZÇĞİÖŞÜ]?[a-zçğıöşü]+|\d+|[A-ZÇĞİÖŞÜ]+(?![a-zçğıöşü])"
)


def tr_lower(text: str) -> str:
    """Türkçe kurallarına uygun küçük harf: I -> ı, İ -> i."""
    return text.replace("I", "ı").replace("İ", "i").lower()


def split_hashtag(tag: str) -> str:
    """'HarikaBirGün' -> 'Harika Bir Gün'. Tamamı küçük harfli etiketler olduğu gibi kalır."""
    parts = HASHTAG_PART_RE.findall(tag)
    return " ".join(parts) if parts else tag


def normalize_elongation(text: str, keep: int = 2) -> str:
    """'çoooook' -> 'çook'. keep=2: uzatmanın varlığı (vurgu bilgisi) korunur."""
    return ELONG_RE.sub(lambda m: m.group(1) * keep, text)


@dataclass
class PreprocessConfig:
    mask_url: bool = True
    mask_mention: bool = True
    split_hashtags: bool = True
    normalize_elongation: bool = True
    emoji_mode: str = "demojize"  # "demojize" | "keep" | "remove"
    lowercase: bool = True

    def as_dict(self) -> dict:
        return asdict(self)


def preprocess(text: str, cfg: PreprocessConfig | None = None) -> str:
    cfg = cfg or PreprocessConfig()
    t = str(text)
    if cfg.mask_url:
        t = URL_RE.sub(" <url> ", t)
    if cfg.mask_mention:
        t = MENTION_RE.sub(" <user> ", t)
    if cfg.split_hashtags:
        t = HASHTAG_RE.sub(lambda m: split_hashtag(m.group(1)), t)
    if cfg.normalize_elongation:
        t = normalize_elongation(t)
    if cfg.emoji_mode == "demojize":
        # 😂 -> " :face_with_tears_of_joy: "  (TF-IDF için ayrı bir token olur)
        t = emoji.demojize(t, delimiters=(" :", ": "))
    elif cfg.emoji_mode == "remove":
        t = emoji.replace_emoji(t, replace=" ")
    if cfg.lowercase:
        t = tr_lower(t)
    return MULTI_WS.sub(" ", t).strip()


def preprocess_series(texts, cfg: PreprocessConfig | None = None) -> list[str]:
    cfg = cfg or PreprocessConfig()
    return [preprocess(t, cfg) for t in texts]


# BERTurk/LLM için daha hafif bir sürüm: büyük-küçük harf ve emoji korunur,
# çünkü bu modeller ham metne yakın girdiyle daha iyi çalışır.
TRANSFORMER_CFG = PreprocessConfig(emoji_mode="keep", lowercase=False)
