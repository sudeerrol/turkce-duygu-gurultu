"""trsent — Türkçe sosyal medya duygu analizi: ön işleme, klasik modeller,
gürültü enjeksiyonu ve değerlendirme araçları."""
from .preprocess import PreprocessConfig, preprocess, preprocess_series, tr_lower, TRANSFORMER_CFG
from .data import LABELS, LABEL2ID

__version__ = "0.1.0"
__all__ = ["PreprocessConfig", "preprocess", "preprocess_series", "tr_lower",
           "TRANSFORMER_CFG", "LABELS", "LABEL2ID"]
