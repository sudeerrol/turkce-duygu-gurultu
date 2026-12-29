"""Demo arayüzü: bir metni bütün kayıtlı modellerle sınıflandırır ve isteğe bağlı olarak
metne kontrollü gürültü ekleyip tahminlerin nasıl değiştiğini gösterir.

  python main.py demo            # http://127.0.0.1:7860
  python main.py demo --llm      # Claude'a sorma seçeneği de görünür (her tıklama 1-2 API isteği)
"""
from __future__ import annotations

import logging
import random

import pandas as pd

from .config import Paths
from .noise import CORRUPTIONS
from .preprocess import TRANSFORMER_CFG, preprocess

log = logging.getLogger(__name__)

NOISE_CHOICES = ["yok", *CORRUPTIONS]
EXAMPLES = [
    ["kargo yine gecikti, berbat bir firma 😡"],
    ["Ürün tam anlatıldığı gibi, çok memnun kaldım 😍"],
    ["Harika, kargo yine üç hafta gecikti, teşekkürler 👏"],
    ["İstanbul, Türkiye'nin en kalabalık şehridir."],
    ["cok guzel bir urun tavsiye ederim"],
]


class DemoPredictor:
    """Kayıtlı modelleri yükler; arayüzden bağımsız olduğu için test edilebilir."""

    def __init__(self, paths: Paths, llm_cfg=None, llm_client=None):
        import joblib
        from .experiments.classical_exp import FULL
        self.full_cfg = FULL
        self.classical = {p.stem: joblib.load(p) for p in sorted((paths.models / "classical").glob("*.joblib"))}
        self.berturk = None
        if (paths.models / "berturk" / "config.json").exists():
            from .experiments.berturk_exp import SentimentClassifier
            self.berturk = SentimentClassifier(str(paths.models / "berturk"))
        self.llm, self.llm_system = None, None
        if llm_cfg is not None:
            from .experiments.llm_exp import LLMClassifier, build_system
            self.llm = LLMClassifier(llm_cfg, client=llm_client, cache_path=paths.data / "llm_cache.jsonl")
            self.llm_system = build_system(None)

    @property
    def model_names(self) -> list[str]:
        return list(self.classical) + (["BERTurk"] if self.berturk else []) + (["Claude (zero-shot)"] if self.llm else [])

    def predict_one(self, text: str, use_llm: bool = False) -> dict[str, str]:
        out = {}
        clean = preprocess(text, self.full_cfg)
        for name, pipe in self.classical.items():
            out[name] = str(pipe.predict([clean])[0])
        light = preprocess(text, TRANSFORMER_CFG)
        if self.berturk:
            proba = self.berturk.predict_proba([light])[0]
            i = int(proba.argmax())
            out["BERTurk"] = f"{self.berturk.model.config.id2label[i]} ({proba[i]:.2f})"
        if self.llm and use_llm:
            out["Claude (zero-shot)"] = self.llm.classify(light, self.llm_system)[0]
        return out

    def compare(self, text: str, noise: str = "yok", rate: float = 0.5, seed: int = 0,
                use_llm: bool = False) -> tuple[str, pd.DataFrame]:
        text = (text or "").strip()
        if not text:
            return "", pd.DataFrame(columns=["model", "temiz", "gürültülü"])
        noisy = text if noise == "yok" else CORRUPTIONS[noise](text, rate, random.Random(seed))
        a = self.predict_one(text, use_llm)
        b = self.predict_one(noisy, use_llm) if noisy != text else a
        df = pd.DataFrame({"model": list(a), "temiz": list(a.values()), "gürültülü": [b[m] for m in a]})
        df["değişti"] = ["⚠️" if x.split()[0] != y.split()[0] else "" for x, y in zip(df["temiz"], df["gürültülü"])]
        return noisy, df


def build_ui(pred: DemoPredictor, allow_llm: bool):
    import gradio as gr
    with gr.Blocks(title="Türkçe duygu analizi: gürültü dayanıklılığı") as ui:
        gr.Markdown("## Türkçe sosyal medya duygu analizi\nMetni yazın; isterseniz gürültü ekleyip "
                    "modellerin tahmininin değişip değişmediğine bakın. Etiketler: olumlu / olumsuz / notr.")
        with gr.Row():
            with gr.Column():
                text = gr.Textbox(label="Metin", lines=3, placeholder="örn. kargo yine gecikti 😡")
                noise = gr.Dropdown(NOISE_CHOICES, value="yok", label="Gürültü türü")
                rate = gr.Slider(0.0, 1.0, value=0.5, step=0.1, label="Gürültü oranı (kelime başına)")
                seed = gr.Number(value=0, precision=0, label="Tohum")
                use_llm = gr.Checkbox(value=False, label="Claude'a da sor (ücretli API)", visible=allow_llm)
                btn = gr.Button("Tahmin et", variant="primary")
            with gr.Column():
                noisy = gr.Textbox(label="Modellere verilen gürültülü metin", interactive=False)
                table = gr.Dataframe(label="Tahminler", interactive=False)
        gr.Examples(EXAMPLES, inputs=[text])
        btn.click(pred.compare, inputs=[text, noise, rate, seed, use_llm], outputs=[noisy, table])
        text.submit(pred.compare, inputs=[text, noise, rate, seed, use_llm], outputs=[noisy, table])
    return ui


def run(paths: Paths, llm_cfg=None, port: int = 7860, share: bool = False) -> int:
    pred = DemoPredictor(paths, llm_cfg)
    if not pred.model_names:
        log.error("Kayıtlı model yok. Önce `python main.py all --quick` (ve isterseniz berturk) çalıştırın.")
        return 1
    log.info("Demo modelleri: %s", ", ".join(pred.model_names))
    build_ui(pred, llm_cfg is not None).launch(server_port=port, share=share)
    return 0
