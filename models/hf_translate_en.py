"""先把每一筆自己的文字翻成英文，再用英文 NLI cross-encoder 分 4 類。

負責人：戴治心（執行與分析）；程式：蔡翔宇
只翻譯該筆自己的 text1 / text2（英文不翻），不會去找 track 1 的對應句子。
訓練集和 dev / test 走同一套翻譯流程，避免訓練與測試的文字風格不同。

可調參數（其餘同 hf_cross_encoder）：
  translator            翻譯模型（NLLB-200，支援西班牙文與巴斯克文；授權 CC-BY-NC，需在報告揭露）
  translate_batch_size  翻譯的 batch size
  num_beams             beam search 寬度
  translation_cache     翻譯快取檔，翻過的句子不會重翻
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from dico.base import register

from .hf_cross_encoder import HFCrossEncoder

ROOT = Path(__file__).resolve().parent.parent
NLLB_CODE = {"es": "spa_Latn", "eu": "eus_Latn"}


class Translator:
    """逐句翻成英文，結果存在快取檔。模型只有遇到沒翻過的句子才載入。"""

    def __init__(self, name: str, batch_size: int, num_beams: int, cache_file: str, device: str):
        self.name, self.bs, self.beams, self.device = name, batch_size, num_beams, device
        self.path = ROOT / cache_file
        self.cache = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}

    def _key(self, lang: str, text: str) -> str:
        return f"{self.name}|{self.beams}|{lang}|{text}"

    @torch.no_grad()
    def prepare(self, langs, texts) -> None:
        todo = sorted({(l, t) for l, t in zip(langs, texts) if l != "en" and self._key(l, t) not in self.cache})
        if not todo:
            return
        unknown = {l for l, _ in todo} - set(NLLB_CODE)
        if unknown:
            raise ValueError(f"不支援的語言：{sorted(unknown)}")
        print(f"[translate] {len(todo)} 句要翻成英文（{self.name}）", flush=True)
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        model = AutoModelForSeq2SeqLM.from_pretrained(self.name, dtype=dtype).to(self.device).eval()
        for lang in sorted({l for l, _ in todo}):
            tok = AutoTokenizer.from_pretrained(self.name, src_lang=NLLB_CODE[lang])
            sents = sorted((t for l, t in todo if l == lang), key=lambda s: (len(s), s))
            for i in range(0, len(sents), self.bs):
                b = sents[i:i + self.bs]
                enc = tok(b, return_tensors="pt", padding=True, truncation=True, max_length=128).to(self.device)
                out = model.generate(**enc, forced_bos_token_id=tok.convert_tokens_to_ids("eng_Latn"),
                                     num_beams=self.beams, max_new_tokens=64)
                for s, e in zip(b, tok.batch_decode(out, skip_special_tokens=True)):
                    e = e.strip()
                    if e.endswith(".") and not s.rstrip().endswith("."):
                        e = e[:-1].rstrip()  # NLLB 常替片語多加句號
                    self.cache[self._key(lang, s)] = e or s
                if (i // self.bs) % 20 == 0:
                    print(f"[translate] {lang} {min(i + self.bs, len(sents))}/{len(sents)}", flush=True)
                    self._write()
            self._write()
        del model
        if self.device == "cuda":
            torch.cuda.empty_cache()

    def _write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.cache, ensure_ascii=False), encoding="utf-8")

    def __call__(self, langs, texts) -> list[str]:
        self.prepare(langs, texts)
        return [t if l == "en" else self.cache[self._key(l, t)] for l, t in zip(langs, texts)]


@register("hf_translate_en")
class TranslateCrossEncoder(HFCrossEncoder):
    def __init__(self, pretrained: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
                 translator: str = "facebook/nllb-200-distilled-1.3B", translate_batch_size: int = 64,
                 num_beams: int = 4, translation_cache: str = "outputs/translation_cache.json", **kw):
        super().__init__(pretrained=pretrained, translator=translator, translate_batch_size=translate_batch_size,
                         num_beams=num_beams, translation_cache=translation_cache, **kw)
        self.translate = Translator(translator, translate_batch_size, num_beams, translation_cache, self.device)

    def _texts(self, X):
        return (self.translate(X.text1_lang.tolist(), X.text1.tolist()),
                self.translate(X.text2_lang.tolist(), X.text2.tolist()))

    def _prepare_all(self, *dfs) -> None:
        langs, texts = [], []
        for d in dfs:
            if d is not None:
                langs += d.text1_lang.tolist() + d.text2_lang.tolist()
                texts += d.text1.tolist() + d.text2.tolist()
        self.translate.prepare(langs, texts)

    def fit(self, train_df, dev_df=None):
        self._prepare_all(train_df, dev_df)  # 一次翻完，訓練時只查快取
        super().fit(train_df, dev_df)

    def predict_proba(self, X):
        self._prepare_all(X)
        return super().predict_proba(X)
