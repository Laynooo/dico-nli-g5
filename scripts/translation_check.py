"""抽樣檢查翻譯品質（訓練前先看）。

用法：python scripts/translation_check.py --config configs/translate_en.yaml --track 3 --n 50
輸出 outputs/translation_check_track{N}.csv，並印出「原文不同、翻譯後變成一樣」的比例。
"""
import _bootstrap  # noqa: F401

import argparse
from pathlib import Path

import pandas as pd
import torch

from dico import data
from dico.config import load_config
from models.hf_translate_en import Translator
from train import apply_override

ROOT = Path(__file__).resolve().parent.parent

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/translate_en.yaml")
    ap.add_argument("--track", type=int, default=3)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--set", action="append", default=[], help="覆寫設定，用法同 train.py")
    a = ap.parse_args()
    cfg = load_config(a.config)
    for o in a.set:
        apply_override(cfg, o)
    p = cfg["model"]["params"]
    tr = Translator(p["translator"], p.get("translate_batch_size", 64), p.get("num_beams", 4),
                    p.get("translation_cache", "outputs/translation_cache.json"),
                    "cuda" if torch.cuda.is_available() else "cpu")
    d = data.load("dev", a.track)
    d["text1_en"] = tr(d.text1_lang.tolist(), d.text1.tolist())
    d["text2_en"] = tr(d.text2_lang.tolist(), d.text2.tolist())
    same = d.text1_en.str.lower() == d.text2_en.str.lower()
    print(f"[track{a.track}] n={len(d)}  翻譯後兩邊相同：")
    print(pd.DataFrame({"相同": same.groupby(d.label).sum(), "總數": d.groupby("label").size()}).to_string())
    print("EQ 變成相同沒關係；FE / BE / NEG 變成相同代表差別被翻掉了，模型不可能答對。")
    out = ROOT / "outputs" / f"translation_check_track{a.track}.csv"
    out.parent.mkdir(exist_ok=True)
    cols = ["text1_lang", "text2_lang", "text1", "text2", "text1_en", "text2_en", "label"]
    d.sample(min(a.n, len(d)), random_state=0)[cols].to_csv(out, index=False, encoding="utf-8-sig")
    print(f"[done] {out.relative_to(ROOT)}")
