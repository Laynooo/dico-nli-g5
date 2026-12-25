"""訓練資料增強（只能用在 train，不可用在 dev / test 的推論輸入）。

flip_augment：對每一筆 (a, b, y) 產生 (b, a, Rev(y))。
  - 只用「這一筆自己的兩個片語與標籤」，不需要去資料集中找反向那一筆，符合規則。
  - 官方 train 已含 original / flipped 兩個方向，所以加了之後大多是重複樣本，
    預設 dedup=True 會把完全相同的 (text1, text2, label) 去掉。
負責人：林綖宣
"""
from __future__ import annotations

import pandas as pd

from .labels import REVERSE


def flip_augment(df: pd.DataFrame, dedup: bool = True) -> pd.DataFrame:
    rev = df.copy()
    rev["text1"], rev["text2"] = df["text2"].values, df["text1"].values
    rev["text1_lang"], rev["text2_lang"] = df["text2_lang"].values, df["text1_lang"].values
    rev["label"] = df["label"].map(REVERSE).values
    out = pd.concat([df, rev], ignore_index=True)
    if dedup:
        out = out.drop_duplicates(subset=["text1", "text2", "text1_lang", "text2_lang", "label"])
    return out.reset_index(drop=True)
