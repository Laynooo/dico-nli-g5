"""推論時的共用技巧（在 config 的 inference 區設定）。

symmetric: 對每一筆 (a, b) 也算 f(b, a)，把 f(b, a) 的 FE/BE 對調後與 f(a, b) 平均。
  - 只用到「這一筆自己的兩個片語」，不需要找出資料集中反向的那筆。
  - 官方規則對此屬灰色地帶：正式提交前要在論文/表單揭露或先問主辦方。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .labels import REVERSE_PERM


def swap_inputs(X: pd.DataFrame) -> pd.DataFrame:
    Y = X.copy()
    Y["text1"], Y["text2"] = X["text2"].values, X["text1"].values
    Y["text1_lang"], Y["text2_lang"] = X["text2_lang"].values, X["text1_lang"].values
    return Y


def predict_proba(model, X: pd.DataFrame, symmetric: bool = False) -> np.ndarray:
    p = model.predict_proba(X)
    if symmetric:
        p_rev = model.predict_proba(swap_inputs(X))[:, REVERSE_PERM]
        p = (p + p_rev) / 2
    return p
