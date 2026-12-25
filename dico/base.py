"""所有模型共同遵守的介面。

新增模型的步驟：
  1. 在 models/ 新增一個檔案，例如 models/my_model.py
  2. 繼承 BaseModel，實作 fit / predict_proba（save/load 建議實作）
  3. 在 class 上面加 @register("my_model")
  4. 在 models/__init__.py 加一行 import
  5. 在 configs/ 新增 yaml，model.name: my_model
之後 train / 評分 / 提交 / 紀錄 全部用同一套 scripts，不用自己寫。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import pandas as pd

from .labels import ID2LABEL, LABELS


class BaseModel(ABC):
    def __init__(self, **params):
        """params = config 裡 model.params 的內容。"""
        self.params = params

    @abstractmethod
    def fit(self, train_df: pd.DataFrame, dev_df: pd.DataFrame | None = None) -> None:
        """train_df / dev_df 含 text1,text2,text1_lang,text2_lang,label（以及 id 欄位）。

        注意：可以在訓練時用 label，但「模型輸入特徵」不可用 instance_id / pair_id。
        dev_df 只用來 early stopping / 選 checkpoint，不可拿來訓練。
        """

    @abstractmethod
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """X 只有 text1,text2,text1_lang,text2_lang 四欄。

        回傳 shape (len(X), 4) 的機率，欄位順序 = dico.labels.LABELS
        [EQUIVALENCE, FORWARD_ENTAILMENT, BACKWARD_ENTAILMENT, NEGATIVE_OTHER]
        """

    def predict(self, X: pd.DataFrame) -> list[str]:
        return [ID2LABEL[i] for i in self.predict_proba(X).argmax(axis=1)]

    def save(self, path: Path) -> None:  # 選擇性實作
        pass

    def load(self, path: Path) -> None:  # 選擇性實作
        raise NotImplementedError(f"{type(self).__name__} 沒有實作 load()")


_REGISTRY: dict[str, type[BaseModel]] = {}


def register(name: str):
    def deco(cls):
        if name in _REGISTRY:
            raise ValueError(f"模型名稱 {name} 重複註冊")
        _REGISTRY[name] = cls
        cls.registry_name = name
        return cls
    return deco


def build_model(name: str, params: dict | None = None) -> BaseModel:
    import models  # noqa: F401  觸發所有模型註冊
    if name not in _REGISTRY:
        raise KeyError(f"找不到模型 {name}，已註冊：{sorted(_REGISTRY)}")
    return _REGISTRY[name](**(params or {}))


def list_models() -> list[str]:
    import models  # noqa: F401
    return sorted(_REGISTRY)


assert len(LABELS) == 4
