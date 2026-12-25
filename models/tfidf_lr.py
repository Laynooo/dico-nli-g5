"""Baseline：字元 n-gram TF-IDF + Logistic Regression。

負責人：蔡翔宇
特徵 = [v(a), v(b), v(a)-v(b), v(a)*v(b)]，有方向性所以能分 FE / BE。
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from dico.base import BaseModel, register
from dico.labels import LABEL2ID, LABELS


@register("tfidf_lr")
class TfidfLR(BaseModel):
    def __init__(self, ngram_min: int = 2, ngram_max: int = 4, C: float = 4.0, max_iter: int = 2000, **kw):
        super().__init__(ngram_min=ngram_min, ngram_max=ngram_max, C=C, max_iter=max_iter, **kw)
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(ngram_min, ngram_max),
                                   min_df=2, sublinear_tf=True)
        self.clf = LogisticRegression(C=C, max_iter=max_iter)

    def _feats(self, X: pd.DataFrame):
        a = self.vec.transform(X.text1.str.lower())
        b = self.vec.transform(X.text2.str.lower())
        return sp.hstack([a, b, a - b, a.multiply(b)]).tocsr()

    def fit(self, train_df, dev_df=None):
        self.vec.fit(pd.concat([train_df.text1, train_df.text2]).str.lower())
        y = train_df.label.map(LABEL2ID).values
        self.clf.fit(self._feats(train_df), y)

    def predict_proba(self, X):
        p = np.zeros((len(X), len(LABELS)))
        p[:, self.clf.classes_] = self.clf.predict_proba(self._feats(X))
        return p

    def save(self, path: Path):
        path.mkdir(parents=True, exist_ok=True)
        (path / "model.pkl").write_bytes(pickle.dumps((self.vec, self.clf)))

    def load(self, path: Path):
        self.vec, self.clf = pickle.loads((path / "model.pkl").read_bytes())
