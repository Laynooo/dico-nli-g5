"""負責人：王緯宸。以 CP1 圖列出的 11 個表面特徵訓練 GBDT。

順序：w1,w2,c1,c2,len_diff,char_diff,len_ratio,jaccard,
t2_subset_t1,t1_subset_t2,has_digit。以 Unicode 空白切詞、casefold 正規化；
ratio = (w1-w2)/(w1+w2)，subset 包含相等，digit 表示任一片語含數字。
CP1 原始程式未提供，這是明確定義的重建版本，不宣稱精確重現 CP1。
"""
import pickle
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier

from dico.base import BaseModel, register
from dico.labels import LABEL2ID, LABELS


@register("features_gbdt")
class SurfaceGBDT(BaseModel):
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3,
                 min_samples_leaf=5, random_state=42, **kw):
        super().__init__(n_estimators=n_estimators, learning_rate=learning_rate,
                         max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                         random_state=random_state, **kw)
        self.clf = GradientBoostingClassifier(n_estimators=n_estimators,
            learning_rate=learning_rate, max_depth=max_depth,
            min_samples_leaf=min_samples_leaf, random_state=random_state)

    @staticmethod
    def features(X):
        rows = []
        for a, b in X[["text1", "text2"]].itertuples(index=False, name=None):
            a, b = str(a).casefold(), str(b).casefold()
            ta, tb = a.split(), b.split()
            sa, sb = set(ta), set(tb)
            w1, w2, c1, c2 = len(ta), len(tb), len(a), len(b)
            rows.append([w1, w2, c1, c2, w1-w2, c1-c2,
                         (w1-w2)/max(w1+w2, 1), len(sa & sb)/max(len(sa | sb), 1),
                         float(sb <= sa), float(sa <= sb),
                         float(any(c.isdigit() for c in a+b))])
        return np.asarray(rows, dtype=float).reshape(-1, 11)

    def fit(self, train_df, dev_df=None):
        self.clf.fit(self.features(train_df), train_df.label.map(LABEL2ID).to_numpy())

    def predict_proba(self, X):
        p = np.zeros((len(X), len(LABELS)))
        if len(X):
            p[:, self.clf.classes_] = self.clf.predict_proba(self.features(X))
        return p

    def save(self, path: Path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        (path / "model.pkl").write_bytes(pickle.dumps(self.clf))

    def load(self, path: Path):
        self.clf = pickle.loads((Path(path) / "model.pkl").read_bytes())
