"""負責人：王緯宸。固定預測 train 最常見類別，平手依 LABELS 順序。"""
import json
from pathlib import Path

import numpy as np

from dico.base import BaseModel, register
from dico.labels import LABELS


@register("majority")
class Majority(BaseModel):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.class_id = None

    def fit(self, train_df, dev_df=None):
        if train_df.empty:
            raise ValueError("Training data is empty")
        self.class_id = int(train_df.label.value_counts().reindex(LABELS, fill_value=0).values.argmax())

    def predict_proba(self, X):
        if self.class_id is None:
            raise RuntimeError("Call fit or load before prediction")
        p = np.zeros((len(X), len(LABELS)))
        p[:, self.class_id] = 1.0
        return p

    def save(self, path: Path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        (path / "majority.json").write_text(json.dumps({"class_id": self.class_id}), encoding="utf-8")

    def load(self, path: Path):
        self.class_id = json.loads((Path(path) / "majority.json").read_text(encoding="utf-8"))["class_id"]
