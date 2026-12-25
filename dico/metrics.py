"""官方指標的重寫版（邏輯與 evaluation_functions/metrics.py 相同）。

- Weighted F1：全部 4 類，依 support 加權
- SoftCons：可逆 pair 中，f(x_rev) == Rev(f(x)) 的比例（不看 gold；預測 NEG 算不一致）
- HardCons：可逆 pair 中，兩個方向都預測正確的比例
"""
from __future__ import annotations

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from .labels import LABELS, REVERSE, REVERSIBLE


def reversible_pairs(ref: pd.DataFrame):
    """從 reference.csv 取出 (id1, gold1, id2, gold2)，每個 pair 只算一次。"""
    gold = dict(zip(ref.instance_id, ref.label))
    seen, pairs = set(), []
    for iid, rev in zip(ref.instance_id, ref.reverse_pair_id):
        if not rev or gold[iid] not in REVERSIBLE:
            continue
        key = tuple(sorted((iid, rev)))
        if key in seen:
            continue
        seen.add(key)
        pairs.append((key[0], gold[key[0]], key[1], gold[key[1]]))
    return pairs


def evaluate(ref: pd.DataFrame, pred: pd.DataFrame) -> dict:
    """ref: reference.csv；pred: 欄位 instance_id,label。回傳 dict。"""
    p = dict(zip(pred.instance_id, pred.label))
    missing = set(ref.instance_id) - set(p)
    if missing:
        raise ValueError(f"預測缺少 {len(missing)} 筆，例如 {next(iter(missing))}")
    bad = set(p.values()) - set(LABELS)
    if bad:
        raise ValueError(f"出現不合法的標籤: {bad}")

    y_true = list(ref.label)
    y_pred = [p[i] for i in ref.instance_id]
    pairs = reversible_pairs(ref)
    soft = hard = 0
    for id1, g1, id2, g2 in pairs:
        p1, p2 = p[id1], p[id2]
        soft += int(p1 in REVERSIBLE and p2 == REVERSE[p1])
        hard += int(p1 == g1 and p2 == g2)
    n = max(len(pairs), 1)
    return {
        "weighted_f1": round(f1_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0), 4),
        "soft_cons": round(soft / n, 4),
        "hard_cons": round(hard / n, 4),
        "macro_f1": round(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0), 4),
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "n_instances": len(y_true),
        "n_reversible_pairs": len(pairs),
        "confusion_matrix": {
            "labels": LABELS,
            "matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
        },
    }


def format_scores(s: dict) -> str:
    return f"wF1={s['weighted_f1']:.4f}  SoftCons={s['soft_cons']:.4f}  HardCons={s['hard_cons']:.4f}"
