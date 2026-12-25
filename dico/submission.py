"""寫預測檔與打包 CodaBench 提交 zip。

CodaBench 格式：zip 根目錄放 track{N}_predictions.csv，欄位 instance_id,label。
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd

from .labels import LABELS


def write_predictions(ids, labels, path: Path) -> Path:
    df = pd.DataFrame({"instance_id": list(ids), "label": list(labels)})
    assert set(df.label) <= set(LABELS), "含有不合法標籤"
    assert df.instance_id.is_unique, "instance_id 重複"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def make_zip(track_files: dict[int, Path], out_zip: Path) -> Path:
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for track, f in sorted(track_files.items()):
            zf.write(f, arcname=f"track{track}_predictions.csv")
    return out_zip


def write_proba(ids, proba, path: Path) -> Path:
    """機率檔：欄位 instance_id + LABELS 四欄（順序固定），給 ensemble / 錯誤分析用。"""
    df = pd.DataFrame(proba, columns=LABELS)
    df.insert(0, "instance_id", list(ids))
    assert proba.shape[1] == len(LABELS), "機率必須是 4 欄"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.6f")
    return path
