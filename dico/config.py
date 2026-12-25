from __future__ import annotations

from pathlib import Path

import yaml

DEFAULTS = {
    "member": "unknown",           # 你的名字（記錄用）
    "description": "",
    "seed": 42,
    "train_tracks": [1],           # 用哪些 track 的 train 訓練（可多個合併）
    "eval_tracks": [1],            # 在哪些 track 的 dev 上評分 / 輸出預測
    "model": {"name": None, "params": {}},
    "inference": {"symmetric": False},
    "save_model": False,           # 是否存權重到 outputs/<run_id>/model
}


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    out = {**DEFAULTS, **cfg}
    out["model"] = {**DEFAULTS["model"], **cfg.get("model", {})}
    out["inference"] = {**DEFAULTS["inference"], **cfg.get("inference", {})}
    if not out["model"]["name"]:
        raise ValueError("config 缺少 model.name")
    return out
