"""介面檢查：確認一個模型照規格實作，可以和大家的程式接起來。開 PR 前請先跑。

用法：python scripts/check_model.py --config configs/<你的>.yaml [--n 200]
會用 track1 train 的前 n 筆訓練（加快速度），檢查：
  1. predict_proba 回傳 shape (n, 4)、每列總和 ≈ 1、沒有 NaN
  2. 模型只拿到 text1/text2/text1_lang/text2_lang 四欄也能預測（沒偷用 id 欄位）
  3. 打亂輸入順序後，每一筆的預測不變（沒用到資料列順序）
  4. 標籤欄位順序 = [EQ, FE, BE, NEG]

FP16：GPU 上的混合精度推論，padding 長度隨 batch 組成改變，打亂順序後機率會差到 1e-3 以上
（林綖宣測過：FP16+batch128 FAIL、FP16+batch1 PASS、FP32+batch128 PASS）。
這是數值誤差，不是模型偷看順序，所以檢查時一律把 fp16 關掉（模型有 fp16 參數才關），
訓練與正式推論的設定不受影響。要照原設定檢查可加 --keep-fp16。
"""
import _bootstrap  # noqa: F401

import argparse
import inspect

import numpy as np

from dico import data
from dico.base import build_model
from dico.config import load_config
from dico.labels import LABELS
from train import apply_override

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--keep-fp16", action="store_true", help="不要關掉 fp16（預設檢查時用 FP32）")
    ap.add_argument("--set", action="append", default=[], help="覆寫設定，用法同 train.py")
    a = ap.parse_args()
    cfg = load_config(a.config)
    for o in a.set:
        apply_override(cfg, o)
    params = dict(cfg["model"]["params"])
    if not a.keep_fp16:
        from dico.base import _REGISTRY, list_models
        list_models()  # 觸發註冊
        cls = _REGISTRY.get(cfg["model"]["name"])
        if cls is not None and ("fp16" in params or "fp16" in inspect.signature(cls.__init__).parameters):
            params["fp16"] = False
            print("[check] 檢查時用 FP32（fp16=False），避免混合精度誤差影響順序檢查")
    tr = data.load("train", 1).sample(frac=1, random_state=0).head(a.n).reset_index(drop=True)
    dev = data.load("dev", 1).head(a.n).reset_index(drop=True)
    model = build_model(cfg["model"]["name"], params)
    model.fit(tr, dev)

    X = data.model_inputs(dev)
    assert list(X.columns) == data.MODEL_INPUT_COLS
    P = np.asarray(model.predict_proba(X))
    assert P.shape == (len(X), len(LABELS)), f"shape 應為 {(len(X), 4)}，實際 {P.shape}"
    assert not np.isnan(P).any(), "有 NaN"
    assert np.allclose(P.sum(1), 1, atol=1e-3), "每列機率總和應為 1"
    perm = np.random.default_rng(0).permutation(len(X))
    P2 = np.asarray(model.predict_proba(X.iloc[perm].reset_index(drop=True)))
    assert np.allclose(P2, P[perm], atol=1e-3), "打亂順序後預測改變：模型不可依賴資料列順序"
    print(f"[OK] {cfg['model']['name']} 通過介面檢查（n={len(X)}）")
