"""訓練 + dev 評分 + 輸出預測 + 寫實驗紀錄，所有人共用這支。

用法：
  python scripts/train.py --config configs/baseline_tfidf_lr.yaml
  python scripts/train.py --config configs/mdeberta.yaml --set model.params.lr=3e-5 --set seed=1

產出：
  outputs/<run_id>/track{N}_predictions.csv   dev 預測（可直接打包提交）
  outputs/<run_id>/config.yaml                實際使用的設定
  outputs/<run_id>/model/                     權重（save_model: true 時）
  results/runs/<run_id>.json                  分數紀錄（要 commit）
"""
import _bootstrap  # noqa: F401

import argparse
import re
import time
from pathlib import Path

import yaml

from dico import data, inference, metrics, tracking
from dico.base import build_model
from dico.config import load_config
from dico.labels import ID2LABEL
from dico.submission import write_predictions, write_proba

ROOT = Path(__file__).resolve().parent.parent


def apply_override(cfg: dict, expr: str) -> None:
    key, val = expr.split("=", 1)
    *path, last = key.split(".")
    d = cfg
    for k in path:
        d = d.setdefault(k, {})
    v = yaml.safe_load(val)
    if isinstance(v, str) and re.fullmatch(r"[+-]?\d+(\.\d*)?[eE][+-]?\d+", v):
        v = float(v)  # YAML 把 3e-5（沒有小數點）當成字串
    d[last] = v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], help="覆寫設定，例如 model.params.lr=3e-5")
    ap.add_argument("--note", default="", help="這次實驗的備註")
    args = ap.parse_args()

    cfg = load_config(args.config)
    for o in args.set:
        apply_override(cfg, o)
    cfg_name = Path(args.config).stem
    run_id = tracking.make_run_id(cfg["member"], cfg_name)
    tracking.set_seed(cfg["seed"])
    out_dir = ROOT / "outputs" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"[run] {run_id}")

    train_df = data.load_tracks("train", cfg["train_tracks"])
    dev_sel = data.load_tracks("dev", cfg["eval_tracks"])  # 只給模型選 epoch 用
    print(f"[data] train={len(train_df)} (tracks {cfg['train_tracks']})  dev={len(dev_sel)}")

    model = build_model(cfg["model"]["name"], cfg["model"]["params"])
    t0 = time.time()
    model.fit(train_df, dev_sel)
    train_sec = round(time.time() - t0, 1)
    if cfg["save_model"]:
        model.save(out_dir / "model")

    results = {}
    for track in cfg["eval_tracks"]:
        dev = data.load("dev", track)
        proba = inference.predict_proba(model, data.model_inputs(dev), symmetric=cfg["inference"]["symmetric"])
        labels = [ID2LABEL[i] for i in proba.argmax(1)]
        pred_path = write_predictions(dev.instance_id, labels, out_dir / f"track{track}_predictions.csv")
        write_proba(dev.instance_id, proba, out_dir / f"track{track}_proba.csv")  # 給 ensemble / 錯誤分析用
        scores = metrics.evaluate(data.load_reference("dev", track), pred_path_df(pred_path))
        results[f"track{track}"] = scores
        print(f"[dev track{track}] {metrics.format_scores(scores)}")

    record = {
        "run_id": run_id,
        "member": cfg["member"],
        "config": cfg_name,
        "model": cfg["model"]["name"],
        "description": cfg["description"],
        "note": args.note,
        "git_commit": tracking.git_commit(),
        "train_seconds": train_sec,
        "config_full": cfg,
        "dev": results,
    }
    path = tracking.save_run(run_id, record)
    print(f"[done] 紀錄 → {path.relative_to(ROOT)}，預測 → outputs/{run_id}/")


def pred_path_df(p):
    import pandas as pd
    return pd.read_csv(p, keep_default_na=False)


if __name__ == "__main__":
    main()
