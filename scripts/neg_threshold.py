"""NEG 閾值：NEG 要更有把握才輸出。閾值只從 train 切出的 holdout 選，不看 dev。

做法：log p(NEG) 減掉 b 再取 argmax。b 是全部 track 共用的一個數字。
b 的選法固定：holdout 上 wF1 最多只能比 b=0 低 0.005（排名看 wF1），在這個範圍內取三項平均最高的 b；
同分取較小的 b。
pair_id 只用來切 holdout（同一對的所有語言與方向放同一邊），不會給模型。

1) 選閾值（要 GPU，等於多訓練一個模型）：
  python scripts/neg_threshold.py fit --config configs/mdeberta_multi_lang.yaml --set model.params.lr=3e-5
  → results/thresholds/<name>.json（要 commit），holdout 機率在 outputs/<name>/

2) 套用到任何 run 或 ensemble 的機率檔（不用 GPU）：
  python scripts/neg_threshold.py apply --run outputs/<run_id> --threshold results/thresholds/<name>.json \
      --mode plain --name mdeberta_neg --member 林綖宣
  --mode 要和機率檔一致：機率是用對稱推論算的就用 sym。
  test：加 --split test，機率檔資料夾用 predict.py 產生的 outputs/<run_id>/test。
"""
import _bootstrap  # noqa: F401

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dico import data, inference, metrics, tracking
from dico.base import build_model
from dico.config import load_config
from dico.labels import ID2LABEL, LABEL2ID, LABELS
from dico.submission import make_zip, write_predictions, write_proba
from train import apply_override

ROOT = Path(__file__).resolve().parent.parent
GRID = [round(0.25 * i, 2) for i in range(17)]  # 0 ~ 4
MAX_F1_DROP = 0.005
KEYS = ("weighted_f1", "soft_cons", "hard_cons")


def shift(P: np.ndarray, b: float) -> np.ndarray:
    Q = np.asarray(P, dtype=float).copy()
    Q[:, LABEL2ID["NEGATIVE_OTHER"]] *= np.exp(-b)
    return Q / Q.sum(1, keepdims=True)


def score(ref: pd.DataFrame, P: np.ndarray) -> list[float]:
    pred = pd.DataFrame({"instance_id": ref.instance_id, "label": [ID2LABEL[i] for i in P.argmax(1)]})
    s = metrics.evaluate(ref, pred)
    return [s[k] for k in KEYS]


def split_pairs(pair_ids, frac: float, seed: int) -> set:
    ids = np.array(sorted(set(pair_ids)))
    np.random.default_rng(seed).shuffle(ids)
    return set(ids[: round(len(ids) * frac)])


def fit(a):
    cfg = load_config(a.config)
    for o in a.set:
        apply_override(cfg, o)
    tracking.set_seed(cfg["seed"])
    train_df = data.load_tracks("train", cfg["train_tracks"])
    held = split_pairs(train_df.pair_id, a.holdout, seed=0)
    part = train_df[~train_df.pair_id.isin(held)].reset_index(drop=True)
    print(f"[holdout] 訓練 {len(part)} 筆，holdout {len(train_df) - len(part)} 筆（{len(held)} 對）")
    model = build_model(cfg["model"]["name"], cfg["model"]["params"])
    model.fit(part, data.load_tracks("dev", cfg["eval_tracks"]))  # dev 只用來選 epoch，和 train.py 相同

    name = f"{dt.datetime.now():%Y%m%d-%H%M%S}_neg_{Path(a.config).stem}"
    result = {"name": name, "config": Path(a.config).stem, "config_full": cfg, "holdout": a.holdout, "modes": {}}
    for mode in ("plain", "sym"):
        per_track = {}
        for t in cfg["eval_tracks"]:
            ref = data.load_reference("train", t)
            ref = ref[ref.pair_id.isin(held)].reset_index(drop=True)
            P = inference.predict_proba(model, data.model_inputs(ref), symmetric=mode == "sym")
            write_proba(ref.instance_id, P, ROOT / "outputs" / name / mode / f"track{t}_proba.csv")
            per_track[t] = (ref, P)
        table = {b: np.mean([score(ref, shift(P, b)) for ref, P in per_track.values()], axis=0) for b in GRID}
        ok = [b for b in GRID if table[b][0] >= table[0.0][0] - MAX_F1_DROP]
        best = max(ok, key=lambda b: (round(float(table[b].mean()), 6), -b))
        result["modes"][mode] = {"b": best, "table": {str(b): [round(float(v), 4) for v in s] for b, s in table.items()}}
        print(f"\n[{mode}] holdout 各 track 平均   b   wF1   Soft   Hard")
        for b in GRID:
            print(f"  {'→' if b == best else ' '} {b:4.2f}  " + "  ".join(f"{v:.4f}" for v in table[b]))
    out = ROOT / "results" / "thresholds" / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[done] {out.relative_to(ROOT)}")


def apply(a):
    th = json.loads(Path(a.threshold).read_text(encoding="utf-8"))
    b = th["modes"][a.mode]["b"]
    files = sorted(Path(a.run).glob("track*_proba.csv"))
    if not files:
        raise SystemExit(f"{a.run} 沒有 track*_proba.csv")
    run_id = tracking.make_run_id(a.member, a.name)
    out_dir = ROOT / "outputs" / run_id
    results, preds = {}, {}
    for f in files:
        t = int(f.name[5])
        df = pd.read_csv(f, keep_default_na=False)
        P0 = df[LABELS].values
        P = shift(P0, b)
        preds[t] = write_predictions(df.instance_id, [ID2LABEL[i] for i in P.argmax(1)],
                                     out_dir / f"track{t}_predictions.csv")
        write_proba(df.instance_id, P, out_dir / f"track{t}_proba.csv")
        if a.split == "dev":
            ref = data.load_reference("dev", t)
            order = df.set_index("instance_id").loc[ref.instance_id, LABELS].values
            results[f"track{t}"] = metrics.evaluate(ref, pd.read_csv(preds[t], keep_default_na=False))
            print(f"[dev track{t}] 原本 " + " / ".join(f"{v:.4f}" for v in score(ref, order))
                  + "  → 閾值後 " + metrics.format_scores(results[f"track{t}"]))
    print(f"[zip] {make_zip(preds, out_dir / 'submission.zip')}")
    if results:
        avg = np.mean([[r[k] for k in KEYS] for r in results.values()], axis=0)
        print("[dev 平均] " + " / ".join(f"{v:.4f}" for v in avg))
        tracking.save_run(run_id, {
            "run_id": run_id, "member": a.member, "config": a.name, "model": "neg_threshold",
            "description": f"NEG 閾值 b={b}（{a.mode}），從 train holdout 選",
            "note": f"{Path(a.run).name} + {Path(a.threshold).name}",
            "git_commit": tracking.git_commit(), "train_seconds": 0,
            "config_full": {"runs": [a.run], "threshold": b, "threshold_file": Path(a.threshold).name,
                            "inference": {"symmetric": a.mode == "sym"}},
            "dev": results,
        })
        print(f"[done] results/runs/{run_id}.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(required=True)
    f = sub.add_parser("fit")
    f.add_argument("--config", required=True)
    f.add_argument("--set", action="append", default=[])
    f.add_argument("--holdout", type=float, default=0.2)
    f.set_defaults(fn=fit)
    p = sub.add_parser("apply")
    p.add_argument("--run", required=True)
    p.add_argument("--threshold", required=True)
    p.add_argument("--mode", choices=["plain", "sym"], required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--member", required=True)
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.set_defaults(fn=apply)
    a = ap.parse_args()
    a.fn(a)
