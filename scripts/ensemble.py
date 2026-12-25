"""把多個 run 的 dev 機率平均，產生新的預測與分數（模型之間「接起來」的標準方式）。

用法：
  python scripts/ensemble.py --runs outputs/<runA> outputs/<runB> [--weights 0.7 0.3] --name ens_xxx
每個 run 都必須有 track{N}_proba.csv（train.py 會自動產生）。只對所有 run 都有的 track 做平均。
輸出：outputs/<name>/track{N}_predictions.csv、track{N}_proba.csv，以及 results/runs/<name>.json
"""
import _bootstrap  # noqa: F401

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from dico import data, metrics, tracking
from dico.labels import ID2LABEL, LABELS
from dico.submission import write_predictions, write_proba

ROOT = Path(__file__).resolve().parent.parent

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--weights", nargs="+", type=float, default=None)
    ap.add_argument("--name", required=True, help="ASCII 名稱，例如 ens_mdeberta_tfidf")
    ap.add_argument("--member", default="ensemble")
    a = ap.parse_args()
    w = np.array(a.weights or [1.0] * len(a.runs))
    assert len(w) == len(a.runs), "--weights 數量要和 --runs 一樣"
    w = w / w.sum()

    tracks = None
    for r in a.runs:
        ts = {int(re.search(r"track(\d)", f.name).group(1)) for f in Path(r).glob("track*_proba.csv")}
        tracks = ts if tracks is None else tracks & ts
    if not tracks:
        raise SystemExit("這些 run 沒有共同的 track*_proba.csv")

    run_id = tracking.make_run_id(a.member, a.name)
    out_dir = ROOT / "outputs" / run_id
    results = {}
    for t in sorted(tracks):
        dev = data.load("dev", t)
        P = 0
        for wi, r in zip(w, a.runs):
            df = pd.read_csv(Path(r) / f"track{t}_proba.csv", keep_default_na=False).set_index("instance_id")
            P = P + wi * df.loc[dev.instance_id, LABELS].values
        labels = [ID2LABEL[i] for i in np.asarray(P).argmax(1)]
        pred = write_predictions(dev.instance_id, labels, out_dir / f"track{t}_predictions.csv")
        write_proba(dev.instance_id, P, out_dir / f"track{t}_proba.csv")
        s = metrics.evaluate(data.load_reference("dev", t), pd.read_csv(pred, keep_default_na=False))
        results[f"track{t}"] = s
        print(f"[dev track{t}] {metrics.format_scores(s)}")
    tracking.save_run(run_id, {
        "run_id": run_id, "member": a.member, "config": a.name, "model": "ensemble",
        "description": "prob average", "note": " + ".join(Path(r).name for r in a.runs),
        "git_commit": tracking.git_commit(), "train_seconds": 0,
        "config_full": {"runs": a.runs, "weights": w.tolist(), "inference": {"symmetric": None}},
        "dev": results,
    })
    print(f"[done] outputs/{run_id}/")
