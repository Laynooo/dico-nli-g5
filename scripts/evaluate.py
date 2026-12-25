"""對任何預測檔算官方三項分數。

用法：python scripts/evaluate.py --pred outputs/<run_id>/track1_predictions.csv --track 1 [--split dev]
"""
import _bootstrap  # noqa: F401

import argparse
import json

import pandas as pd

from dico import data, metrics

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--track", type=int, required=True)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--full", action="store_true", help="印出完整結果（含 confusion matrix）")
    a = ap.parse_args()
    s = metrics.evaluate(data.load_reference(a.split, a.track), pd.read_csv(a.pred, keep_default_na=False))
    print(json.dumps(s, indent=2) if a.full else metrics.format_scores(s))
