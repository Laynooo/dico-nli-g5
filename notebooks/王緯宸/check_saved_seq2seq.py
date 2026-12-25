"""Check saved final checkpoints against their recorded dev probabilities."""
import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dico import data
from dico.base import build_model
from dico.labels import LABELS

parser = argparse.ArgumentParser()
parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
args = parser.parse_args()
if args.device == 'cpu':
    torch.set_num_threads(2)

for config, seed in [("hf_seq2seq_flan_full", 42), ("hf_seq2seq_mt5", 42), ("hf_seq2seq_mt5", 43)]:
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in (ROOT / "results/runs").glob("*.json")]
    run = next(r for r in runs if r.get("member") == "王緯宸"
               and r["config"] == config and r["config_full"]["seed"] == seed)
    folder = ROOT / "outputs" / run["run_id"]
    model = build_model("hf_seq2seq")
    model.load(folder / "model", device=args.device)
    for track in run["config_full"]["eval_tracks"]:
        dev = data.load("dev", track).head(16)
        stored = pd.read_csv(folder / f"track{track}_proba.csv").set_index("instance_id")
        expected = stored.loc[dev.instance_id, LABELS].to_numpy()
        actual = model.predict_proba(data.model_inputs(dev))
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-3)
        print(f"[OK] {config} seed{seed} track{track}: saved/load dev probabilities match", flush=True)
    assert model.predict_proba(data.model_inputs(dev.head(0))).shape == (0, len(LABELS))
    del model
    gc.collect()
    if args.device != 'cpu':
        torch.cuda.empty_cache()
