"""Verify four-track inputs before invoking the team's probability ensemble."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dico import data
from dico.labels import LABELS


def check_input(folder, expected_model, pretrained_param, expected_pretrained):
    run_id = folder.name
    record = json.loads((ROOT / "results" / "runs" / f"{run_id}.json").read_text(encoding="utf-8"))
    if record["model"] != expected_model:
        raise ValueError(f"{run_id}: expected {expected_model}")
    config = record["config_full"]
    if config["model"]["params"][pretrained_param] != expected_pretrained:
        raise ValueError(f"{run_id}: expected {expected_pretrained}")
    if config["inference"]["symmetric"] is not False:
        raise ValueError(f"{run_id}: expected plain inference")
    for track in range(1, 5):
        if f"track{track}" not in record["dev"]:
            raise ValueError(f"{run_id}: missing track {track} scores")
        path = folder / f"track{track}_proba.csv"
        frame = pd.read_csv(path, keep_default_na=False)
        if list(frame.columns) != ["instance_id", *LABELS]:
            raise ValueError(f"{path}: unexpected column names or order")
        expected_ids = data.load_reference("dev", track).instance_id
        if not frame.instance_id.is_unique or set(frame.instance_id) != set(expected_ids):
            raise ValueError(f"{path}: dev IDs differ or contain duplicates")
        values = frame[LABELS].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any() or not np.allclose(values.sum(1), 1, atol=1e-5):
            raise ValueError(f"{path}: invalid probability rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("encoder", type=Path, help="Folder named after the mDeBERTa run ID")
    parser.add_argument("flan", type=Path, help="Folder named after the FLAN-T5 run ID")
    args = parser.parse_args()
    encoder, flan = args.encoder.resolve(), args.flan.resolve()
    check_input(encoder, "hf_cross_encoder", "pretrained", "microsoft/mdeberta-v3-base")
    check_input(flan, "hf_seq2seq", "model_name", "google/flan-t5-base")
    subprocess.run(
        [sys.executable, "scripts/ensemble.py", "--runs", str(encoder.relative_to(ROOT)), str(flan.relative_to(ROOT)),
         "--weights", "0.5", "0.5", "--name", "ens_mdeberta_flan_multi", "--member", "王緯宸"],
        cwd=ROOT, check=True,
    )


if __name__ == "__main__":
    main()
