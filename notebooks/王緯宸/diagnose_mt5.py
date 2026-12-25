"""Audit mT5 answer tokens, training loss, and predicted class counts."""
import argparse
import json
import shutil
import tempfile
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]


def answer_tokens(model_dir):
    # Windows SentencePiece requires an ASCII path on some systems.
    with tempfile.TemporaryDirectory(prefix="dico_mt5_audit_") as folder:
        for name in ("config.json", "tokenizer_config.json", "special_tokens_map.json",
                     "added_tokens.json", "spiece.model"):
            source = model_dir / name
            if source.is_file():
                shutil.copy2(source, folder)
        tokenizer = AutoTokenizer.from_pretrained(folder, use_fast=False, local_files_only=True)
        tokens = {letter: tokenizer.encode(letter, add_special_tokens=False) for letter in "ABCD"}
        if any(len(ids) != 1 for ids in tokens.values()) or len({ids[0] for ids in tokens.values()}) != 4:
            raise ValueError(f"Answer aliases must be distinct single tokens: {tokens}")
        return tokens


def diagnose(run_id):
    record = json.loads((ROOT / "results/runs" / f"{run_id}.json").read_text(encoding="utf-8"))
    output = ROOT / "outputs" / run_id
    model_dir = output / "model"
    if record["config_full"]["model"]["params"]["model_name"] != "google/mt5-base":
        raise ValueError(f"{run_id} is not an mT5-base run")
    train_log = json.loads((model_dir / "training.json").read_text(encoding="utf-8"))
    tracks = {}
    for track, scores in record["dev"].items():
        predictions = pd.read_csv(output / f"{track}_predictions.csv")
        counts = {str(label): int(count) for label, count in predictions.label.value_counts().items()}
        if len(predictions) != scores["n_instances"] or not predictions.instance_id.is_unique:
            raise ValueError(f"{run_id} {track}: inconsistent prediction count")
        tracks[track] = {
            "prediction_counts": counts,
            "constant_prediction": len(counts) == 1,
            **{name: scores[name] for name in ("weighted_f1", "soft_cons", "hard_cons")},
        }
    return {"run_id": run_id, "seed": record["config_full"]["seed"],
            "params": record["config_full"]["model"]["params"],
            "answer_token_ids": answer_tokens(model_dir), "training": train_log, "dev": tracks}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_ids", nargs="+")
    args = parser.parse_args()
    print(json.dumps([diagnose(run_id) for run_id in args.run_ids], ensure_ascii=False, indent=2))
