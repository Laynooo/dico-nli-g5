"""Verify final experiment coverage and artifacts; all scores still come from train.py."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dico.labels import LABELS  # noqa: E402

configs = [f"{base}{suffix}" for base in ["majority", "gbdt_surface"]
           for suffix in ["", "_t2", "_t3", "_t4"]]
configs += ["llm_prompt_zero", "llm_prompt_few", "hf_seq2seq_flan_full", "hf_seq2seq_mt5"]
records = [json.loads(p.read_text(encoding="utf-8")) for p in (ROOT / "results/runs").glob("*.json")]
manifest = []
for config in configs:
    runs = [r for r in records if r.get("member") == "王緯宸" and r["config"] == config]
    assert sorted(r["config_full"]["seed"] for r in runs) == [42, 43, 44], f"Incomplete or duplicated seeds: {config}"
    settings = []
    for run in runs:
        cfg = json.loads(json.dumps(run["config_full"]))
        assert not cfg["inference"]["symmetric"]
        seed = cfg.pop("seed")
        for key in ["seed", "random_state"]:
            if key in cfg["model"]["params"]:
                assert cfg["model"]["params"].pop(key) == seed
        patience = cfg["model"]["params"].pop("early_stopping_patience", None)
        if config == "hf_seq2seq_mt5":
            assert patience == 1 or (seed == 42 and patience is None)
        settings.append(cfg)
        prediction_counts = {}
        for track in run["config_full"]["eval_tracks"]:
            folder = ROOT / "outputs" / run["run_id"]
            reference = pd.read_csv(ROOT / f"data/dev/dico_nli_dev_track{track}_reference.csv", keep_default_na=False)
            pred = pd.read_csv(folder / f"track{track}_predictions.csv", keep_default_na=False)
            proba = pd.read_csv(folder / f"track{track}_proba.csv", keep_default_na=False)
            assert list(proba.columns) == ["instance_id", *LABELS]
            assert pred.instance_id.is_unique and proba.instance_id.is_unique
            assert set(reference.instance_id) == set(pred.instance_id) == set(proba.instance_id)
            aligned = proba.set_index("instance_id").loc[pred.instance_id]
            values = aligned.to_numpy()
            assert np.isfinite(values).all() and (values >= 0).all()
            np.testing.assert_allclose(values.sum(axis=1), 1, atol=1e-5)
            assert [LABELS[i] for i in values.argmax(1)] == pred.label.tolist()
            prediction_counts[f"track{track}"] = {str(k): int(v) for k,v in pred.label.value_counts().items()}
        assert (ROOT / "outputs" / run["run_id"] / "model").is_dir()
        item = {"run_id": run["run_id"], "config": config, "seed": seed,
                "git_commit": run["git_commit"], "dev": run["dev"]}
        if config == "hf_seq2seq_mt5":
            item["prediction_counts"] = prediction_counts
        if config.startswith("hf_seq2seq_"):
            history = json.loads((folder / "model/training.json").read_text(encoding="utf-8"))
            epochs = history["history"]
            assert 1 <= len(epochs) <= cfg["model"]["params"]["epochs"]
            assert [h["epoch"] for h in epochs] == list(range(1, len(epochs)+1))
            if len(epochs) < cfg["model"]["params"]["epochs"]:
                assert patience == 1 and epochs[-1]["selection_dev_weighted_f1"] <= max(h["selection_dev_weighted_f1"] for h in epochs[:-1])
            best = max(history["history"], key=lambda h: h["selection_dev_weighted_f1"])
            assert history["best_epoch"] == best["epoch"]
            item["training"] = history
            if config == "hf_seq2seq_mt5" and patience is None:
                # Seed42 finished before early stopping was added. Reuse
                # only if patience=1 would select the identical saved epoch.
                running_best = epochs[0]
                for candidate in epochs[1:]:
                    if candidate["selection_dev_weighted_f1"] <= running_best["selection_dev_weighted_f1"]:
                        break
                    running_best = candidate
                assert running_best["epoch"] == history["best_epoch"]
                item["stopping_policy_note"] = "Seed42 ran 3 epochs before acceleration; patience1 selects the identical saved best epoch"
        manifest.append(item)
    assert all(cfg == settings[0] for cfg in settings), f"Settings differ beyond seed: {config}"

target = Path(__file__).with_name("final_experiment_manifest.json")
target.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"[OK] {len(manifest)} final runs: three seeds per config; complete prediction/probability artifacts")
