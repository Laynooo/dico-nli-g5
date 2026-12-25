"""Resume full seq2seq experiments through the team training/scoring entry point."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]

def completed(config, seed):
    for p in (ROOT / "results/runs").glob("*.json"):
        r = json.loads(p.read_text(encoding="utf-8"))
        if r.get("member") == "王緯宸" and r["config"] == config and r["config_full"]["seed"] == seed:
            return True
    return False

for config in ["hf_seq2seq_flan_full", "hf_seq2seq_mt5"]:
    pending = [seed for seed in [42, 43, 44] if not completed(config, seed)]
    if not pending:
        print(f"[skip] {config}: all three seeds already completed", flush=True)
        continue
    # Interface checks use a tiny dataset and must not retain multi-GB resume
    # files. Only real, incomplete training runs need persistent progress.
    with tempfile.TemporaryDirectory(prefix="dico_preflight_") as folder:
        cfg = yaml.safe_load((ROOT / f"configs/{config}.yaml").read_text(encoding="utf-8"))
        cfg["model"]["params"]["resume_dir"] = None
        check_config = Path(folder) / f"{config}.yaml"
        check_config.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
        subprocess.run([sys.executable, "scripts/check_model.py", "--config", str(check_config)], cwd=ROOT, check=True)
    for seed in pending:
        subprocess.run([sys.executable, "scripts/train.py", "--config", f"configs/{config}.yaml",
                        "--set", f"seed={seed}", "--set", f"model.params.seed={seed}",
                        "--note", "Max3 epochs; early stopping if configured; best dev epoch; final seeds42/43/44; symmetric off"],
                       cwd=ROOT, check=True)
