"""實驗紀錄：每次 run 寫一個 results/runs/<run_id>.json（要 commit 上去）。

每人各自新增檔案，不會互相 merge conflict。
python scripts/leaderboard.py 會把全部 json 匯整成 results/LEADERBOARD.md。
"""
from __future__ import annotations

import datetime as dt
import json
import random
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "results" / "runs"


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "nogit"


def make_run_id(member: str, config_name: str) -> str:
    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    # 檔名只用 ASCII，避免 Windows / git 中文路徑問題
    safe = re.sub(r"[^A-Za-z0-9_\-]+", "", config_name.replace(" ", "_")) or "run"
    return f"{ts}_{safe}_{random.randint(0, 0xffff):04x}"


def save_run(run_id: str, record: dict) -> Path:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    path = RUNS_DIR / f"{run_id}.json"
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def set_seed(seed: int) -> None:
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
