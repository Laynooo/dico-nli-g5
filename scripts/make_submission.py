"""把一個或多個 run 的預測打包成 CodaBench zip。

用法：
  python scripts/make_submission.py --runs outputs/<run_id>
  python scripts/make_submission.py --runs outputs/<runA> outputs/<runB> --out submissions/final.zip
多個 run 有同一個 track 時，以後面的 run 為準（例如 track1-3 用 A，track4 用 B）。
"""
import _bootstrap  # noqa: F401

import argparse
import re
from pathlib import Path

from dico.submission import make_zip

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    files = {}
    for r in a.runs:
        for f in sorted(Path(r).glob("track*_predictions.csv")):
            files[int(re.search(r"track(\d)", f.name).group(1))] = f
    if not files:
        raise SystemExit("找不到 track*_predictions.csv")
    out = Path(a.out) if a.out else Path(a.runs[-1]) / "submission.zip"
    make_zip(files, out)
    print(f"[zip] {out}  內含 tracks {sorted(files)}（{', '.join(str(files[t]) for t in sorted(files))}）")
