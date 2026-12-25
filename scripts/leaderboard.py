"""匯整 results/runs/*.json → results/LEADERBOARD.md（依 track 分表、依 HardCons 排序）。

用法：python scripts/leaderboard.py
"""
import _bootstrap  # noqa: F401

import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

if __name__ == "__main__":
    rows = defaultdict(list)
    for p in sorted((ROOT / "results" / "runs").glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        for track, s in r["dev"].items():
            rows[track].append((s, r))
    lines = ["# Dev Leaderboard（自動產生，勿手動修改）", "",
             "產生方式：`python scripts/leaderboard.py`", ""]
    for track in sorted(rows):
        lines += [f"## {track}", "",
                  "| HardCons | SoftCons | wF1 | 模型 | config | 成員 | 對稱推論 | 備註 | run_id |",
                  "|---:|---:|---:|---|---|---|---|---|---|"]
        for s, r in sorted(rows[track], key=lambda x: -x[0]["hard_cons"]):
            sym = "✓" if r["config_full"]["inference"]["symmetric"] else ""
            note = (r.get("note") or r.get("description") or "").replace("|", "/")
            lines.append(f"| {s['hard_cons']:.4f} | {s['soft_cons']:.4f} | {s['weighted_f1']:.4f} | "
                         f"{r['model']} | {r['config']} | {r['member']} | {sym} | {note} | `{r['run_id']}` |")
        lines.append("")
    out = ROOT / "results" / "LEADERBOARD.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"[leaderboard] {out.relative_to(ROOT)}（{sum(len(v) for v in rows.values())} 筆）")
