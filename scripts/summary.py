"""把 results/runs/*.json 依設定分組，算三項分數的平均 ± 標準差 → results/SUMMARY.md（報告用總表）。

用法：
  python scripts/summary.py                     # 全部 run
  python scripts/summary.py --min-seeds 3       # 只列跑滿 3 個 seed 的設定
  python scripts/summary.py --grep mdeberta     # 只列 config 名稱含 mdeberta 的

分組方式：除了 seed 以外設定完全相同的 run 算同一組（config 名稱、model.params、train_tracks、
symmetric 都一樣；eval_batch_size 不算）。同一個 config 用 --set 改過參數的 run 會分成不同組，並在「差異」欄列出改了什麼。
標準差是樣本標準差（ddof=1）；只有 1 個 seed 時顯示 "–"。
"""
import _bootstrap  # noqa: F401

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IGNORE_PARAMS = {"eval_batch_size"}  # 只影響速度、不影響結果的參數，不拿來分組
METRICS = [("weighted_f1", "wF1"), ("soft_cons", "SoftCons"), ("hard_cons", "HardCons")]


def setting_key(r: dict) -> tuple:
    cfg = r.get("config_full", {})
    params = (cfg.get("model") or {}).get("params") or {"runs": cfg.get("runs"), "weights": cfg.get("weights")}
    params = {k: v for k, v in params.items() if k not in IGNORE_PARAMS}
    sym = (cfg.get("inference") or {}).get("symmetric")
    return (r["config"], r["model"], json.dumps(params, sort_keys=True, ensure_ascii=False),
            json.dumps(cfg.get("train_tracks")), sym)


def diff_text(params_json: str, base_json: str) -> str:
    p, b = json.loads(params_json), json.loads(base_json)
    keys = sorted(set(p) | set(b))
    return ", ".join(f"{k}={p.get(k)}" for k in keys if p.get(k) != b.get(k) and k != "runs")


def fmt(vals: list[float]) -> str:
    m = statistics.mean(vals)
    return f"{m:.4f} ± {statistics.stdev(vals):.4f}" if len(vals) > 1 else f"{m:.4f} ± –"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-seeds", type=int, default=1)
    ap.add_argument("--grep", default="", help="只保留 config 名稱含此字串的 run")
    ap.add_argument("--out", default=str(ROOT / "results" / "SUMMARY.md"))
    a = ap.parse_args()

    groups = defaultdict(list)  # key -> [run]
    for p in sorted((ROOT / "results" / "runs").glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        if a.grep and a.grep not in r["config"]:
            continue
        groups[setting_key(r)].append(r)

    # 每個 config 最常見的 params 當基準，其他組列出差異
    base = {}
    for cfg_name in {k[0] for k in groups}:
        c = Counter()
        for k, rs in groups.items():
            if k[0] == cfg_name:
                c[k[2]] += len(rs)
        base[cfg_name] = c.most_common(1)[0][0]

    rows = defaultdict(list)  # track -> rows
    for key, rs in groups.items():
        cfg_name, model, params, train_tracks, sym = key
        tracks = sorted({t for r in rs for t in r["dev"]})
        for t in tracks:
            runs_t = [r for r in rs if t in r["dev"]]
            seeds = sorted({str(r.get("config_full", {}).get("seed", "?")) for r in runs_t})
            if len(runs_t) < a.min_seeds:
                continue
            vals = {m: [r["dev"][t][m] for r in runs_t] for m, _ in METRICS}
            rows[t].append({
                "config": cfg_name, "model": model, "diff": diff_text(params, base[cfg_name]),
                "train": ",".join(str(x) for x in json.loads(train_tracks) or []),
                "sym": "✓" if sym else ("" if sym is not None else "?"),
                "n": len(runs_t), "seeds": ",".join(seeds),
                "mean_f1": statistics.mean(vals["weighted_f1"]),
                **{m: fmt(vals[m]) for m, _ in METRICS},
            })

    lines = ["# 結果總表（自動產生：`python scripts/summary.py`）", "",
             "同一設定不同 seed 的 dev 分數：平均 ± 樣本標準差。依 wF1 平均排序。"
             "「差異」= 和同名 config 最常見設定不同的參數（用 --set 改過的 run）。", ""]
    for t in sorted(rows):
        lines += [f"## {t}", "",
                  "| config | 差異 | 模型 | train tracks | 對稱推論 | n | seeds | wF1 | SoftCons | HardCons |",
                  "|---|---|---|---|---|---:|---|---:|---:|---:|"]
        for x in sorted(rows[t], key=lambda x: -x["mean_f1"]):
            lines.append(f"| {x['config']} | {x['diff'].replace('|', '/')} | {x['model']} | {x['train']} | "
                         f"{x['sym']} | {x['n']} | {x['seeds']} | {x['weighted_f1']} | {x['soft_cons']} | "
                         f"{x['hard_cons']} |")
        lines.append("")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"[summary] {out}（{sum(len(v) for v in rows.values())} 列，{len(groups)} 組設定）")


if __name__ == "__main__":
    main()
