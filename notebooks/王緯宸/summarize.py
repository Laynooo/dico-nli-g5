"""從團隊 run 紀錄彙整三項指標，不另行計算模型評分。"""
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
groups = defaultdict(list)
for path in sorted((ROOT / "results/runs").glob("*.json")):
    run = json.loads(path.read_text(encoding="utf-8"))
    if run.get("member") != "王緯宸":
        continue
    for track, scores in run["dev"].items():
        groups[(run["config"], track, run["config_full"]["inference"]["symmetric"])].append((run, scores))

lines = ["王緯宸：DiCo-NLI 架構比較交付", "",
         "所有數字來自團隊 scripts/train.py 的完整 dev 評估。指標為小數，std 採樣本標準差 ddof=1。",
         "Majority/GBDT 各 track 獨立訓練；LLM fit 不更新權重。所有實驗 symmetric=false。",
         "GBDT 為 CP1 圖中 11 特徵的重建，不宣稱精確重現未提供的 CP1 原始程式。",
         "LLM 固定 Qwen2.5-0.5B-Instruct；four-label aliases ABCD conditional softmax；英文提示。",
         "Seq2seq 最終設定為 hf_seq2seq_flan_full / hf_seq2seq_mt5，最多 3 epochs，以 dev 選 epoch。",
         "為了加速，mT5 seed43/44 採 early stopping patience=1；seed42 已跑滿3 epochs，但同一早停規則會選到相同的最佳 epoch（另由 manifest 驗證）。",
         "hf_seq2seq_flan 是早期 1-epoch pilot，獨立列出，不混入最終三 seed 平均。",
         "", "config / track / symmetric / seeds / wF1 / SoftCons / HardCons"]
for (config, track, symmetric), items in sorted(groups.items()):
    seeds = [item[0]["config_full"]["seed"] for item in items]
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"Duplicate seeds for {config}/{track}; select runs explicitly before averaging")
    cells = []
    for metric in ["weighted_f1", "soft_cons", "hard_cons"]:
        values = [item[1][metric] for item in items]
        cell = f"{statistics.mean(values):.4f}"
        cell += f" ± {statistics.stdev(values):.4f}" if len(values)>1 else " (single seed)"
        cells.append(cell)
    lines.append(f"{config} / {track} / {symmetric} / {sorted(seeds)} / " + " / ".join(cells))
lines += ["", "Run IDs（對照 results/runs/*.json）："]
for items in groups.values():
    lines.extend(run["run_id"] for run, _ in items)
# Multi-track runs appear in several groups: deduplicate while retaining order.
lines = list(dict.fromkeys(lines))
target = Path(__file__).with_name("checkpoint2_results.txt")
target.write_text("\n".join(lines)+"\n", encoding="utf-8")
print(target)
