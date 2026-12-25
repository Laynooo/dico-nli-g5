"""從步驟 A 的完整快取重算各類合併率，避免誤用每軌 50 筆抽樣表。

在 repo 根目錄執行 python notebooks/戴治心/translation_gate.py <快取路徑>
回傳 0 表示通過，2 表示應停止。缺譯、設定不符或不完整的資料會報錯。
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dico import data
from dico.config import load_config
from dico.labels import LABELS


def check(cache_path):
    params = load_config(ROOT / "configs/translate_en.yaml")["model"]["params"]
    cache = json.loads(Path(cache_path).read_text(encoding="utf-8"))
    prefix = f"{params['translator']}|{params['num_beams']}|"
    rows, stop = [], False
    for t in (2, 3):
        df = data.load("dev", t)
        if len(df) != 660 or set(df.label) != set(LABELS):
            raise ValueError(f"T{t} 資料不完整")
        def translated(side):
            return pd.Series([
                cache[f"{prefix}{lang}|{s}"] for lang, s in
                zip(df[side + "_lang"], df[side])
            ], index=df.index).str.lower()

        same = translated("text1").eq(translated("text2"))
        for name, mask in [
            *[(k, df.label.eq(k)) for k in LABELS],
            ("FE+BE+NEG", df.label.ne("EQUIVALENCE")),
        ]:
            count, total = int(same[mask].sum()), int(mask.sum())
            rows.append([f"T{t}", name, count, total, f"{count / total:.2%}"])
            if name == "FE+BE+NEG":
                stop |= count * 10 > total
    return pd.DataFrame(rows, columns=["track", "label", "same", "total", "rate"]), stop


if __name__ == "__main__":
    table, stop = check(sys.argv[1])
    print(table.to_string(index=False))
    table.to_csv(ROOT / "outputs" / "translation_gate.csv", index=False)
    print("STOP：任一軌 FE+BE+NEG 合計超過 10%" if stop else "PASS：兩軌皆未超過 10%")
    sys.exit(2 if stop else 0)
