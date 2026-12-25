"""資料下載與載入。

規則（CodaBench Terms）：模型「只能」看到這筆資料自己的兩個片語與語言。
不可使用 instance_id、pair_id、reverse_pair_id、資料順序、或用文字比對找出反向那一筆。
所以 model.predict() 只會拿到 MODEL_INPUT_COLS 這幾欄。
"""
from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
BASE_URL = (
    "https://raw.githubusercontent.com/ilopezgazpio/"
    "SemEval-2027-Task-2-DiCo-NLI/main/final_data/final_data_{split}.zip"
)
TRACKS = {1: "en", 2: "es", 3: "eu", 4: "mixed"}
MODEL_INPUT_COLS = ["text1", "text2", "text1_lang", "text2_lang"]


def download(splits=("train", "dev"), force: bool = False) -> None:
    """下載官方 train/dev 到 data/<split>/。"""
    for split in splits:
        out = DATA_DIR / split
        if out.exists() and any(out.glob("*.csv")) and not force:
            print(f"[data] {split} 已存在，略過")
            continue
        url = BASE_URL.format(split=split)
        print(f"[data] 下載 {url}")
        raw = urllib.request.urlopen(url).read()
        out.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            for name in zf.namelist():
                if name.endswith(".csv"):
                    (out / Path(name).name).write_bytes(zf.read(name))
        print(f"[data] 完成 → {out}")


def _path(split: str, track: int, kind: str) -> Path:
    p = DATA_DIR / split / f"dico_nli_{split}_track{track}_{kind}.csv"
    if not p.exists():
        raise FileNotFoundError(f"{p} 不存在，請先執行 python scripts/download_data.py")
    return p


def load(split: str, track: int) -> pd.DataFrame:
    """完整資料（含 label、id），給訓練/評分用。"""
    return pd.read_csv(_path(split, track, "participant_labeled"), keep_default_na=False)


def load_unlabeled(split: str, track: int) -> pd.DataFrame:
    """沒有 label 的資料（test 用；dev/train 也可以，會丟掉 label）。

    官方 test 檔名還沒公布，依序找：
      dico_nli_{split}_track{N}_participant.csv
      dico_nli_{split}_track{N}_participant_unlabeled.csv
      dico_nli_{split}_track{N}_participant_labeled.csv（去掉 label）
    回傳至少含 instance_id + MODEL_INPUT_COLS。
    """
    for kind in ("participant", "participant_unlabeled", "participant_labeled"):
        p = DATA_DIR / split / f"dico_nli_{split}_track{track}_{kind}.csv"
        if p.exists():
            df = pd.read_csv(p, keep_default_na=False)
            break
    else:
        raise FileNotFoundError(
            f"找不到 data/{split}/dico_nli_{split}_track{track}_participant*.csv；"
            "官方 test 釋出後放到 data/test/，檔名不同請改這裡或用 predict.py --input")
    missing = {"instance_id", *MODEL_INPUT_COLS} - set(df.columns)
    if missing:
        raise ValueError(f"{p.name} 缺少欄位 {sorted(missing)}")
    return df.drop(columns=["label"], errors="ignore")


def load_reference(split: str, track: int) -> pd.DataFrame:
    """官方 reference（含 reverse_pair_id），只給評分用。"""
    return pd.read_csv(_path(split, track, "reference"), keep_default_na=False)


def model_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """把 DataFrame 裁成模型允許看到的欄位（不含任何 id / label）。"""
    return df[MODEL_INPUT_COLS].reset_index(drop=True).copy()


def load_tracks(split: str, tracks) -> pd.DataFrame:
    """多個 track 合併（例如用 track 1-4 一起訓練）。"""
    return pd.concat([load(split, t) for t in tracks], ignore_index=True)
