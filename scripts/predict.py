"""用存好的權重對 dev / test 預測，輸出 CodaBench 提交檔（Final evaluation 用這支）。

用法：
  python scripts/predict.py --run outputs/<run_id> --split test
  python scripts/predict.py --run outputs/<run_id> --split dev --tracks 1 2 3 4   # 驗證：分數應和 train.py 一樣
  python scripts/predict.py --run outputs/<run_id> --split test --no-symmetric
  # 權重從雲端下載、沒有 config.yaml 時：
  python scripts/predict.py --run G5-DiCo/weights/<run_id> --config configs/mdeberta.yaml --split test

需要：
  <run>/config.yaml（train.py 自動存；也可用 --config 指定）
  <run>/model/（save_model: true 時存的權重；也可用 --model-dir 指定）
  test 資料放在 data/test/dico_nli_test_track{N}_participant*.csv（見 dico.data.load_unlabeled）

產出（--out 預設 <run>/<split>/）：
  track{N}_predictions.csv、track{N}_proba.csv、submission.zip
  split 有 reference 檔（dev）時順便印出三項分數；test 沒有答案，只產生檔案。
"""
import _bootstrap  # noqa: F401

import argparse
from pathlib import Path

import pandas as pd

from dico import data, inference, metrics
from dico.base import build_model
from dico.config import load_config
from dico.labels import ID2LABEL
from dico.submission import make_zip, write_predictions, write_proba


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="outputs/<run_id>（含 config.yaml 與 model/）")
    ap.add_argument("--split", default="test", help="dev 或 test（對應 data/<split>/）")
    ap.add_argument("--tracks", nargs="+", type=int, default=None, help="預設 = config 的 eval_tracks")
    ap.add_argument("--config", default=None, help="預設 <run>/config.yaml")
    ap.add_argument("--model-dir", default=None, help="預設 <run>/model")
    ap.add_argument("--out", default=None, help="輸出資料夾，預設 <run>/<split>")
    ap.add_argument("--input", default=None,
                    help="直接指定輸入 csv（含 instance_id,text1,text2,text1_lang,text2_lang），只能配一個 track")
    sym = ap.add_mutually_exclusive_group()
    sym.add_argument("--symmetric", dest="symmetric", action="store_true", default=None)
    sym.add_argument("--no-symmetric", dest="symmetric", action="store_false")
    a = ap.parse_args()

    run = Path(a.run)
    cfg = load_config(a.config or run / "config.yaml")
    model_dir = Path(a.model_dir) if a.model_dir else run / "model"
    if not model_dir.exists():
        raise SystemExit(f"找不到權重 {model_dir}（訓練時要 save_model: true，或用 --model-dir 指定）")
    tracks = a.tracks or cfg["eval_tracks"]
    if a.input and len(tracks) != 1:
        raise SystemExit("--input 只能搭配一個 --tracks")
    symmetric = cfg["inference"]["symmetric"] if a.symmetric is None else a.symmetric
    out_dir = Path(a.out) if a.out else run / a.split

    model = build_model(cfg["model"]["name"], cfg["model"]["params"])
    model.load(model_dir)
    print(f"[predict] model={cfg['model']['name']} weights={model_dir} split={a.split} "
          f"tracks={tracks} symmetric={symmetric}")

    files = {}
    for t in tracks:
        df = pd.read_csv(a.input, keep_default_na=False) if a.input else data.load_unlabeled(a.split, t)
        proba = inference.predict_proba(model, data.model_inputs(df), symmetric=symmetric)
        labels = [ID2LABEL[i] for i in proba.argmax(1)]
        files[t] = write_predictions(df.instance_id, labels, out_dir / f"track{t}_predictions.csv")
        write_proba(df.instance_id, proba, out_dir / f"track{t}_proba.csv")
        msg = f"[{a.split} track{t}] n={len(df)}"
        try:
            ref = data.load_reference(a.split, t)
        except FileNotFoundError:
            ref = None
        if ref is not None and not a.input:
            msg += "  " + metrics.format_scores(metrics.evaluate(ref, pd.read_csv(files[t], keep_default_na=False)))
        print(msg)

    z = make_zip(files, out_dir / "submission.zip")
    print(f"[done] {z}（tracks {sorted(files)}）→ 上傳 CodaBench")


if __name__ == "__main__":
    main()
