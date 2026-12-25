# CP2 多語言實驗結果

戴治心｜mDeBERTa-v3-base｜官方 dev｜seed 42

## 訓練與評估

T2 西班牙語與 T3 巴斯克語各以單軌官方 train 微調，再評各自的 dev。合併模型使用 T1–T4 共 27,378 筆 train 訓練，最後分軌評估。加語言標記的設定在兩段片語前各加上自己的 `[en]`、`[es]` 或 `[eu]`。所有設定關閉對稱推論，保留片語順序，最多 64 tokens，訓練 5 個 epoch 並依 dev wF1 選擇 checkpoint。

## Dev 分數

每格依序列出 Weighted F1、SoftCons、HardCons。T4 是跨語軌，單語欄以破折號表示。

| Dev 軌 | 單語 | 合併 | 合併＋語言標記 |
|---|---:|---:|---:|
| T2 | 0.7424 / 0.8231 / 0.7365 | 0.7712 / 0.8773 / 0.7978 | 0.7731 / 0.8845 / 0.7978 |
| T3 | 0.7506 / 0.8448 / 0.7798 | 0.7447 / 0.8448 / 0.7545 | 0.7666 / 0.8592 / 0.7762 |
| T4 | — | 0.7454 / 0.8496 / 0.7563 | 0.7650 / 0.8562 / 0.7738 |

- T2 單語 [`20261213-112636_mdeberta_mono_t2_969a`](../../results/runs/20261213-112636_mdeberta_mono_t2_969a.json)
- T3 單語 [`20261213-112917_mdeberta_mono_t3_3146`](../../results/runs/20261213-112917_mdeberta_mono_t3_3146.json)
- 合併基準（許逸銘）[`20261209-020747_mdeberta_b71b`](../../results/runs/20261209-020747_mdeberta_b71b.json)
- 合併＋語言標記 [`20261213-113158_mdeberta_multi_lang_4d8f`](../../results/runs/20261213-113158_mdeberta_multi_lang_4d8f.json)

## T4 的六個語言方向

以合併＋語言標記的 T4 預測與官方 dev 對齊。方向依 `text1_lang → text2_lang` 定義，例如 `en-es` 是英文片語接西班牙語片語。六組各有 660 筆資料。各組使用共用 scorer 計算四類的 Weighted F1。完整 T4 的 SoftCons 與 HardCons 見上表。

![帶語言標記的 T4 dev 各語言方向 Weighted F1](t4_by_lang.png)

| 語言方向 | 樣本數 | Weighted F1 |
|---|---:|---:|
| `en-es` | 660 | 0.7667 |
| `en-eu` | 660 | 0.7555 |
| `es-en` | 660 | 0.7777 |
| `es-eu` | 660 | 0.7635 |
| `eu-en` | 660 | 0.7680 |
| `eu-es` | 660 | 0.7585 |

## 結果解讀

合併訓練相對單語基準，T2 的 wF1 變化為 +2.88 個百分點，T3 為 -0.59 個百分點。在合併設定加入語言標記後，相對於組內的無標記基準，T2、T3、T4 分別變化 +0.19、+2.19、+1.96 個百分點。

帶標記模型在 T4 最低分的方向為 `en-eu`（0.7555），最高分的方向為 `es-en`（0.7777）。目前每種設定各有一個 seed。無標記基準沿用團隊既有結果，而帶標記及單語模型在 Colab T4 重跑，分數差距應視為探索結果。正式成果以 seed 42、43、44 的平均及標準差為準。

## 重現

從 repo 根目錄下載官方 train、dev 資料後，執行以下指令。

```bash
python scripts/download_data.py
python scripts/check_model.py --config configs/mdeberta_multi_lang.yaml --n 16
python scripts/train.py --config configs/mdeberta_multi_lang.yaml
```

在 [T4 分析 Notebook](t4_by_lang.ipynb) 的 `run_ids` 填入新 run ID，即可從該次的 T4 dev 預測重現分組結果。