# CP3 T4 六個語言方向的三 seed 結果

許逸銘以帶語言標記的 mDeBERTa-v3-base 合併訓練 T1–T4，學習率為 `3e-5`，訓練 5 個 epoch，關閉對稱推論。使用 seed 42、43、44 的原始 T4 dev 預測，各 3,960 筆。重算後，完整 T4 的 wF1、SoftCons、HardCons 都與各次 run 的紀錄相符。

每個語言方向有 660 筆，依兩段片語的順序分組。每個 seed 各算一次 Weighted F1，表格和長條圖呈現三次分數的平均 ± 樣本標準差（`ddof=1`）。

| T4 方向 | Seed 42 | Seed 43 | Seed 44 | 平均 ± 標準差 |
|---|---:|---:|---:|---:|
| `en-es` | 0.7670 | 0.7727 | 0.7734 | 0.7710 ± 0.0035 |
| `en-eu` | 0.7368 | 0.7427 | 0.7512 | 0.7436 ± 0.0072 |
| `es-en` | 0.7746 | 0.7735 | 0.7802 | 0.7761 ± 0.0036 |
| `es-eu` | 0.7424 | 0.7514 | 0.7365 | 0.7434 ± 0.0075 |
| `eu-en` | 0.7294 | 0.7508 | 0.7678 | 0.7493 ± 0.0192 |
| `eu-es` | 0.7393 | 0.7618 | 0.7359 | 0.7457 ± 0.0141 |

![T4 六個語言方向的三 seed 平均 Weighted F1 與樣本標準差](t4_by_lang_3seeds.png)

完整 T4 的 Weighted F1 是 **0.7549 ± 0.0059**。完整 T4 先用每個 seed 的全部預測計分，再跨 seed 彙整。

## 報告用結論

西班牙語→英語（`es-en`）在三個 seed 都最高，平均 wF1 為 **0.7761**。四個涉及巴斯克語的方向，在每個 seed 都低於兩個英語與西班牙語之間的方向。三個 seed 的最低分分別是 `eu-en`、`en-eu`、`eu-es`。以三次平均來看，`es-eu` 最低（**0.7434**），與 `en-eu`（0.7436）相近。這組實驗支持「涉及巴斯克語的組合較難」，最低分的特定方向則隨 seed 改變。

## 選做：XLM-R-base 對照

以同樣的語言標記、合併資料、學習率 `3e-5` 和 seed 42，將預訓練模型改為 `xlm-roberta-base`，訓練 5 個 epoch。最佳 checkpoint 依合併 dev wF1 選為第 4 個 epoch。

| Dev 軌 | mDeBERTa wF1 | XLM-R wF1 | XLM-R SoftCons | XLM-R HardCons |
|---|---:|---:|---:|---:|
| T1 | 0.8088 | 0.6942 | 0.8267 | 0.7148 |
| T2 | 0.7958 | 0.6689 | 0.7906 | 0.6570 |
| T3 | 0.7580 | 0.6531 | 0.8123 | 0.6787 |
| T4 | 0.7482 | 0.6318 | 0.7822 | 0.6384 |

在這組設定下，XLM-R 的四軌 Weighted F1 都較低，T4 比同 seed 的 mDeBERTa 低 **11.64 個百分點**。這是一次架構對照。兩次訓練使用各自的執行環境。[XLM-R run 紀錄](../../results/runs/20261215-082944_mdeberta_multi_xlmr_04f6.json) · [XLM-R 設定](../../configs/mdeberta_multi_xlmr.yaml)

## 來源與重現

- Seed 42 [GitHub run 紀錄](../../results/runs/20261214-020010_mdeberta_multi_lang_3c7f.json)
- Seed 43 [GitHub run 紀錄](../../results/runs/20261214-021250_mdeberta_multi_lang_9c98.json)
- Seed 44 [GitHub run 紀錄](../../results/runs/20261214-022222_mdeberta_multi_lang_892e.json)

下載官方 dev 資料與三個 run 的 `track4_predictions.csv` 後，可按 [T4 分組 Notebook](t4_by_lang.ipynb) 的說明重算。
