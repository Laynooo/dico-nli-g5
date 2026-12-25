# Checkpoint 2 資料前處理與多語設定

戴治心｜12/9 12:00 前交付｜放在「新 1：實作方法」

## 實作方法正文

### 資料前處理

我們沿用 DiCo-NLI 官方的 train／dev 切分，使用 train 微調模型，再依 dev 的 Weighted F1 選擇最佳 epoch，並回報 dev 分數。每筆資料保留 `text1` 與 `text2` 的原始順序，因為交換片語可能改變蘊含方向。分詞器將兩段片語合成一組模型輸入，總長度上限為 64 tokens。關係標籤用作訓練目標，`instance_id` 用來對齊預測與評分資料。

### 多語言做法

我們以 mDeBERTa-v3-base 比較單軌與合併訓練。單軌設定使用各軌自己的 train 和 dev，先建立 T2 西班牙語與 T3 巴斯克語的基準。合併設定將 T1 英文、T2 西班牙語、T3 巴斯克語與 T4 混合語言的 train 一起訓練，再分軌評估各自的 dev。

在合併訓練中，固定訓練資料與其他設定，比較 `add_lang_tags` 開啟和關閉兩種做法。開啟時，根據 `text1_lang` 和 `text2_lang`，在各自的片語前加上 `[en]`、`[es]` 或 `[eu]`。例如，英文與西班牙語的輸入可寫成 `[en] a white dog` 和 `[es] un perro`。各軌以 Weighted F1、SoftCons 和 HardCons 評估。

## 投影片文字

- **資料前處理**：讀取官方 train／dev，保留 `text1`、`text2` 的順序。模型輸入取自該筆片語與其語言欄位，ID 留給輸出和評分。兩段片語一起分詞，上限為 64 tokens。
- **語言標記**：開啟 `add_lang_tags` 時，依各自語言在片語前加 `[en]`、`[es]` 或 `[eu]`。例如 `[en] a white dog` 搭配 `[es] un perro`。
- **多語實驗設計**：先用 T2 西語、T3 巴斯克語各自的 train 訓練，在各自的 dev 評分。再合併 T1–T4 的 train 訓練，分別評各軌 dev，控制其餘設定，比較語言標記開啟與關閉的差異。

## 口頭說明

我們保留兩段片語的順序，因為交換順序會改變蘊含的方向。多語實驗先建立西班牙語和巴斯克語各自的單語基準，再比較加入其他軌的訓練資料，以及在片語前標明語言，會如何影響各軌的表現。

對照檔案：[程式碼索引](../../docs/CODE_INDEX.md) · [資料載入](../../dico/data.py) · [模型前處理](../../models/hf_cross_encoder.py) · [訓練與評分](../../scripts/train.py)
