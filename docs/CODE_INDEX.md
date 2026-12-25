# 程式碼索引

> 整理日期：2026-12-25。競賽：SemEval-2027 Task 2 DiCo-NLI（[CodaBench 18038](https://www.codabench.org/competitions/18038/)）。
> 這份說明誰寫了哪些程式、怎麼執行。分數見 [`results/SUMMARY.md`](../results/SUMMARY.md) 和 `results/runs/*.json`。

## 1. 一分鐘看懂架構

所有人共用同一套介面，所以每個人的模型都能用同一支指令訓練、評分、比較：

```text
configs/<實驗>.yaml ──► scripts/train.py ──► models/<方法>.py（繼承 dico.base.BaseModel）
                              │                 fit(train_df, dev_df) / predict_proba(X) → (n, 4)
                              ├─► dico/metrics.py   官方三項指標 wF1 / SoftCons / HardCons
                              ├─► outputs/<run_id>/  dev 預測、機率、權重（不進 git）
                              └─► results/runs/<run_id>.json  分數＋完整設定（進 git，可重現）
```

- 模型只拿得到 `text1, text2, text1_lang, text2_lang` 四欄（`dico/data.py::model_inputs`），從程式上擋掉 `pair_id`、資料順序等違規特徵。
- 標籤順序統一由 `dico/labels.py` 定義：`EQUIVALENCE, FORWARD_ENTAILMENT, BACKWARD_ENTAILMENT, NEGATIVE_OTHER`。
- `results/runs/` 共 126 筆實驗紀錄。`results/LEADERBOARD.md` 和 `results/SUMMARY.md` 由 `scripts/leaderboard.py`、`scripts/summary.py` 產生。

## 2. 成員與程式碼對照

依開發時的 git 紀錄整理。

### 蔡翔宇：共用框架、資料、評分、提交、整合

| 檔案 | 內容 |
|---|---|
| `dico/data.py` | 下載官方資料、載入各 track、`model_inputs()` 只留允許的 4 欄 |
| `dico/metrics.py` | 官方三項指標（與官方 scorer 同邏輯，已和 CodaBench 分數核對一致） |
| `dico/base.py`、`dico/labels.py`、`dico/config.py` | 模型共用介面 `BaseModel` + `@register`、標籤順序與反向對照、YAML 預設值 |
| `dico/inference.py` | 對稱推論：同一筆算 f(a,b) 與 f(b,a) 再平均 |
| `dico/submission.py`、`dico/tracking.py` | 寫預測檔、打包 CodaBench zip；實驗紀錄 JSON |
| `dico/augment.py` | Flip 資料增強函式（隨初始框架 commit；檔頭標註林綖宣負責，林綖宣接入模型並做實驗） |
| `scripts/train.py`、`evaluate.py`、`make_submission.py`、`download_data.py`、`leaderboard.py` | 全組共用的訓練、評分、打包、排行榜指令 |
| `scripts/check_model.py` | 介面檢查（輸出形狀、機率總和、不依賴資料順序；檢查時用 FP32 排除混合精度誤差） |
| `scripts/predict.py`、`dico/data.py` 的 `load_unlabeled` | 用存好的權重對 dev/test 預測並打包 CodaBench zip（Final evaluation 用） |
| `scripts/summary.py` | 同設定多 seed 的平均 ± 標準差總表 → `results/SUMMARY.md` |
| `scripts/ensemble.py` | 多個 run 的機率加權平均 |
| `models/tfidf_lr.py`、`configs/baseline_tfidf_lr.yaml`、`configs/smoke_test.yaml` | TF-IDF + Logistic Regression baseline |
| `models/hf_cross_encoder.py`（初版）、`configs/mdeberta.yaml`、`configs/mdeberta_consistency.yaml` | Transformer cross-encoder 初版（含一致性 loss 的程式介面），後續由許逸銘、林綖宣修改與實驗 |
| `configs/mdeberta_mono_t2.yaml`、`mdeberta_mono_t3.yaml` | 戴治心單語實驗的 config（由蔡翔宇代為 commit） |
| `scripts/neg_threshold.py`、`scripts/translation_check.py`、`models/hf_translate_en.py`、`models/hf_llm_lora.py` 與對應 config | NEG 閾值、翻成英文再訓練、LoRA 微調的程式，由林綖宣、戴治心執行 |
| `configs/mdeberta_nli.yaml` | 從公開的 NLI 預訓練模型開始微調 |
| `results/runs/20261225-110307_ens_e1_translate_en_c8d9.json` | E1＋英譯集成，目前分數最高的組合 |
| `README.md`、`docs/` | 專案說明與網頁 |

### 許逸銘：mDeBERTa 模型訓練與超參數

| 檔案 | 內容 |
|---|---|
| `models/hf_cross_encoder.py` | 改為以 FP32 載入模型權重（`.float()`） |
| `configs/mdeberta_t1.yaml`、`configs/mdeberta.yaml` | 只用 T1 訓練 vs T1–4 合併；lr {1e-5, 2e-5, 3e-5} × epoch {3, 5} 網格搜尋，把預設 lr 改為 3e-5（5 ep） |
| `notebooks/許逸銘/colab_train.ipynb` | Colab GPU 訓練 notebook（clone repo → 下載資料 → `train.py`） |
| `configs/xlmr_large.yaml` | XLM-R large，seed 42 |
| `results/runs/`（11 筆） | 網格搜尋、seed 42/43/44 三 seed 驗證、XLM-R large；語言標記三 seed 也是許逸銘跑的，但紀錄的 member 欄是 config 擁有者戴治心 |

### 林綖宣：一致性方法

| 檔案 | 內容 |
|---|---|
| `models/hf_cross_encoder.py` | 接入 `flip_augment` 參數（Flip 增強） |
| `configs/mdeberta_cons00.yaml`、`cons01`、`cons05`、`cons10`、`mdeberta_flip.yaml` | 一致性 loss λ ∈ {0, 0.1, 0.5, 1.0} 與 Flip 增強的消融實驗 |
| `notebooks/林綖宣/consistency_methods.md` | 四種一致性方法的說明與完整消融結果 |
| `notebooks/林綖宣/error_analysis.ipynb` | 錯誤分析：混淆矩陣、EQ↔NEG 錯誤、SoftCons 失敗案例 |
| `notebooks/林綖宣/order_invariance_debug.md` | 順序檢查沒通過的除錯紀錄 |
| `configs/llm_lora.yaml` | 用 LoRA 微調 Qwen3-1.7B（seed 42） |
| `results/thresholds/` | NEG 閾值在 holdout 上的搜尋結果 |
| `results/runs/`（18 筆） | λ × 對稱推論 on/off、Flip on/off、λ=0.1＋lr 3e-5 三個 seed（其中 seed 44 由許逸銘代跑）；語言標記集成、NEG 閾值與 LoRA |

### 戴治心：多語言

| 檔案 | 內容 |
|---|---|
| `configs/mdeberta_multi_lang.yaml` | T1–4 合併訓練＋語言標記 `[en]/[es]/[eu]`（使用 `hf_cross_encoder.py` 的 `add_lang_tags` 參數） |
| `notebooks/戴治心/colab_train_t2_t3.ipynb` | T2（西文）、T3（巴斯克文）單語訓練的 Colab notebook |
| `notebooks/戴治心/t4_by_lang.ipynb`、`t4_by_lang.png` | T4 依六個語言方向拆解 wF1 |
| `notebooks/戴治心/CP2_資料前處理與多語設定.md`、`CP2_多語實驗結果.md` | 前處理、多語設定與實驗結果說明 |
| `notebooks/戴治心/CP3_T4_三種子結果.md`、`t4_final.csv`、`final_report.md` | T4 六個方向的三 seed 結果，以及和 XLM-R 的比較 |
| `notebooks/戴治心/translation_gate.py`、`translation_gate.csv` | 用 NLLB-200 檢查翻成英文後兩個片語是否還有差別 |
| `configs/translate_en.yaml`、`notebooks/戴治心/translate_en_results.md` | 翻成英文再微調 DeBERTa-v3，三個 seed 的設定與結果 |
| `configs/mdeberta_multi_xlmr.yaml` | XLM-R base，合併訓練＋語言標記 |
| `results/runs/`（13 筆） | T2、T3 單語訓練，合併＋語言標記（seed 42），XLM-R base，許逸銘代跑的語言標記三 seed，以及英譯三個 seed 和補存權重的重跑 |

### 王緯宸：架構比較與 Ensemble

| 檔案 | 內容 |
|---|---|
| `models/majority.py`、`configs/majority*.yaml` | Majority baseline |
| `models/features_gbdt.py`、`configs/gbdt_surface*.yaml` | 11 個表面特徵＋GBDT |
| `models/llm_prompt.py`、`configs/llm_prompt_zero.yaml`、`llm_prompt_few.yaml` | Qwen2.5-0.5B zero/few-shot（decoder-only，不微調） |
| `models/hf_seq2seq.py`、`configs/hf_seq2seq_*.yaml` | FLAN-T5 / mT5 微調（encoder-decoder），含 mT5 lr 過大退化的修正 |
| `configs/hf_cross_encoder_wang_ensemble.yaml` | mDeBERTa FP32 本機重跑，供 ensemble 使用 |
| `notebooks/王緯宸/architecture_comparison.ipynb` | encoder / decoder / encoder-decoder 三類架構比較表與圖 |
| `notebooks/王緯宸/run_seq2seq_full.py`、`run_low_memory.ps1`、`check_resume.py` | 低記憶體批次執行、可中斷續跑，並驗證續跑不改變結果 |
| `notebooks/王緯宸/diagnose_mt5.py`、`mt5_diagnostics.json` | mT5 全猜一類的原因診斷 |
| `notebooks/王緯宸/run_flan_encoder_ensemble.py` | 檢查輸入後呼叫 `scripts/ensemble.py` 做 mDeBERTa＋FLAN-T5 集成 |
| `notebooks/王緯宸/check_saved_seq2seq.py`、`validate_deliverables.py`、`summarize.py` | 驗證權重與紀錄一致、彙整結果 |
| `notebooks/王緯宸/environment.txt`、`data_sha256.json`、`final_experiment_manifest.json` | 執行環境、資料雜湊、實驗清單（可重現性） |
| `results/runs/`（55 筆） | 三 seed 架構比較、各種集成（含 E1、E2）、重訓的 seed 42/44 |

## 3. 怎麼執行

```bash
pip install -r requirements.txt
python scripts/download_data.py                                   # 官方 train/dev → data/
python scripts/train.py --config configs/baseline_tfidf_lr.yaml   # CPU 約 1 分鐘，T1 wF1 0.522
python scripts/train.py --config configs/mdeberta.yaml --set model.params.lr=3e-5   # 主模型，需 GPU
python scripts/check_model.py --config configs/<config>.yaml       # 介面與規則檢查
python scripts/make_submission.py --runs outputs/<run_id> --out outputs/submission.zip
python scripts/predict.py --run outputs/<run_id> --split test        # 用存好的權重預測 test → submission.zip
python scripts/summary.py                                           # 多 seed 平均總表 → results/SUMMARY.md
```

- 任一 `configs/*.yaml` 都能用同一支 `train.py` 重現；每個 run 的完整設定存在 `results/runs/<run_id>.json` 的 `config_full`。
- Transformer 類（mDeBERTa、FLAN-T5、mT5、Qwen）需要 GPU 與 HuggingFace 下載權重；Colab 版本見 `notebooks/許逸銘/colab_train.ipynb`。
- `data/`、`outputs/`、模型權重、CodaBench zip 不放 repo（`.gitignore`）。權重放在團隊 Google Drive `G5-DiCo/weights/<run_id>/`，可依 run_id 對回 `results/runs/`。

主要結果見 [README](../README.md#結果)，各系統完整分數見 [`results/SUMMARY.md`](../results/SUMMARY.md)。
