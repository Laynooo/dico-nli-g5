# mDeBERTa Order Invariance Debugging Report

- Member：林綖宣
- Project：G5 DiCo-NLI
- Backbone：microsoft/mdeberta-v3-base
- Test Date：2026-12-14
- Related PR：#6
- Status：Preliminary investigation completed

## 1. 問題描述（Problem Description）

在執行 mDeBERTa 模型介面檢查時，發現五份正式模型設定檔均未通過 Order Invariance（資料列順序不變性）檢查。

Order Invariance 要求模型在資料列順序改變後，對於同一筆輸入資料仍應產生相同或在容許誤差範圍內的預測機率。

團隊使用 scripts/check_model.py 進行模型介面驗證。

發生錯誤的位置：

    assert np.allclose(P2, P[perm], atol=1e-3)

錯誤訊息：

    AssertionError: 打亂順序後預測改變：模型不可依賴資料列順序

此錯誤表示重新排列資料後，預測機率未符合 np.allclose 所設定的比較條件。

目前尚未確認預測機率差異的實際大小，以及是否造成最終分類標籤改變。

## 2. 正式模型設定檔測試結果

所有測試均使用 n=200。

| Configuration | Consistency Weight | Flip Augmentation | Result |
|---|---:|---|---|
| mdeberta_cons00.yaml | 0.0 | False | FAIL |
| mdeberta_cons01.yaml | 0.1 | False | FAIL |
| mdeberta_cons05.yaml | 0.5 | False | FAIL |
| mdeberta_cons10.yaml | 1.0 | False | FAIL |
| mdeberta_flip.yaml | 0.0 | True | FAIL |

上述五組模型均成功完成小規模訓練，但在 Order Invariance 檢查失敗。

由於未啟用 Consistency Loss 的 Baseline 也發生相同問題，因此目前不能將問題直接歸因於 Consistency Loss 或 Flip Augmentation。

## 3. 除錯實驗設計（Debugging Experiments）

使用 mdeberta_cons01.yaml 作為代表性設定，測試不同浮點數精度及 Evaluation Batch Size 的影響。

### 3.1 共通實驗參數

| Parameter | Value |
|---|---|
| Backbone | mDeBERTa-v3-base |
| Learning Rate | 2e-5 |
| Seed | 42 |
| Epochs | 5 |
| Training Batch Size | 32 |
| Max Length | 64 |
| Consistency Weight | 0.1 |
| Flip Augmentation | False |
| Language Tags | False |
| Symmetric Inference | False |
| Sample Setting | n=200 |

### 3.2 除錯實驗組別

| Test | FP16 | Eval Batch Size | Purpose |
|---|---|---:|---|
| A | True | 128 | 原始設定 |
| B | True | 1 | 測試單筆推論 |
| C | False | 128 | 測試關閉混合精度 |

Test B 保留原始 FP16 設定，只將 Evaluation Batch Size 調整為 1。

Test C 保留 Evaluation Batch Size 128，將 FP16 設定關閉。

## 4. 除錯實驗結果（Results）

| Test | FP16 | Eval Batch Size | Best Dev wF1 | Order Invariance |
|---|---|---:|---:|---|
| A | True | 128 | 0.5181 | FAIL |
| B | True | 1 | 0.5120 | PASS |
| C | False | 128 | 0.5895 | PASS |

### Test A

    AssertionError: 打亂順序後預測改變：
    模型不可依賴資料列順序

### Test B

    [OK] hf_cross_encoder 通過介面檢查（n=200）

### Test C

    [OK] hf_cross_encoder 通過介面檢查（n=200）

上述結果顯示：

1. FP16 搭配 Evaluation Batch Size 128 時，原始設定未通過檢查。
2. FP16 搭配單筆推論可以通過檢查。
3. 關閉 FP16 並維持 Evaluation Batch Size 128，也可以通過檢查。
4. Consistency Weight = 0.1 並不必然導致 Order Invariance 檢查失敗。
5. 三組實驗均使用 Learning Rate = 2e-5，因此目前沒有證據顯示 LR = 2e-5 是問題的直接原因。

本表的 Dev wF1 僅為小規模介面測試期間的最佳分數，不應與正式模型實驗結果直接比較。

## 5. 可能原因（Possible Causes）

目前初步懷疑問題與混合精度及批次推論的數值穩定性有關。

### 5.1 FP16 Mixed Precision

FP16 的浮點數表示精度低於 FP32，因此不同的批次組成或 GPU 運算方式可能產生數值差異。

### 5.2 Dynamic Padding

重新排列資料列後，每個 Batch 所包含的樣本可能改變。

若 Tokenizer 使用 Dynamic Padding，不同 Batch 的序列長度可能不同，使 GPU 運算使用不同的張量尺寸。

### 5.3 Batch Composition

當 Evaluation Batch Size 大於 1 時，同一筆資料可能因重新排序而與不同樣本組成 Batch。

理論上模型預測不應依賴其他樣本，但有限精度運算可能造成數值差異。

### 5.4 Preliminary Interpretation

目前的實驗結果支持混合精度、批次組成及數值穩定性可能是相關因素。

然而，尚未完全確認根本原因，也不能僅根據介面檢查失敗就認定模型實際使用了其他資料列的資訊。

## 6. 已驗證的替代設定（Workarounds）

### Option A：FP16 + Single-Sample Inference

    fp16: true
    eval_batch_size: 1

優點：

- 已通過小規模介面檢查。
- 保留原始 FP16 設定。
- 不需要修改共用模型架構。

限制：

- 推論速度可能較慢。
- 尚需驗證所有正式模型權重。

### Option B：FP32 + Batch Inference

    fp16: false
    eval_batch_size: 128

優點：

- 已通過小規模介面檢查。
- 可以保留批次推論。

限制：

- FP32 可能增加 GPU 記憶體使用量。
- 現有 fp16 參數也可能影響訓練精度。
- 不應直接取代先前正式實驗設定而不重新驗證結果。

### Potential Improvement

建議團隊後續評估是否將訓練精度與推論精度分開控制，例如：

    fp16: true
    eval_fp16: false
    eval_batch_size: 128

此設定僅為建議的延伸設計，尚未實作或驗證，不能直接視為現有程式支援的參數。

## 7. 可重現測試方式（Reproduction）

### Test A：Original Configuration

    python scripts/check_model.py --config configs/mdeberta_cons01.yaml --n 200

### Test B：FP16 + Eval Batch Size 1

複製 configs/mdeberta_cons01.yaml 建立測試設定檔。

於 model.params 新增：

    eval_batch_size: 1

保留：

    fp16: true

執行：

    python scripts/check_model.py --config configs/mdeberta_cons_test_b.yaml --n 200

### Test C：FP32 + Eval Batch Size 128

複製 configs/mdeberta_cons01.yaml 建立另一份測試設定檔。

修改 model.params：

    fp16: false
    eval_batch_size: 128

執行：

    python scripts/check_model.py --config configs/mdeberta_cons_test_c.yaml --n 200

Test B 與 Test C 的 YAML 為本機除錯設定檔。

本文件提供重現設定與指令，因此不需要修改原始正式 YAML。

## 8. 對既有實驗的影響（Impact）

目前已完成的正式消融實驗、模型權重及實驗 JSON 均予以保留。

部分正式實驗已使用 eval_batch_size=1 進行推論，包括：

- Flip Augmentation + Symmetric Inference，Seed 42
- Consistency Weight 0.1 + LR 3e-5 + Symmetric Inference，Seed 42
- Consistency Weight 0.1 + LR 3e-5 + Symmetric Inference，Seed 43

上述設定與 Test B 的除錯方向一致。

但正式模型訓練成功不代表該模型權重已通過 Order Invariance 檢查。

目前沒有足夠證據認定所有既有實驗結果均受到重大影響，因此暫不重新訓練全部模型。

## 9. 後續驗證建議（Future Validation）

建議使用同一組已訓練完成的模型權重，分別比較：

- FP16 + Eval Batch Size 128
- FP16 + Eval Batch Size 1
- FP32 + Eval Batch Size 128
- FP32 + Eval Batch Size 1

並記錄以下指標：

| Metric | Purpose |
|---|---|
| Maximum Absolute Difference | 最大預測機率差異 |
| Mean Absolute Difference | 平均預測機率差異 |
| Label Change Count | 預測標籤改變數量 |
| Label Change Rate | 預測標籤改變比例 |

建議額外檢查：

- Dynamic Padding 與 Fixed-Length Padding 的影響。
- 不同推論批次大小的數值穩定性。
- 是否需要分別控制訓練及推論精度。
- 正式模型權重的 Order Invariance。
- 不同推論設定是否影響正式評估結果。

在根本原因確認前，不建議直接放寬 check_model.py 的誤差容許標準。

## 10. 研究限制（Limitations）

1. Test A、B、C 分別重新訓練小規模模型，並非使用完全相同的模型權重。
2. 尚未取得實際預測機率差異的最大值及平均值。
3. 尚未確認資料重新排序後是否造成分類標籤改變。
4. Dynamic Padding 的影響尚未獨立驗證。
5. 五份正式設定檔尚未全部以替代設定重新進行介面檢查。
6. 小規模除錯實驗結果不代表所有正式模型均能通過檢查。

## 11. 結論（Conclusion）

五份正式 mDeBERTa 設定檔均未通過原始 Order Invariance 檢查。

透過除錯實驗，目前已找到兩種可通過小規模介面檢查的替代設定：

- FP16 + Eval Batch Size 1
- FP32 + Eval Batch Size 128

初步結果支持問題可能與混合精度及批次推論的數值穩定性有關，而非 Consistency Loss 或 Flip Augmentation 所獨有的問題。

目前保留原始正式模型設定、實驗結果及測試標準，不修改共用模型程式。

後續建議由團隊共同確認推論設定，並使用相同模型權重進一步驗證根本原因。