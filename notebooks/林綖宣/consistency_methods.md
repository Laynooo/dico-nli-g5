# Directional Consistency Methods

- **Member:** 林綖宣
- **Branch:** `lin/work`
- **Project:** G5 DiCo-NLI
- **Model:** mDeBERTa-v3-base
- **Stage:** Checkpoint 3
- **Updated:** 2026-12-14

## 1. Overview

本研究旨在改善 DiCo-NLI 模型的語意分類能力與方向一致性，
以 mDeBERTa-v3-base cross-encoder 作為基礎模型，
探討以下三種方法：

1. Flip Augmentation（反向資料增強）
2. Consistency Loss（一致性損失）
3. Symmetric Inference（對稱推論）

三種方法分別應用於資料前處理、模型訓練及推論階段，
並透過消融實驗分析其對 Weighted F1、SoftCons
及 HardCons 的影響。

## 2. Label Reversal Rules

DiCo-NLI 包含四種語意關係：

| Index | Label | Abbreviation | Reverse Label |
|---:|---|---|---|
| 0 | EQUIVALENCE | EQ | EQ |
| 1 | FORWARD_ENTAILMENT | FE | BE |
| 2 | BACKWARD_ENTAILMENT | BE | FE |
| 3 | NEGATIVE_OTHER | NEG | NEG |

定義標籤反轉函數 $R$：

$$
R(EQ)=EQ
$$

$$
R(FE)=BE
$$

$$
R(BE)=FE
$$

$$
R(NEG)=NEG
$$

對於模型輸出的四類機率向量：

$$
p=[p_{EQ},p_{FE},p_{BE},p_{NEG}]
$$

反轉操作為：

$$
R(p)=[p_{EQ},p_{BE},p_{FE},p_{NEG}]
$$

專案使用的反轉索引為：

```python
REVERSE_PERM = [0, 2, 1, 3]
```

實際程式統一使用 `dico/labels.py` 中的標籤定義，
不另外建立不同的標籤順序。

## 3. Flip Augmentation

### 3.1 Method

Flip Augmentation 是一種訓練資料增強方法。

對每一筆原始訓練資料：

$$
(a,b,y)
$$

建立反向資料：

$$
(b,a,R(y))
$$

例如：

| Text 1 | Text 2 | Label |
|---|---|---|
| A red car | A car | FE |
| A car | A red car | BE |

透過交換兩個片語及其標籤，
使模型在訓練時學習正反方向的語意關係。

### 3.2 Implementation

實作位置：

- `dico/augment.py`
- `models/hf_cross_encoder.py`

核心實作：

```python
rev = df.copy()

rev["text1"], rev["text2"] = (
    df["text2"].values,
    df["text1"].values
)

rev["text1_lang"], rev["text2_lang"] = (
    df["text2_lang"].values,
    df["text1_lang"].values
)

rev["label"] = df["label"].map(REVERSE).values

out = pd.concat([df, rev], ignore_index=True)
```

模型透過 `flip_augment` 參數控制是否啟用：

```python
if p["flip_augment"]:
    train_df = flip_augment(train_df)
```

### 3.3 Duplicate Removal

由於官方訓練資料已包含部分正反方向樣本，
直接加入反向資料可能造成重複。

因此預設使用 `dedup=True`，
依照以下欄位移除完全相同的資料：

- text1
- text2
- text1_lang
- text2_lang
- label

此方法僅使用於訓練資料，不修改 Dev 或 Test 資料。

由於包含去重機制，增強後的資料數量不一定是原本的兩倍，
實際增強前後樣本數尚待進一步統計。

## 4. Consistency Loss

### 4.1 Method

一般分類模型使用 Cross-Entropy Loss，
使模型預測結果接近正確標籤。

令原始方向的模型輸出為：

$$
z=f_{\theta}(a,b)
$$

反向輸入經標籤反轉對齊後的輸出為：

$$
z'=R(f_{\theta}(b,a))
$$

兩個方向的機率分布分別為：

$$
p=\operatorname{softmax}(z)
$$

$$
q=\operatorname{softmax}(z')
$$

### 4.2 Cross-Entropy Loss

原始方向分類損失：

$$
L_{original}=CE(z,y)
$$

反向方向分類損失：

$$
L_{reverse}=CE(z',y)
$$

反向 logits 已經透過標籤反轉操作對齊，
因此可以直接與原始標籤 $y$ 計算 Cross-Entropy。

### 4.3 Symmetric KL Divergence

為了讓兩個方向的預測機率分布接近，
使用對稱 KL Divergence：

$$
L_{cons}
=
\frac{1}{2}
\left[
D_{KL}(p\parallel q)
+
D_{KL}(q\parallel p)
\right]
$$

其中 KL Divergence 定義為：

$$
D_{KL}(p\parallel q)
=
\sum_{i=1}^{4}p_i\log\frac{p_i}{q_i}
$$

對稱 KL 同時考慮兩個方向的分布差異。

### 4.4 Total Loss

根據目前 `hf_cross_encoder.py` 的實際實作，
當 consistency_weight 大於 0 時，完整損失函數為：

$$
L_{total}
=
L_{original}
+
L_{reverse}
+
\lambda L_{cons}
$$

其中 $\lambda$ 為一致性損失權重。

本研究測試：

$$
\lambda\in\{0,0.1,0.5,1.0\}
$$

不同權重的實際訓練方式：

| Lambda | Original CE | Reverse CE | Symmetric KL |
|---:|:---:|:---:|:---:|
| 0.0 | Yes | No | No |
| 0.1 | Yes | Yes | Yes |
| 0.5 | Yes | Yes | Yes |
| 1.0 | Yes | Yes | Yes |

### 4.5 Implementation

實作位置：`models/hf_cross_encoder.py`

```python
logits = self._logits(batch)

loss = F.cross_entropy(logits, y)

if p["consistency_weight"] > 0:

    logits_rev = self._logits(
        swap_inputs(batch)
    )[:, perm]

    loss = loss + F.cross_entropy(logits_rev, y)

    lp = F.log_softmax(logits, -1)
    lq = F.log_softmax(logits_rev, -1)

    cons = 0.5 * (
        F.kl_div(
            lp, lq,
            log_target=True,
            reduction="batchmean"
        )
        +
        F.kl_div(
            lq, lp,
            log_target=True,
            reduction="batchmean"
        )
    )

    loss = loss + p["consistency_weight"] * cons
```

需要注意，目前 lambda = 0 與 lambda > 0
除了 KL 權重不同，也同時存在反向 Cross-Entropy 的差異。

因此，目前 Baseline 與 Consistency Loss 模型間的效能差異，
不能完全歸因於 KL Divergence。

若要獨立衡量 KL Divergence 的貢獻，
未來應增加僅使用 Original CE + Reverse CE、
不加入 KL Divergence 的對照實驗。

## 5. Symmetric Inference

### 5.1 Method

Symmetric Inference 在推論時，
分別計算同一筆輸入的原始方向及反向方向機率。

令：

$$
p=P_{\theta}(a,b)
$$

$$
q=P_{\theta}(b,a)
$$

將反向機率進行標籤對齊後平均：

$$
P_{sym}(a,b)
=
\frac{P_{\theta}(a,b)+R(P_{\theta}(b,a))}{2}
$$

最後選擇機率最高的類別：

$$
\hat{y}
=
\operatorname{argmax}_{i}P_{sym,i}(a,b)
$$

### 5.2 Example

假設原始方向的預測機率為：

| Direction | EQ | FE | BE | NEG |
|---|---:|---:|---:|---:|
| Original | 0.10 | 0.70 | 0.10 | 0.10 |
| Reversed | 0.10 | 0.20 | 0.60 | 0.10 |
| Reversed after alignment | 0.10 | 0.60 | 0.20 | 0.10 |
| Symmetric average | 0.10 | 0.65 | 0.15 | 0.10 |

最終預測標籤為 FE。

以上為原理示範，並非實際 Dev 資料的預測結果。

### 5.3 Implementation

實作位置：`dico/inference.py`

```python
p = model.predict_proba(X)

if symmetric:

    p_rev = model.predict_proba(
        swap_inputs(X)
    )[:, REVERSE_PERM]

    p = (p + p_rev) / 2

return p
```

此方法不修改模型權重，
因此可以對已訓練完成的模型啟用或停用。

但每筆輸入需要計算兩個方向的預測，
因此會增加推論運算量。

## 6. Competition Rules

### 6.1 Independent Input

三種方法皆以單筆資料本身的文字為基礎：

- text1
- text2
- text1_lang
- text2_lang

訓練時另外使用官方 train label 作為監督目標。

不將以下欄位作為模型輸入：

- instance_id
- pair_id
- reverse_pair_id
- 資料列順序
- 其他 Track 的對應資料

### 6.2 Difference from Mirrored Post-processing

| Method | Input | Operation |
|---|---|---|
| Symmetric Inference | 同一筆的兩個片語 | 分別計算兩個輸入方向後平均 |
| Mirrored Post-processing | 資料集中的不同資料列 | 將其中一筆的預測複製或反轉至另一筆 |

本研究的對稱推論不會搜尋資料集中的反向資料列，
也不會直接複製其他資料列的預測結果。

然而，依照團隊規範，
Symmetric Inference 仍需要在報告中揭露，
並由組長於正式競賽提交前向主辦方確認是否允許。

因此，本文不將其描述為已獲主辦方正式核准的方法。

### 6.3 Error Analysis

pair_id 與 reverse_pair_id 僅用於模型完成預測後的
方向一致性評估及錯誤分析，不會回饋至模型的預測流程。

## 7. Experimental Settings

### 7.1 Model Configuration

| Parameter | Value |
|---|---|
| Pretrained Model | microsoft/mdeberta-v3-base |
| Architecture | Transformer Cross-Encoder |
| Number of Labels | 4 |
| Training Tracks | 1, 2, 3, 4 |
| Evaluation Tracks | 1, 2, 3, 4 |
| Training Samples before augmentation | 27,378 |
| Dev Samples | 5,940 |
| Optimizer | AdamW |
| Learning Rate | 2e-5 / 3e-5 |
| Epochs | 5 |
| Training Batch Size | 32 |
| Maximum Token Length | 64 |
| Warmup Ratio | 0.1 |
| Weight Decay | 0.01 |
| Gradient Clipping | 1.0 |
| Mixed Precision | FP16 |
| Seed | 42 |
| Language Tags | Disabled |
| Best Epoch Selection | Dev Weighted F1 |

### 7.2 Hardware Environment

| Environment | GPU | Evaluation Batch Size |
|---|---|---:|
| Google Colab | NVIDIA Tesla T4 | 128 |
| Local Computer | NVIDIA RTX 4060 Laptop GPU | 1 |

本機使用 Evaluation Batch Size = 1，
以通過資料列順序不變性的模型介面檢查設定。

不同硬體及批次設定可能影響運算時間及數值精度。

### 7.3 Evaluation Metrics

本研究使用團隊 `dico/metrics.py` 的評估函式。

- Weighted F1：依四種類別的樣本數加權計算 F1。
- SoftCons：可逆配對的預測標籤符合反轉規則的比例，
  預測 NEG 不計為成功。
- HardCons：可逆配對中，兩個方向皆預測正確的比例。

整體消融實驗表採四個 Track 的等權重算術平均，
並非官方合併評分。

## 8. Ablation Study

### 8.1 Overall Results

以下為十一組 Seed 42 探索性實驗的 Dev 結果。

| Method | Lambda | LR | Flip | Symmetric | wF1 | SoftCons | HardCons |
|---|---:|---:|:---:|:---:|---:|---:|---:|
| Baseline OFF | 0.0 | 2e-5 | No | No | 0.7621 | 0.8493 | 0.7697 |
| Baseline ON | 0.0 | 2e-5 | No | Yes | 0.7624 | 0.8894 | 0.7926 |
| Cons 0.1 OFF | 0.1 | 2e-5 | No | No | 0.7691 | 0.8589 | 0.7830 |
| Cons 0.1 ON | 0.1 | 2e-5 | No | Yes | 0.7670 | **0.8973** | **0.8066** |
| Cons 0.5 OFF | 0.5 | 2e-5 | No | No | 0.7671 | 0.8237 | 0.7600 |
| Cons 0.5 ON | 0.5 | 2e-5 | No | Yes | 0.7719 | 0.8663 | 0.7874 |
| Cons 1.0 OFF | 1.0 | 2e-5 | No | No | 0.7691 | 0.8364 | 0.7702 |
| Cons 1.0 ON | 1.0 | 2e-5 | No | Yes | 0.7697 | 0.8622 | 0.7875 |
| Flip OFF | 0.0 | 2e-5 | Yes | No | 0.7714 | 0.8115 | 0.7505 |
| Flip ON | 0.0 | 2e-5 | Yes | Yes | 0.7745 | 0.8464 | 0.7739 |
| Cons 0.1 LR3e-5 ON | 0.1 | 3e-5 | No | Yes | **0.7762** | 0.8780 | 0.8018 |

### 8.2 Effect of Symmetric Inference

以下數值為 Symmetric ON 減去 Symmetric OFF，
單位為百分點（percentage points）。

| Method | wF1 | SoftCons | HardCons |
|---|---:|---:|---:|
| Baseline | +0.02 | +4.02 | +2.29 |
| Lambda 0.1 | -0.21 | +3.83 | +2.36 |
| Lambda 0.5 | +0.48 | +4.26 | +2.75 |
| Lambda 1.0 | +0.06 | +2.58 | +1.73 |
| Flip | +0.31 | +3.49 | +2.35 |
| Average | +0.13 | +3.64 | +2.30 |

五組成對實驗啟用對稱推論後，
SoftCons 與 HardCons 均有所提升。

其中 Lambda 0.5 的一致性改善幅度最大，
但其最終一致性分數並非最高。

### 8.3 Effect of Consistency Weight

在 Learning Rate = 2e-5 的實驗中：

- Lambda 0.1 ON 取得最高 SoftCons：0.8973。
- Lambda 0.1 ON 取得最高 HardCons：0.8066。
- Lambda 0.5 ON 在權重比較中取得最高 wF1：0.7719。

結果顯示增加一致性權重不一定能進一步改善一致性。

然而，不同權重的部分實驗使用不同硬體及推論批次設定，
因此目前結果屬探索性觀察。

### 8.4 Effect of Flip Augmentation

Flip Augmentation 搭配 Symmetric Inference 的結果：

- wF1：0.7745
- SoftCons：0.8464
- HardCons：0.7739

相較於 Baseline ON，Flip ON 的分類效能較高，
但 SoftCons 與 HardCons 較低。

這代表反向資料增強在本次實驗中，
未能同時取得最佳分類效能與方向一致性。

### 8.5 Learning Rate Adjustment

額外測試 Lambda 0.1、Learning Rate = 3e-5，
並啟用 Symmetric Inference。

Run ID：

`20261214-141121_mdeberta_cons01_020d`

| Track | wF1 | SoftCons | HardCons |
|---|---:|---:|---:|
| Track 1 | 0.8116 | 0.8953 | 0.8448 |
| Track 2 | 0.7824 | 0.8773 | 0.8051 |
| Track 3 | 0.7545 | 0.8664 | 0.7762 |
| Track 4 | 0.7565 | 0.8730 | 0.7810 |
| Average | 0.7762 | 0.8780 | 0.8018 |

此模型取得目前十一組實驗中最高的四軌平均 wF1，
因此選為主要錯誤分析對象。

## 9. Classification Error Analysis

### 9.1 Overall Errors

主要分析模型：

`20261214-141121_mdeberta_cons01_020d`

| Track | Samples | Correct | Errors |
|---|---:|---:|---:|
| Track 1 | 660 | 533 | 127 |
| Track 2 | 660 | 512 | 148 |
| Track 3 | 660 | 493 | 167 |
| Track 4 | 3960 | 2970 | 990 |
| Total | 5940 | 4508 | 1432 |

使用團隊評估函式重新計算四軌指標後，
20 項評估數值均與原始實驗 JSON 一致。

### 9.2 EQ / NEG Confusion

| Track | EQ to NEG | NEG to EQ | Total |
|---|---:|---:|---:|
| Track 1 | 24 | 14 | 38 |
| Track 2 | 30 | 12 | 42 |
| Track 3 | 32 | 14 | 46 |
| Track 4 | 180 | 82 | 262 |
| Total | 266 | 122 | 388 |

EQ / NEG 混淆共 388 筆，
占全部 1,432 筆分類錯誤的 27.09%。

相較之下，FE / BE 直接混淆共 30 筆，
占全部分類錯誤的 2.09%。

### 9.3 Class Recall

| Track | EQ | FE | BE | NEG |
|---|---:|---:|---:|---:|
| Track 1 | 81.6% | 85.8% | 85.8% | 61.3% |
| Track 2 | 78.2% | 81.6% | 81.6% | 62.3% |
| Track 3 | 73.6% | 79.5% | 79.5% | 59.4% |
| Track 4 | 75.3% | 79.4% | 79.4% | 58.8% |

NEG 在四個 Track 中皆具有最低的召回率，
顯示模型對其他語意關係的辨識仍存在改善空間。

### 9.4 Representative Error Cases

Error Analysis Notebook 已擷取：

- EQ to NEG：5 筆高信心錯誤案例。
- NEG to EQ：5 筆高信心錯誤案例。
- SoftCons Failure：10 組高信心錯誤配對。

主要觀察方向包括：

1. 同義詞及慣用語辨識。
2. 語意範圍與上下文差異。
3. 跨語言語意對應。
4. 模型高信心錯誤。

部分錯誤案例的最大預測機率超過 99.99%，
但模型仍預測錯誤。

此現象值得進一步進行機率校準分析，
不能僅依高信心案例認定模型已存在整體校準問題。

完整原始片語及個別案例保留於本機分析成果，
避免未經確認即公開官方資料內容。

## 10. Directional Consistency Analysis

### 10.1 Reversible Pair Results

| Track | Pairs | Soft Success | Hard Success | Soft Failure |
|---|---:|---:|---:|---:|
| Track 1 | 277 | 248 | 234 | 29 |
| Track 2 | 277 | 243 | 223 | 34 |
| Track 3 | 277 | 240 | 215 | 37 |
| Track 4 | 1662 | 1451 | 1298 | 211 |
| Total | 2493 | 2182 | 1970 | 311 |

### 10.2 SoftCons Failure Types

| Failure Type | Count |
|---|---:|
| Both NEG | 311 |
| One NEG | 0 |
| Same Entailment Direction | 0 |
| Other Direction Mismatch | 0 |
| Total | 311 |

所有 311 組 SoftCons 失敗配對，
皆為正反方向同時預測為 NEG。

未發現其他違反標籤反轉規則的情況。

### 10.3 Reverse Alignment Rate

本研究額外定義標籤反轉一致率：

$$
ReverseAlignment
=
\frac{1}{N}
\sum_{i=1}^{N}
\mathbb{1}
[
\hat{y}_{rev,i}=R(\hat{y}_i)
]
$$

此指標包含 NEG / NEG 的情況。

| Indicator | Result |
|---|---:|
| Reversible Pairs | 2493 |
| Reverse Aligned | 2493 |
| Reverse Mismatch | 0 |
| Reverse Alignment Rate | 100.00% |

需要注意，Reverse Alignment Rate
不是官方 SoftCons 評估指標。

官方 SoftCons 不接受 NEG 作為可逆預測關係，
因此即使兩個方向皆預測為 NEG，
仍然會被判定為失敗。

### 10.4 Pair Outcomes

| Outcome | Count | Ratio |
|---|---:|---:|
| Consistent and Correct | 1970 | 79.02% |
| Consistent but Incorrect | 212 | 8.50% |
| Both NEG | 311 | 12.47% |

此結果顯示，即使方向一致，
也不代表模型的語意分類一定正確。

### 10.5 Failure Rates by Gold Type

| Gold Type | Total Pairs | Failures | Failure Rate |
|---|---:|---:|---:|
| Entailment | 1710 | 178 | 10.41% |
| Equivalence | 783 | 133 | 16.99% |

Equivalence 配對的 SoftCons 失敗率
高於 Entailment 配對 6.58 個百分點。

由於全部失敗案例均為 Both NEG，
此結果表示目前模型較容易將語意等價配對
在兩個方向都誤判為 NEG。

### 10.6 Aggregation Methods

| Aggregation | SoftCons | HardCons |
|---|---:|---:|
| Equal-weight Track Average | 87.80% | 80.18% |
| Pooled Reversible Pairs | 87.53% | 79.02% |

消融實驗採四軌等權重平均，
錯誤分析則另外提供四軌配對加總的比例。

由於 Track 4 的樣本數較多，
兩種統計方式的結果不完全相同。

## 11. Reproducibility

### 11.1 Experiment Configuration Files

- `configs/mdeberta.yaml`
- `configs/mdeberta_cons00.yaml`
- `configs/mdeberta_cons01.yaml`
- `configs/mdeberta_cons05.yaml`
- `configs/mdeberta_cons10.yaml`
- `configs/mdeberta_flip.yaml`

### 11.2 Experiment Run IDs

| Method | Run ID |
|---|---|
| Baseline OFF | 20261212-083221_mdeberta_1201 |
| Baseline ON | 20261212-091002_mdeberta_535f |
| Cons 0.1 OFF | 20261212-094507_mdeberta_cons01_c950 |
| Cons 0.1 ON | 20261212-104033_mdeberta_cons01_d86f |
| Cons 0.5 OFF | 20261213-001502_mdeberta_cons05_094e |
| Cons 0.5 ON | 20261213-095126_mdeberta_cons05_c989 |
| Cons 1.0 OFF | 20261213-130336_mdeberta_cons10_691c |
| Cons 1.0 ON | 20261214-004533_mdeberta_cons10_e5d8 |
| Flip OFF | 20261214-084011_mdeberta_flip_24a2 |
| Flip ON | 20261214-111015_mdeberta_flip_3f56 |
| Cons 0.1 LR3e-5 ON | 20261214-141121_mdeberta_cons01_020d |

所有實驗評估紀錄皆保存於：

`results/runs/<run_id>.json`

### 11.3 Training Commands

Baseline OFF：

```bash
python scripts/train.py --config configs/mdeberta.yaml --set model.params.lr=0.00002 --set inference.symmetric=false --set seed=42 --note "lin: sym off"
```

Baseline ON：

```bash
python scripts/train.py --config configs/mdeberta.yaml --set model.params.lr=0.00002 --set inference.symmetric=true --set seed=42 --note "lin: sym on"
```
注意：最新 main 分支已將 mdeberta.yaml 的預設 Learning Rate
調整為 3e-5。為了重現本研究原始 Baseline 實驗，
上述指令明確指定 Learning Rate = 2e-5。


Consistency Loss：

```bash
python scripts/train.py --config configs/mdeberta_cons01.yaml --set inference.symmetric=true --set seed=42
```

將 config 替換為 `mdeberta_cons05.yaml` 或
`mdeberta_cons10.yaml`，即可測試其他一致性權重。

本機實驗另外設定：

```text
--set model.params.eval_batch_size=1
```

Flip Augmentation：

```bash
python scripts/train.py --config configs/mdeberta_flip.yaml --set model.params.eval_batch_size=1 --set inference.symmetric=true
```

Learning Rate = 3e-5：

```bash
python scripts/train.py --config configs/mdeberta_cons01.yaml --set model.params.lr=0.00003 --set model.params.eval_batch_size=1 --set inference.symmetric=true --set save_model=true
```

Learning Rate 使用十進位小數，
避免目前設定解析流程將科學記號誤判為字串。

### 11.4 Error Analysis Notebook

Notebook 路徑：

`notebooks/林綖宣/error_analysis.ipynb`

完整執行 Notebook 需要：

- 十一組實驗 JSON。
- 官方 Dev Reference CSV。
- 主要分析模型的 Prediction CSV。
- 主要分析模型的 Probability CSV。
- Pandas、NumPy、Matplotlib、Seaborn 等必要套件。

Notebook 不需要重新訓練模型。

### 11.5 Analysis Outputs

本機分析成果位於：

`outputs/lin_error_analysis/`

包含：

- 8 PNG figures
- 12 CSV analysis tables

依照團隊 Git 規範，outputs、資料集、模型權重、
完整 Notebook 執行輸出不提交至 Git。

## 12. Limitations

1. 目前十一組實驗均使用 Seed 42，
   尚未進行 Seed 43、44 的重複實驗。

2. 本文結果為 Checkpoint 3 的探索性結果，
   最終報告須依團隊規範提供三 Seed 平均值與標準差。

3. 部分實驗使用 Colab T4，
   其他實驗使用 RTX 4060 Laptop GPU。

4. 不同環境的 Evaluation Batch Size 不一致。

5. 目前 Consistency Loss 同時引入 Reverse CE
   與 Symmetric KL，尚未獨立衡量 KL 的貢獻。

6. Learning Rate = 3e-5 尚無相同設定的 Symmetric OFF 對照。

7. 詳細錯誤分析僅針對目前平均 wF1 最高的模型。

8. 高信心錯誤案例並非隨機抽樣，
   不代表全部錯誤案例的分布。

9. 四軌等權重平均並非官方合併評分。

10. 100% Reverse Alignment Rate 僅為目前分析模型
    在指定 Dev 配對上的結果，且不是官方 SoftCons 分數。

11. Symmetric Inference 的正式競賽適用性
    仍需向主辦方確認。

12. 目前尚未驗證模型在未見過的 Test 資料上的表現。

## 13. Conclusion

本研究完成十一組 mDeBERTa-v3-base 一致性方法實驗，
探討反向資料增強、一致性損失及對稱推論的影響。

主要研究發現如下：

1. 五組成對實驗啟用 Symmetric Inference 後，
   SoftCons 與 HardCons 均提升。

2. Lambda = 0.1 搭配 Symmetric Inference，
   在本次實驗中取得最佳一致性表現。

3. Lambda = 0.1、Learning Rate = 3e-5，
   搭配 Symmetric Inference 的模型取得最高平均 wF1。

4. EQ / NEG 混淆占全部分類錯誤的 27.09%。

5. 主要分析模型的 311 組 SoftCons 失敗案例
   全部為 Both NEG。

6. 主要分析模型在本次 Dev 的 2493 組可逆配對中，
   達到 100% 的標籤反轉一致率。

7. Equivalence 的 SoftCons 失敗率為 16.99%，
   高於 Entailment 的 10.41%。

上述結果顯示，方向一致性與分類正確性
是兩項需要同時考量的模型能力。

未來應改善 EQ / NEG 的語意辨識能力，
統一實驗環境、補足多 Seed 實驗，
並進一步確認一致性方法在正式 Test 資料中的效果。