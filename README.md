# DiCo-NLI：片語層級自然語言推論的方向一致性

深度學習期末專題，第 5 組。參加 [SemEval-2027 Task 2 DiCo-NLI](https://inigolopezgazpio.net/SemEval-2027-Task-2-DiCo-NLI/)（[CodaBench 18038](https://www.codabench.org/competitions/18038/)）的程式碼、設定檔和實驗紀錄。

[任務](#任務) · [方法](#方法) · [結果](#結果) · [重現實驗](#重現實驗) · [組員分工](#組員分工) · [參考資源](#參考資源)

## 任務

給兩個片語 `text1` 和 `text2`，判斷它們的關係。把兩個片語對調之後，答案也要跟著改成對應的類別。

| 類別 | 意思 | 例子（text1 / text2） | 對調後 |
|---|---|---|---|
| `EQUIVALENCE`（EQ） | 意思相同 | for the Philippine nation / to Philippines | EQ |
| `FORWARD_ENTAILMENT`（FE） | text1 可以推出 text2 | ballistic missiles / missiles | BE |
| `BACKWARD_ENTAILMENT`（BE） | text2 可以推出 text1 | missiles / ballistic missiles | FE |
| `NEGATIVE_OTHER`（NEG） | 其他關係 | in southern Iraq / in northern Iraq | 不計入一致性 |

共有四個 track：T1 英文、T2 西班牙文、T3 巴斯克文、T4 跨語言（六個方向）。官方用三個分數評分：

- **wF1**：四類的加權 F1
- **SoftCons**：正反兩個方向的預測能互相對應的比例，不管有沒有答對
- **HardCons**：正反兩個方向都答對的比例

![T1 訓練資料的類別分布與字數關係](docs/assets/data.png)

## 方法

主要模型是 [mDeBERTa-v3-base](https://huggingface.co/microsoft/mdeberta-v3-base) cross-encoder。兩個片語接成一個序列輸入，輸出四類機率，用四個 track 的訓練資料（27,378 筆）一起微調。

![mDeBERTa cross-encoder 架構](docs/assets/model.png)

在這個模型上試了幾種做法：

- **語言標記**：在片語前面加 `[en]`、`[es]`、`[eu]`
- **一致性損失**：同一筆資料正反各跑一次，要求兩次的機率分布互相對應，比重是 λ
- **對稱推論**：推論時正反各算一次再平均。官方沒有說明是否允許，所以分數分開列
- **英譯**：先用 [NLLB-200](https://huggingface.co/facebook/nllb-200-distilled-1.3B) 把西班牙文和巴斯克文翻成英文，再微調英文的 [DeBERTa-v3-base-mnli-fever-anli](https://huggingface.co/MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli)
- **LoRA**：用 LoRA 微調 [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)
- **NEG 閾值**：壓低 NEG 的機率，閾值只從 train 切出的 holdout 選
- **集成**：把不同 seed、不同輸入方式的模型機率等權重平均，不用 dev 調權重。E1＋英譯的組合是看過各模型的 dev 分數後才決定的

![從資料到提交的流程](docs/assets/flow.png)

## 結果

官方 dev 的分數，四個 track 平均。沒有特別註明的都是單向推論。

| 系統 | wF1 | SoftCons | HardCons |
|---|---:|---:|---:|
| TF-IDF＋邏輯迴歸 | 0.526 | 0.796 | 0.550 |
| FLAN-T5-base | 0.687 | 0.790 | 0.687 |
| XLM-R large | 0.732 | 0.815 | 0.729 |
| Qwen3-1.7B＋LoRA（seed 42） | 0.767 | 0.806 | 0.752 |
| mDeBERTa-v3-base（三個 seed 平均） | 0.781 | 0.857 | 0.792 |
| 英譯＋DeBERTa-v3（三個 seed 平均） | 0.784 | 0.855 | 0.791 |
| λ=0.1＋對稱推論（三個 seed 平均） | 0.777 | **0.884** | 0.804 |
| 語言標記三個 seed 集成 | 0.790 | 0.872 | 0.805 |
| E1：無標記＋有標記，共 6 個模型 | 0.793 | 0.872 | 0.808 |
| E2：E1 再加 λ=0.1 的三個模型 | 0.793 | 0.869 | 0.807 |
| **E1＋英譯：E1 再加英譯的三個模型** | **0.808** | 0.873 | **0.821** |

E1＋英譯在各 track 的分數（wF1 / SoftCons / HardCons）：

| T1 英文 | T2 西班牙文 | T3 巴斯克文 | T4 跨語言 |
|---|---|---|---|
| .835 / .892 / .856 | .819 / .885 / .834 | .787 / .852 / .794 | .789 / .865 / .800 |

![各系統的平均 wF1](docs/assets/overall.png)

CodaBench 開發階段：E1＋英譯在 2026-12-25 上傳，官方 wF1 是 0.807522，當時排在第 46 名。更早的 mDeBERTa seed 43（2026-12-13 上傳）是 0.789 / 0.851 / 0.793。兩次都和本機算的一致。

### 主要發現

1. 換模型架構的影響比調參大。平均 wF1 從 TF-IDF 的 0.53 升到 mDeBERTa 的 0.78，同一個 mDeBERTa 調學習率和 epoch 的差距在 0.03 以內。
2. 只跑一個 seed 容易誤判。語言標記在 seed 42 看起來有進步，三個 seed 平均後沒有差別。
3. 對稱推論讓 SoftCons 穩定上升 0.03 到 0.04，wF1 幾乎不變。λ 以 0.1 最好，再加大反而變差。
4. 先翻成英文再判斷，T1 和 T4 上升 0.02 左右，T2 和 T3 反而下降，四個 track 平均和直接用 mDeBERTa 差不多。
5. 集成加入不同類型的模型比較有用。E1 再加同類的 mDeBERTa 幾乎沒有進步，改加英譯的模型，wF1 從 0.793 升到 0.808。
6. 模型很少把方向弄反，錯誤集中在 NEG。最好的組合在各 track 的 NEG F1 也只有 0.56 到 0.61。

<p>
  <img src="docs/assets/lambda.png" width="58%" alt="λ 與對稱推論對三個分數的影響">
  <img src="docs/assets/confusion.png" width="38%" alt="E1＋英譯的混淆矩陣">
</p>

更多結果：[多個 seed 的平均與標準差](results/SUMMARY.md)、[各 track 排行](results/LEADERBOARD.md)、[每次實驗的分數和完整設定](results/runs/)。

## 重現實驗

```bash
git clone https://github.com/Laynooo/dico-nli-g5.git && cd dico-nli-g5
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_data.py                           # 下載官方 train / dev

# 基準模型，CPU 約 1 分鐘
python scripts/train.py --config configs/baseline_tfidf_lr.yaml

# 主要模型，需要 GPU，一次約 8 到 15 分鐘
python scripts/train.py --config configs/mdeberta.yaml --set seed=42
```

每次訓練會在 `results/runs/` 留下一個 JSON，記錄分數和完整設定。Colab 版本見 [`notebooks/許逸銘/colab_train.ipynb`](notebooks/許逸銘/colab_train.ipynb)。官方資料和模型權重沒有放在 repo 裡。

```text
dico/        資料讀取、評分、對稱推論、實驗紀錄
models/      各種模型，一個方法一個檔案
configs/     實驗設定，一個實驗一個 YAML
scripts/     訓練、評分、集成、打包提交
notebooks/   各組員的分析與 Colab notebook
results/     實驗紀錄與排行榜
docs/        程式碼索引、專案網頁與圖
```

## 組員分工

| 組員 | 負責內容 |
|---|---|
| 蔡翔宇 | 共用程式架構、評分、CodaBench 提交、TF-IDF 基準模型、NLI 預訓練版實驗、E1＋英譯集成、整合 |
| 許逸銘 | mDeBERTa 訓練與調參、三個 seed 驗證、XLM-R large |
| 林綖宣 | Flip、一致性損失、對稱推論的消融，錯誤分析，NEG 閾值，Qwen3 LoRA |
| 戴治心 | 資料前處理、單語與多語言訓練、語言標記、T4 六個方向分析、XLM-R base、英譯實驗 |
| 王緯宸 | GBDT、Qwen2.5、FLAN-T5、mT5 等架構比較，模型集成 |

每個檔案是誰寫的，見 [程式碼索引](docs/CODE_INDEX.md)。實驗紀錄 JSON 裡的 `member` 欄位也有負責人。

## 使用的外部模型與規則

- 只用官方 train 訓練，dev 用來選 epoch 和比較模型。沒有使用 PhrasIS 原始資料。
- 模型只讀兩個片語和它們的語言，不使用題號、配對編號、資料順序或其他題目的內容，也不事後複製反向的答案。
- 英譯的模型（`configs/translate_en.yaml`，也用在 E1＋英譯）從 [DeBERTa-v3-base-mnli-fever-anli](https://huggingface.co/MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli) 開始微調，它事先用 MNLI、FEVER、ANLI 訓練過。翻譯用 NLLB-200 distilled 1.3B（CC BY-NC 4.0）。
- NLI 預訓練版實驗（`configs/mdeberta_nli.yaml`）從 [MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7) 開始微調。它的訓練資料是 MultiNLI、FEVER-NLI、ANLI、LingNLI、WANLI 的機器翻譯版和 XNLI。上表的系統沒有用到這個模型。

## 參考資源

- [DiCo-NLI 任務網站](https://inigolopezgazpio.net/SemEval-2027-Task-2-DiCo-NLI/)、[官方資料與評分程式](https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI)
- PhrasIS: Phrase Inference and Similarity Benchmark，[doi:10.1093/jigpal/jzae037](https://doi.org/10.1093/jigpal/jzae037)
- [DeBERTaV3](https://arxiv.org/abs/2111.09543)、[XLM-R](https://arxiv.org/abs/1911.02116)、[mT5](https://aclanthology.org/2021.naacl-main.41/)、[FLAN-T5](https://arxiv.org/abs/2210.11416)、[Qwen2.5](https://arxiv.org/abs/2412.15115)、[Qwen3](https://arxiv.org/abs/2505.09388)、[LoRA](https://arxiv.org/abs/2106.09685)、[NLLB-200](https://arxiv.org/abs/2207.04672)
- [R-Drop](https://arxiv.org/abs/2106.14448)：形式和我們的一致性損失相近
- [Less Annotating, More Classifying](https://doi.org/10.1017/pan.2023.20)：NLI 預訓練版 mDeBERTa 的作者論文
