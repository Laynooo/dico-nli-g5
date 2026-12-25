"""所有模型在這裡 import 才會被註冊。新增模型時在下面加一行（照 _safe_import 的寫法）。

| 檔案 | 註冊名稱 | 負責人 |
|------|----------|--------|
| tfidf_lr.py | tfidf_lr | 蔡翔宇 |
| hf_cross_encoder.py | hf_cross_encoder | 許逸銘（一致性 loss：林綖宣） |

需要 torch / transformers 等重套件的模型，請用 _safe_import 載入：
沒裝那些套件的人照樣能跑其他模型，只有用到時才會報錯。
"""
import importlib
import warnings


def _safe_import(name: str) -> None:
    try:
        importlib.import_module(f"{__name__}.{name}")
    except ImportError as e:  # 缺套件時跳過，不影響其他模型
        warnings.warn(f"models.{name} 未載入（缺少套件：{e.name}）", stacklevel=2)


from . import tfidf_lr  # noqa: F401,E402  baseline（蔡翔宇）

_safe_import("hf_cross_encoder")  # Transformer cross-encoder（許逸銘）
from . import majority, features_gbdt  # noqa: F401,E402 王緯宸
_safe_import("llm_prompt")
_safe_import("hf_seq2seq")
_safe_import("hf_translate_en")  # 翻成英文再用英文 NLI 模型（戴治心執行）
_safe_import("hf_llm_lora")  # LoRA 微調 LLM（林綖宣執行）
