"""LoRA 微調 decoder LLM：讀提示後，用 A/B/C/D 四個字母的 logit 當四類分數。

負責人：林綖宣（執行與分析）；程式：蔡翔宇
四個字母只是輸出代號，對應順序固定是 dico.labels.LABELS（EQ, FE, BE, NEG）。

可調參數（config 的 model.params）：
  pretrained              HF 模型名稱（Qwen3.5 系列需要 transformers>=5）
  lr, epochs, batch_size, grad_accum, warmup_ratio, weight_decay
  lora_r, lora_alpha, lora_dropout
  evals_per_epoch         每個 epoch 在 dev 評估幾次；存 dev wF1 最高的那次
  dtype                   auto（GPU 原生支援 bf16 就用 bf16，否則 fp16）/ bf16 / fp16 / fp32
  gradient_checkpointing  顯存不夠時打開，會變慢
  max_len                 預測時 padding 到這個長度，讓結果不受同一批其他筆影響（不會截斷）
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

from dico.base import BaseModel, register
from dico.data import model_inputs
from dico.labels import LABEL2ID, LABELS

LETTERS = ["A", "B", "C", "D"]  # 順序 = LABELS
PROMPT = (
    "Decide how two short phrases are related. They can be in English, Spanish or Basque.\n"
    "A = both phrases mean the same thing\n"
    "B = phrase 1 is more specific and implies phrase 2\n"
    "C = phrase 2 is more specific and implies phrase 1\n"
    "D = neither implies the other\n"
    "Phrase 1: {a}\n"
    "Phrase 2: {b}\n"
    "Answer:"
)
assert LABELS == ["EQUIVALENCE", "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT", "NEGATIVE_OTHER"]


@register("hf_llm_lora")
class LLMLoRA(BaseModel):
    def __init__(self, pretrained: str = "Qwen/Qwen3-1.7B", lr: float = 1e-4, epochs: int = 2,
                 batch_size: int = 16, grad_accum: int = 1, warmup_ratio: float = 0.05, weight_decay: float = 0.0,
                 lora_r: int = 16, lora_alpha: int = 32, lora_dropout: float = 0.05, evals_per_epoch: int = 2,
                 dtype: str = "auto", gradient_checkpointing: bool = False, max_len: int = 160,
                 eval_batch_size: int = 32, **kw):
        super().__init__(pretrained=pretrained, lr=lr, epochs=epochs, batch_size=batch_size, grad_accum=grad_accum,
                         warmup_ratio=warmup_ratio, weight_decay=weight_decay, lora_r=lora_r, lora_alpha=lora_alpha,
                         lora_dropout=lora_dropout, evals_per_epoch=evals_per_epoch, dtype=dtype,
                         gradient_checkpointing=gradient_checkpointing, max_len=max_len,
                         eval_batch_size=eval_batch_size, **kw)
        self.p = self.params
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if dtype == "auto":
            if self.device == "cpu":
                dtype = "fp32"
            else:
                dtype = "bf16" if torch.cuda.is_bf16_supported(including_emulation=False) else "fp16"
        self.dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
        print(f"[llm] {pretrained} device={self.device} dtype={dtype}", flush=True)
        self.tok = AutoTokenizer.from_pretrained(pretrained)
        self.tok.padding_side = "right"  # 右側 padding 不會影響前面的 token
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(pretrained, dtype=self.dtype).to(self.device)
        self.letter_ids = self._letter_ids()

    def _letter_ids(self) -> list[int]:
        for prefix in (" ", ""):
            ids = [self.tok.encode(prefix + c, add_special_tokens=False) for c in LETTERS]
            if all(len(i) == 1 for i in ids) and len({i[0] for i in ids}) == 4:
                return [i[0] for i in ids]
        raise ValueError("這個 tokenizer 不能把 A/B/C/D 各編成一個 token，請換模型")

    # ---------- 前向 ----------
    def _logits(self, X, pad_to: int | None = None):
        prompts = [PROMPT.format(a=a, b=b) for a, b in zip(X.text1, X.text2)]
        enc = self.tok(prompts, padding=True, return_tensors="pt")
        if pad_to and enc["input_ids"].shape[1] < pad_to:
            enc = self.tok(prompts, padding="max_length", max_length=pad_to, return_tensors="pt")
        ids, mask = enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device)
        lm = self.model.get_base_model() if isinstance(self.model, PeftModel) else self.model
        body = getattr(lm, lm.base_model_prefix)
        with torch.autocast(self.device, dtype=self.dtype, enabled=self.dtype != torch.float32):
            hidden = body(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
            last = hidden[torch.arange(len(ids), device=self.device), mask.sum(1) - 1]
            return lm.get_output_embeddings()(last)[:, self.letter_ids].float()

    # ---------- 訓練 ----------
    def fit(self, train_df, dev_df=None):
        p = self.p
        if p["gradient_checkpointing"]:
            self.model.gradient_checkpointing_enable()
            self.model.enable_input_require_grads()
        self.model = get_peft_model(self.model, LoraConfig(
            r=p["lora_r"], lora_alpha=p["lora_alpha"], lora_dropout=p["lora_dropout"],
            target_modules="all-linear", task_type="CAUSAL_LM"))
        params = [q for q in self.model.parameters() if q.requires_grad]
        for q in params:
            q.data = q.data.float()  # LoRA 參數用 fp32，混合精度才穩
        self.model.print_trainable_parameters()

        loader = DataLoader(np.arange(len(train_df)), batch_size=p["batch_size"], shuffle=True)
        n = len(loader)
        steps = math.ceil(n / p["grad_accum"]) * p["epochs"]
        opt = torch.optim.AdamW(params, lr=p["lr"], weight_decay=p["weight_decay"])
        sched = get_linear_schedule_with_warmup(opt, int(steps * p["warmup_ratio"]), steps)
        scaler = torch.amp.GradScaler(enabled=self.dtype == torch.float16)
        y_all = torch.tensor(train_df.label.map(LABEL2ID).values)
        eval_at = {round(n * k / p["evals_per_epoch"]) for k in range(1, p["evals_per_epoch"] + 1)}
        best, best_state, t0 = -1.0, None, time.time()

        for ep in range(p["epochs"]):
            total = 0.0
            self.model.train()
            for step, bi in enumerate(loader, 1):
                loss = F.cross_entropy(self._logits(train_df.iloc[bi.numpy()]), y_all[bi].to(self.device))
                if not torch.isfinite(loss):
                    raise RuntimeError("loss 變成 NaN/Inf：請加 --set model.params.dtype=bf16 重跑")
                scaler.scale(loss / p["grad_accum"]).backward()
                if step % p["grad_accum"] == 0 or step == n:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad()
                    sched.step()
                total += loss.item()
                done = ep * n + step
                if step % 50 == 0:
                    eta = (time.time() - t0) / done * (n * p["epochs"] - done) / 60
                    print(f"[epoch {ep + 1} step {step}/{n}] loss={total / step:.4f}  剩約 {eta:.0f} 分鐘（不含評估）",
                          flush=True)
                if dev_df is not None and step in eval_at:
                    f1 = f1_score(dev_df.label, self.predict(model_inputs(dev_df)), average="weighted")
                    print(f"[epoch {ep + 1} step {step}/{n}] dev_wF1={f1:.4f}", flush=True)
                    if f1 > best:
                        best = f1
                        best_state = {k: v.detach().cpu().clone()
                                      for k, v in get_peft_model_state_dict(self.model).items()}
                    self.model.train()
        if best_state is not None:
            set_peft_model_state_dict(self.model, best_state)

    # ---------- 推論 ----------
    @torch.no_grad()
    def predict_proba(self, X):
        self.model.eval()
        bs = self.p["eval_batch_size"]
        out = [F.softmax(self._logits(X.iloc[i:i + bs], pad_to=self.p["max_len"]), -1).cpu().numpy()
               for i in range(0, len(X), bs)]
        return np.concatenate(out) if out else np.zeros((0, len(LABELS)))

    def save(self, path: Path):
        """只存 LoRA adapter；底層模型載入時會從 HuggingFace 重新下載。"""
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)

    def load(self, path: Path):
        self.model = PeftModel.from_pretrained(self.model, path).to(self.device)
