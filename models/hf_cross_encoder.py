"""Transformer cross-encoder：把 [text1] [SEP] [text2] 一起丟進 encoder 分 4 類。

負責人：許逸銘（模型/訓練框架）；consistency loss 部分：林綖宣
預設 microsoft/mdeberta-v3-base（多語，含巴斯克語）。換 pretrained 就能比較不同架構（王緯宸）。

可調參數（config 的 model.params）：
  pretrained          HF 模型名稱
  max_len             token 長度上限（片語很短，64 就夠）
  lr, epochs, batch_size, warmup_ratio, weight_decay, grad_accum
  consistency_weight  >0 時加入方向一致性 loss：
                      KL( p(a,b) || Rev(p(b,a)) ) 的對稱版本，讓模型學會 f(b,a)=Rev(f(a,b))
  add_lang_tags       在文字前加 [en]/[es]/[eu]（多語實驗用，戴治心）
  fp16                GPU 上用混合精度
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from dico.base import BaseModel, register
from dico.augment import flip_augment
from dico.data import model_inputs
from dico.inference import swap_inputs
from dico.labels import ID2LABEL, LABEL2ID, LABELS, REVERSE_PERM


@register("hf_cross_encoder")
class HFCrossEncoder(BaseModel):
    def __init__(self, pretrained: str = "microsoft/mdeberta-v3-base", max_len: int = 64,
                 lr: float = 2e-5, epochs: int = 5, batch_size: int = 32, warmup_ratio: float = 0.1,
                 weight_decay: float = 0.01, grad_accum: int = 1, consistency_weight: float = 0.0,
                 flip_augment: bool = False,
                 add_lang_tags: bool = False, fp16: bool = True, eval_batch_size: int = 128, **kw):
        super().__init__(pretrained=pretrained, max_len=max_len, lr=lr, epochs=epochs,
                         batch_size=batch_size, warmup_ratio=warmup_ratio, weight_decay=weight_decay,
                         grad_accum=grad_accum, consistency_weight=consistency_weight,
                         flip_augment=flip_augment,
                         add_lang_tags=add_lang_tags, fp16=fp16, eval_batch_size=eval_batch_size, **kw)
        self.p = self.params
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(pretrained)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            pretrained, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID,
            ignore_mismatched_sizes=True,
        ).float().to(self.device)

    # ---------- 前處理 ----------
    def _texts(self, X: pd.DataFrame):
        a, b = X.text1.tolist(), X.text2.tolist()
        if self.p["add_lang_tags"]:
            a = [f"[{l}] {t}" for l, t in zip(X.text1_lang, a)]
            b = [f"[{l}] {t}" for l, t in zip(X.text2_lang, b)]
        return a, b

    def _encode(self, X: pd.DataFrame):
        a, b = self._texts(X)
        return self.tok(a, b, truncation=True, max_length=self.p["max_len"], padding=True, return_tensors="pt")

    def _logits(self, X: pd.DataFrame):
        enc = {k: v.to(self.device) for k, v in self._encode(X).items()}
        with torch.autocast(self.device, dtype=torch.float16, enabled=self.p["fp16"] and self.device == "cuda"):
            return self.model(**enc).logits.float()

    # ---------- 訓練 ----------
    def fit(self, train_df, dev_df=None):
        p = self.p

        if p["flip_augment"]:
            train_df = flip_augment(train_df)

        idx = np.arange(len(train_df))
        loader = DataLoader(idx, batch_size=p["batch_size"], shuffle=True)
        steps = math.ceil(len(loader) / p["grad_accum"]) * p["epochs"]
        opt = torch.optim.AdamW(self.model.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
        sched = get_linear_schedule_with_warmup(opt, int(steps * p["warmup_ratio"]), steps)
        scaler = torch.amp.GradScaler(enabled=p["fp16"] and self.device == "cuda")
        y_all = torch.tensor(train_df.label.map(LABEL2ID).values)
        perm = torch.tensor(REVERSE_PERM, device=self.device)
        best, best_state = -1.0, None

        for ep in range(p["epochs"]):
            self.model.train()
            total = 0.0
            for step, bi in enumerate(loader):
                batch = train_df.iloc[bi.numpy()]
                y = y_all[bi].to(self.device)
                logits = self._logits(batch)
                loss = F.cross_entropy(logits, y)
                if p["consistency_weight"] > 0:
                    # 只用同一筆的兩個片語對調，不需要資料集中的反向樣本
                    logits_rev = self._logits(swap_inputs(batch))[:, perm]
                    loss = loss + F.cross_entropy(logits_rev, y)  # 對調後也要預測正確
                    lp, lq = F.log_softmax(logits, -1), F.log_softmax(logits_rev, -1)
                    cons = 0.5 * (F.kl_div(lp, lq, log_target=True, reduction="batchmean")
                                  + F.kl_div(lq, lp, log_target=True, reduction="batchmean"))
                    loss = loss + p["consistency_weight"] * cons
                scaler.scale(loss / p["grad_accum"]).backward()
                if (step + 1) % p["grad_accum"] == 0 or step + 1 == len(loader):
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad()
                    sched.step()
                total += loss.item()
            msg = f"[epoch {ep + 1}/{p['epochs']}] train_loss={total / len(loader):.4f}"
            if dev_df is not None:
                pred = self.predict(model_inputs(dev_df))
                f1 = f1_score(dev_df.label, pred, average="weighted")
                msg += f"  dev_wF1={f1:.4f}"
                if f1 > best:  # 以 dev wF1 選最佳 epoch
                    best = f1
                    best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
            print(msg, flush=True)
        if best_state is not None:
            self.model.load_state_dict(best_state)

    # ---------- 推論 ----------
    @torch.no_grad()
    def predict_proba(self, X):
        self.model.eval()
        out = []
        bs = self.p["eval_batch_size"]
        for i in range(0, len(X), bs):
            out.append(F.softmax(self._logits(X.iloc[i:i + bs]), -1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(LABELS)))

    def save(self, path: Path):
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.tok.save_pretrained(path)

    def load(self, path: Path):
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).to(self.device)
