"""負責人：王緯宸。微調 FLAN-T5/mT5 生成 A/B/C/D，對應 LABELS 順序。

推論對 decoder 第一步的四個答案 token logits 做 softmax；dev 只用來選 epoch。
"""
import ctypes
import gc
import hashlib
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from huggingface_hub import snapshot_download
from transformers.optimization import Adafactor
from sklearn.metrics import f1_score

from dico.base import BaseModel, register
from dico.labels import LABEL2ID, LABELS


@register("hf_seq2seq")
class HFSeq2Seq(BaseModel):
    def __init__(self, model_name="google/flan-t5-base", lr=5e-5, epochs=3,
                 batch_size=16, max_len=128, seed=42, device="auto",
                 revision="main", mixed_precision=False, gradient_checkpointing=False,
                 optimizer="adamw", min_available_ram_gb=3.0, resume_dir=None,
                 checkpoint_every_batches=100, early_stopping_patience=None, **kw):
        super().__init__(model_name=model_name, lr=lr, epochs=epochs,
            batch_size=batch_size, max_len=max_len, seed=seed, device=device,
            revision=revision, mixed_precision=mixed_precision,
            gradient_checkpointing=gradient_checkpointing, optimizer=optimizer,
            min_available_ram_gb=min_available_ram_gb, resume_dir=resume_dir,
            checkpoint_every_batches=checkpoint_every_batches,
            early_stopping_patience=early_stopping_patience, **kw)
        if early_stopping_patience is not None and early_stopping_patience < 1:
            raise ValueError("early_stopping_patience must be >=1 or None")
        self.model = None
        self.training_history = []
        self.best_epoch = None

    def _check_ram(self):
        if not hasattr(ctypes, "windll"):
            return
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (key, ctypes.c_ulonglong) for key in ["total", "available", "page_total",
                "page_available", "virtual_total", "virtual_available", "extended"]]
        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise RuntimeError("Could not check available RAM")
        available = status.available / 2**30
        if available < self.params["min_available_ram_gb"]:
            raise RuntimeError(f"Stopped to preserve RAM: {available:.1f} GiB available; "
                               f"minimum {self.params['min_available_ram_gb']:.1f} GiB")
        return available

    @staticmethod
    def prompts(X):
        return ["Determine phrase inference. A: equivalent; B: phrase 1 entails phrase 2; "
                "C: phrase 2 entails phrase 1; D: other. Answer A, B, C, or D.\n"
                + json.dumps({"phrase_1": a, "phrase_2": b}, ensure_ascii=False)
                for a, b in X[["text1", "text2"]].itertuples(index=False, name=None)]

    def _setup(self, source=None):
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if self.params["device"] == "auto" else self.params["device"]
        source = source or self.params["model_name"]
        options = {} if isinstance(source, Path) else {"revision": self.params["revision"]}
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(source, **options)
        except ValueError as error:
            if "Illegal byte sequence" not in str(error):
                raise
            # Windows SentencePiece cannot open some non-ASCII paths. Build the
            # tokenizer from an ASCII temporary directory; keep it alive for save().
            folder = source if isinstance(source, Path) else Path(snapshot_download(
                source, revision=self.params["revision"], local_files_only=True))
            self._tokenizer_temp = tempfile.TemporaryDirectory(prefix="dico_tokenizer_")
            for filename in ["spiece.model", "tokenizer.json", "tokenizer_config.json",
                             "special_tokens_map.json", "config.json", "added_tokens.json"]:
                if (folder / filename).exists():
                    shutil.copy2(folder / filename, Path(self._tokenizer_temp.name) / filename)
            # Preserve SentencePiece byte fallback for multilingual inputs.
            self.tokenizer = AutoTokenizer.from_pretrained(self._tokenizer_temp.name, use_fast=False)
        self._check_ram()
        self.model = AutoModelForSeq2SeqLM.from_pretrained(source, low_cpu_mem_usage=True, **options).to(self.device)
        ids = [self.tokenizer.encode(c, add_special_tokens=False) for c in "ABCD"]
        if any(len(i) != 1 for i in ids):
            raise ValueError("Answer aliases must be single tokens")
        self.answer_ids = [i[0] for i in ids]

    def fit(self, train_df, dev_df=None):
        torch.manual_seed(self.params["seed"])
        self._setup()
        inputs = self.prompts(train_df)
        targets = ["ABCD"[LABEL2ID[v]] for v in train_df.label]
        if self.params["gradient_checkpointing"]:
            self.model.gradient_checkpointing_enable()
        if self.params["optimizer"] == "adafactor":
            optimizer = Adafactor(self.model.parameters(), lr=self.params["lr"],
                                  relative_step=False, scale_parameter=False, warmup_init=False)
        elif self.params["optimizer"] == "adamw":
            optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.params["lr"], foreach=False)
        else:
            raise ValueError("optimizer must be adamw or adafactor")
        best = -1.0
        # Saving GPU storages directly preserves tied embeddings and copies one
        # storage at a time. Keeping cloned CPU state_dict entries duplicates the
        # large mT5 embedding several times and can exhaust system RAM.
        checkpoint_temp = None
        if self.params["resume_dir"]:
            fingerprint = hashlib.sha256(json.dumps([inputs, targets], ensure_ascii=False).encode()).hexdigest()
            checkpoint_folder = Path(self.params["resume_dir"]) / f"seed{self.params['seed']}" / fingerprint[:12]
            checkpoint_folder.mkdir(parents=True, exist_ok=True)
        else:
            checkpoint_temp = tempfile.TemporaryDirectory(prefix="dico_best_")
            checkpoint_folder = Path(checkpoint_temp.name)
        checkpoint_path = checkpoint_folder / "best.pt"
        progress_path = checkpoint_folder / "progress.pt"
        self.training_history = []
        self.best_epoch = None
        rng = np.random.default_rng(self.params["seed"])
        first_epoch, next_start, restored_order, restored_loss = 0, 0, None, 0.0
        if self.params["resume_dir"] and progress_path.exists():
            saved = torch.load(progress_path, map_location="cpu", weights_only=True, mmap=True)
            # A newly requested stopping policy can safely use existing progress:
            # optimizer, data order and all weight-update parameters stay fixed.
            saved_params = {k:v for k,v in saved["params"].items() if k != "early_stopping_patience"}
            current_params = {k:v for k,v in self.params.items() if k != "early_stopping_patience"}
            if saved_params != current_params:
                raise ValueError("Resume parameters differ; use a new resume_dir")
            self.model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            self.training_history, self.best_epoch = saved["history"], saved["best_epoch"]
            best = saved["best"]
            first_epoch, next_start = saved["epoch"], saved["next_start"]
            restored_order, restored_loss = saved["order"], saved["total_loss"]
            rng.bit_generator.state = saved["numpy_rng"]
            torch.set_rng_state(saved["torch_rng"])
            if self.device.startswith("cuda"):
                torch.cuda.set_rng_state_all(saved["cuda_rng"])
            del saved
            gc.collect()
            if best >= 0 and not checkpoint_path.exists():
                raise ValueError("Resume best checkpoint missing")
            print(f"[seq2seq] resume epoch={first_epoch+1} next_row={next_start}", flush=True)

        def save_progress(epoch, next_row, order, total_loss):
            if not self.params["resume_dir"]:
                return
            torch.save({"params": self.params, "model": self.model.state_dict(),
                "optimizer": optimizer.state_dict(), "history": self.training_history,
                "best_epoch": self.best_epoch, "best": best, "epoch": epoch,
                "next_start": next_row, "order": list(map(int, order)) if order is not None else None,
                "total_loss": total_loss, "numpy_rng": rng.bit_generator.state,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if self.device.startswith("cuda") else []},
                progress_path.with_suffix(".tmp"))
            progress_path.with_suffix(".tmp").replace(progress_path)

        for epoch in range(first_epoch, self.params["epochs"]):
            patience = self.params["early_stopping_patience"]
            if patience is not None and self.best_epoch is not None and len(self.training_history)-self.best_epoch >= patience:
                print(f"[seq2seq] early stop after {len(self.training_history)} completed epochs; "
                      f"best epoch={self.best_epoch}; partial later updates discarded", flush=True)
                break
            epoch_start = time.monotonic()
            self.model.train()
            order = np.asarray(restored_order) if restored_order is not None else rng.permutation(len(inputs))
            total_loss = restored_loss
            for start in range(next_start, len(inputs), self.params["batch_size"]):
                if (start // self.params["batch_size"]) % 10 == 0:
                    self._check_ram()
                idx = order[start:start+self.params["batch_size"]]
                batch = self.tokenizer([inputs[i] for i in idx], padding=True, truncation=True,
                    max_length=self.params["max_len"], return_tensors="pt").to(self.device)
                target = self.tokenizer([targets[i] for i in idx], padding=True, return_tensors="pt")
                labels = target.input_ids.masked_fill(target.attention_mask == 0, -100).to(self.device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                    enabled=self.device.startswith("cuda") and self.params["mixed_precision"]):
                    loss = self.model(**batch, labels=labels, use_cache=False).loss
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                total_loss += loss.item() * len(idx)
                if ((start // self.params["batch_size"]) + 1) % self.params["checkpoint_every_batches"] == 0:
                    save_progress(epoch, start+len(idx), order, total_loss)
                if (start // self.params["batch_size"]) % 100 == 0:
                    free_ram = self._check_ram()
                    memory = f" RAM_free={free_ram:.1f}GiB" if free_ram is not None else ""
                    print(f"[seq2seq] epoch={epoch+1} rows={start+len(idx)}/{len(inputs)} "
                          f"elapsed={time.monotonic()-epoch_start:.0f}s{memory}", flush=True)
            print(f"[seq2seq] epoch={epoch+1} train_loss={total_loss/len(inputs):.4f}", flush=True)
            history = {"epoch": epoch+1, "train_loss": total_loss/len(inputs)}
            optimizer.zero_grad(set_to_none=True)
            if self.device.startswith("cuda"):
                torch.cuda.empty_cache()
            if dev_df is not None and len(dev_df):
                # Only checkpoint selection; official reporting remains in scripts/train.py.
                score = f1_score(dev_df.label.map(LABEL2ID), self.predict_proba(dev_df).argmax(1), average="weighted")
                print(f"[seq2seq] selection dev_wF1={score:.4f}", flush=True)
                history["selection_dev_weighted_f1"] = float(score)
                if score > best:
                    best = score
                    self.best_epoch = epoch+1
                    torch.save(self.model.state_dict(), checkpoint_path)
            self.training_history.append(history)
            save_progress(epoch+1, 0, None, 0.0)
            next_start, restored_order, restored_loss = 0, None, 0.0
        del optimizer
        if checkpoint_path.exists():
            best_state = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
            self.model.load_state_dict(best_state)
            del best_state
            gc.collect()
        if checkpoint_temp is not None:
            checkpoint_temp.cleanup()
        self.model.eval()

    def predict_proba(self, X):
        if self.model is None:
            raise RuntimeError("Call fit or load first")
        self.model.eval()
        out = []
        prompts = self.prompts(X)
        for start in range(0, len(X), self.params["batch_size"]):
            batch = self.tokenizer(prompts[start:start+self.params["batch_size"]], padding=True,
                truncation=True, max_length=self.params["max_len"], return_tensors="pt").to(self.device)
            decoder = torch.full((len(batch.input_ids), 1), self.model.config.decoder_start_token_id,
                                 dtype=torch.long, device=self.device)
            with torch.inference_mode():
                logits = self.model(**batch, decoder_input_ids=decoder, use_cache=False).logits[:, 0, self.answer_ids].float()
                out.append(logits.softmax(-1).cpu().numpy())
        return np.concatenate(out) if out else np.empty((0, len(LABELS)))

    def save(self, path: Path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        (path / "params.json").write_text(json.dumps(self.params), encoding="utf-8")
        (path / "training.json").write_text(json.dumps({"best_epoch": self.best_epoch,
            "history": self.training_history}, indent=2), encoding="utf-8")

    def load(self, path: Path, device=None):
        path = Path(path)
        params = json.loads((path / "params.json").read_text(encoding="utf-8"))
        if device is not None:
            params["device"] = device
        self.__init__(**params)
        self._setup(path)
        if (path / "training.json").exists():
            info = json.loads((path / "training.json").read_text(encoding="utf-8"))
            self.best_epoch, self.training_history = info["best_epoch"], info["history"]
        self.model.eval()
