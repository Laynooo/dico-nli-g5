"""Verify interruption/resume preserves optimizer, sample order, and RNG state."""
import gc
import sys
from pathlib import Path
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dico import data
from dico.base import build_model
from dico.config import load_config

params = load_config(ROOT / 'configs/hf_seq2seq_mt5.yaml')['model']['params'].copy()
params.update(epochs=2, batch_size=16, checkpoint_every_batches=1)
train = data.load('train', 1).sample(n=40, random_state=0).reset_index(drop=True)
dev = data.load('dev', 1).head(16)
X = data.model_inputs(dev)
with tempfile.TemporaryDirectory(prefix='dico_resume_test_') as folder:
    params['resume_dir'] = str(Path(folder) / 'continuous')
    model = build_model('hf_seq2seq', params)
    model.fit(train, dev)
    expected = model.predict_proba(X)
    expected_history = model.training_history
    del model
    gc.collect()
    torch.cuda.empty_cache()

    params['resume_dir'] = str(Path(folder) / 'interrupted')
    model = build_model('hf_seq2seq', params)
    original_check = model._check_ram
    calls = 0
    def interrupt():
        global calls
        calls += 1
        if calls == 3:
            raise RuntimeError('intentional interruption after first saved batch')
        return original_check()
    model._check_ram = interrupt
    try:
        model.fit(train, dev)
    except RuntimeError as error:
        assert str(error).startswith('intentional interruption'), str(error)
    else:
        raise AssertionError('Interruption did not happen')
    del model
    gc.collect()
    torch.cuda.empty_cache()

    model = build_model('hf_seq2seq', params)
    model.fit(train, dev)
    np.testing.assert_allclose(model.predict_proba(X), expected, atol=1e-3, rtol=0)
    np.testing.assert_allclose([h['train_loss'] for h in model.training_history],
                               [h['train_loss'] for h in expected_history], atol=1e-4, rtol=0)
    del model
    gc.collect()
    torch.cuda.empty_cache()
print('[OK] interrupted/resumed training matches uninterrupted training')
