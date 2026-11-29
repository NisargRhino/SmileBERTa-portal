"""Shared model cache.

Each SmileBERTa model is ~176 MB of float32 weights (~250 MB resident once loaded).
Render's free tier has 512 MB of RAM, so by default only one model stays in memory
(MODEL_CACHE_SIZE=1) and the least-recently-used one is evicted when the other is
needed. Set MODEL_CACHE_SIZE=2 on machines with more memory to keep both warm.
Outputs are identical either way — this only trades a few seconds of reload time.
"""
import gc
import os
import threading
from collections import OrderedDict


CACHE_SIZE = max(1, int(os.environ.get('MODEL_CACHE_SIZE', '1')))
_cache = OrderedDict()
_lock = threading.RLock()


def get_model(name):
    """Return (model, tokenizer), loading it if needed. Callers hold the lock during inference."""
    with _lock:
        if name in _cache:
            _cache.move_to_end(name)
            return _cache[name]
        while len(_cache) >= CACHE_SIZE:
            _cache.popitem(last=False)
            gc.collect()
        # transformers (and torch beneath it) are imported here rather than at
        # module scope. Together they cost ~170 MB resident, and this is the
        # only place that needs them -- a process serving /analyze, /depict,
        # ADMET or docking never touches a RoBERTa model and should not pay
        # for one. The API runs on a 512 MB tier, so this is most of the
        # headroom.
        import torch
        from transformers import RobertaForMaskedLM, RobertaTokenizer

        # Set once, on the first load, where it used to be set at import time
        # in app.py -- which pulled torch in for every request path including
        # the ones that never run a model.
        try:
            torch.set_num_threads(max(1, min(os.cpu_count() or 1, 2)))
        except Exception:
            pass

        tokenizer = RobertaTokenizer.from_pretrained(name)
        model = RobertaForMaskedLM.from_pretrained(name)
        model.eval()
        _cache[name] = (model, tokenizer)
        return _cache[name]


def model_lock():
    return _lock


def loaded():
    with _lock:
        return list(_cache.keys())


def unload_all():
    """Free every cached model and hand the memory back to the OS (used before docking)."""
    with _lock:
        _cache.clear()
        gc.collect()
        try:
            import ctypes
            ctypes.CDLL('libc.so.6').malloc_trim(0)
        except Exception:
            pass


def rss_mb():
    """Resident memory of this process in MB (Linux), or None."""
    try:
        with open('/proc/self/status') as f:
            for line in f:
                if line.startswith('VmRSS:'):
                    return round(int(line.split()[1]) / 1024)
    except Exception:
        return None
