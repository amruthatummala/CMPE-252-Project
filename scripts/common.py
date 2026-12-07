"""Shared helpers for the CMPE 252 scripts.

- LibMultiLabel text format IO (one document per line: "<labels>\\t<text>")
- Tokenizer wrapper (BERT WordPiece, or whitespace for quick/offline checks)
- Timing and hardware info (the proposal asks us to record hardware for every run)
"""
import json
import os
import platform
import time
from contextlib import contextmanager

import numpy as np


# --------------------------------------------------------------------------
# LibMultiLabel format
# --------------------------------------------------------------------------
def read_lml(path):
    """Read a LibMultiLabel-format file.

    Returns (labels, texts): labels is a list of label lists (possibly empty,
    e.g. ECtHR cases with no violated article), texts is a list of strings.
    Line order is preserved, so row i here is row i of any predictions file.
    """
    labels, texts = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            label, _, text = line.partition("\t")
            labels.append(label.split())
            texts.append(text)
    return labels, texts


def write_lml(path, labels, texts):
    """Write (labels, texts) in LibMultiLabel format. labels: list of str (space separated)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for label, text in zip(labels, texts):
            line = f"{label}\t{text}"
            assert "\n" not in line and "\r" not in line, "newline in instance"
            assert line.count("\t") == 1, "extra tab in instance"
            f.write(line + "\n")


def normalize_ws(text):
    """Same whitespace cleanup Lin et al. use (generate_data.py)."""
    return " ".join(text.split())


# --------------------------------------------------------------------------
# Tokenization
# --------------------------------------------------------------------------
class Tokenizer:
    """Counts and truncates by tokens.

    name == "whitespace": split on whitespace (no downloads, used for quick tests).
    anything else: a Hugging Face fast tokenizer, e.g. "bert-base-uncased".
    Truncation cuts the ORIGINAL string at a character offset, so the kept text
    is unchanged (no lower-casing or word-piece artifacts).
    """

    def __init__(self, name="bert-base-uncased"):
        self.name = name
        self.tk = None
        if name != "whitespace":
            from transformers import AutoTokenizer

            self.tk = AutoTokenizer.from_pretrained(name, use_fast=True)
            self.tk.model_max_length = int(1e9)  # silence the 512 warning
            if not self.tk.is_fast:
                raise ValueError(f"{name} has no fast tokenizer; offsets are needed")

    def count(self, texts, block=500):
        """Number of tokens per text (no special tokens)."""
        if self.tk is None:
            return np.array([len(t.split()) for t in texts], dtype=np.int64)
        out = []
        for i in range(0, len(texts), block):
            ids = self.tk(texts[i : i + block], add_special_tokens=False)["input_ids"]
            out.extend(len(x) for x in ids)
        return np.array(out, dtype=np.int64)

    def truncate(self, texts, n, block=500):
        """Keep roughly the first n tokens of every text."""
        if self.tk is None:
            return [" ".join(t.split()[:n]) for t in texts]
        out = []
        for i in range(0, len(texts), block):
            chunk = texts[i : i + block]
            enc = self.tk(chunk, add_special_tokens=False, return_offsets_mapping=True)
            for t, offs in zip(chunk, enc["offset_mapping"]):
                out.append(t if len(offs) <= n else t[: offs[n - 1][1]])
        return out


# --------------------------------------------------------------------------
# Timing and hardware
# --------------------------------------------------------------------------
@contextmanager
def timer(store, key):
    """with timer(d, "train_seconds"): ...  -> d["train_seconds"] = elapsed."""
    t0 = time.perf_counter()
    try:
        yield
    finally:
        store[key] = time.perf_counter() - t0


def hardware_info():
    info = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "cpu_model": None,
        "gpu": None,
    }
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    info["cpu_model"] = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    try:
        import torch

        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return info


def dump_json(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
