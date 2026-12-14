import json
import os
import platform
import time
from contextlib import contextmanager

import numpy as np


def read_lml(data_path):
    # one document per line: "label1 label2<TAB>text" (labels can be empty)
    labels, texts = [], []
    with open(data_path, encoding='utf-8') as f:
        for line in f:
            label, _, text = line.rstrip('\n').partition('\t')
            labels.append(label.split())
            texts.append(text)
    return labels, texts


def count_tokens(texts, tokenizer_name):
    # number of tokens per text; 'whitespace' just counts words (for quick tests without downloads)
    if tokenizer_name == 'whitespace':
        return np.array([len(text.split()) for text in texts])
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    tokenizer.model_max_length = int(1e9)  # we only count, so no length warning
    counts = []
    for i in range(0, len(texts), 500):
        encoded = tokenizer(texts[i:i+500], add_special_tokens=False)
        counts += [len(ids) for ids in encoded['input_ids']]
    return np.array(counts)


@contextmanager
def timer(store, key):
    # with timer(times, 'train_seconds'): ...  saves the elapsed time in times['train_seconds']
    start_time = time.perf_counter()
    try:
        yield
    finally:
        store[key] = time.perf_counter() - start_time


def hardware_info():
    info = {'platform': platform.platform(), 'python': platform.python_version(),
            'cpu_count': os.cpu_count(), 'cpu_model': None, 'gpu': None}
    try:
        with open('/proc/cpuinfo') as f:
            for line in f:
                if line.startswith('model name'):
                    info['cpu_model'] = line.split(':', 1)[1].strip()
                    break
    except OSError:
        pass
    try:
        import torch
        if torch.cuda.is_available():
            info['gpu'] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return info


def dump_json(path, obj):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2)
