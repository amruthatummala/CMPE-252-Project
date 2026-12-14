import numpy as np


def read_data(data_path):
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
