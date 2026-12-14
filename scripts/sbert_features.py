# Sentence-BERT features: split each document into chunks, embed them, and average.
# Usage: python scripts/sbert_features.py --data-dir data_linear/20_newsgroups
# Saves features/<dataset>__<model>__<split>.npy and a .meta.json with the time and hardware.
import argparse
import json
import os
import platform
import time

import numpy as np
from sentence_transformers import SentenceTransformer

from common import read_data


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--model', default='sentence-transformers/all-MiniLM-L6-v2')
    parser.add_argument('--max-chunks', type=int, default=0, help='max chunks per document (0 = no limit)')
    args = parser.parse_args()
    return args


def split_into_chunks(text, offsets, chunk_size):
    # cut the original text every chunk_size tokens
    chunks = []
    for start in range(0, len(offsets), chunk_size):
        end = min(start + chunk_size, len(offsets))
        chunks.append(text[offsets[start][0]:offsets[end - 1][1]])
    return chunks


def embed_texts(model, texts, chunk_size, max_chunks):
    vectors = []
    num_chunks = 0
    start_time = time.time()
    for i in range(0, len(texts), 128):
        batch = texts[i:i+128]
        encoded = model.tokenizer(batch, add_special_tokens=False, return_offsets_mapping=True)
        chunks, doc_ids = [], []
        for j, (text, offsets) in enumerate(zip(batch, encoded['offset_mapping'])):
            doc_chunks = split_into_chunks(text, offsets, chunk_size)
            if max_chunks:
                doc_chunks = doc_chunks[:max_chunks]
            doc_chunks = doc_chunks or ['']  # empty document
            chunks += doc_chunks
            doc_ids += [j] * len(doc_chunks)
        embeddings = model.encode(chunks, batch_size=64, convert_to_numpy=True, normalize_embeddings=True)
        doc_ids = np.array(doc_ids)
        for j in range(len(batch)):
            mean = embeddings[doc_ids == j].mean(axis=0)
            vectors.append(mean / max(np.linalg.norm(mean), 1e-12))
        num_chunks += len(chunks)
        print(f'  {min(i + 128, len(texts))}/{len(texts)} docs  ({time.time() - start_time:.0f}s)', flush=True)
    return np.array(vectors, dtype=np.float32), num_chunks


def main():
    args = get_args()
    dataset = os.path.basename(os.path.normpath(args.data_dir))
    model_name = args.model.rstrip('/').split('/')[-1]
    model = SentenceTransformer(args.model)
    chunk_size = model.max_seq_length - 2  # leave room for the 2 special tokens
    model.tokenizer.model_max_length = int(1e9)  # we chunk the text ourselves, so no length warning
    os.makedirs('features', exist_ok=True)

    for split in ['train', 'test']:
        path = f'features/{dataset}__{model_name}__{split}'
        if os.path.exists(path + '.npy'):
            print(f'{path}.npy already exists, delete it to run again')
            continue
        _, texts = read_data(os.path.join(args.data_dir, f'{split}.txt'))
        print(f'[{dataset}/{split}] {len(texts)} docs, chunk_tokens={chunk_size}, device={model.device}')
        start_time = time.time()
        features, num_chunks = embed_texts(model, texts, chunk_size, args.max_chunks)
        seconds = time.time() - start_time
        np.save(path + '.npy', features)
        meta = {
            'dataset': dataset,
            'split': split,
            'model': args.model,
            'num_docs': len(texts),
            'num_chunks': num_chunks,
            'max_chunks': args.max_chunks,
            'feature_seconds': seconds,
            'device': str(model.device),
            'hardware': {'platform': platform.platform(), 'cpu_count': os.cpu_count()},
        }
        with open(path + '.meta.json', 'w') as f:
            json.dump(meta, f, indent=2)
        print(f'  done: {num_chunks} chunks in {seconds:.0f}s -> {path}.npy')


if __name__ == '__main__':
    main()
