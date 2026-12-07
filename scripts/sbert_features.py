"""Sentence-BERT features: split each document into chunks, embed them, average.

    python sbert_features.py --data-dir data_linear/scotus

Reads train.txt and test.txt from --data-dir and saves, for each split,
<dataset>__<model>__<split>.npy (one vector per document) and a .meta.json with the
feature extraction time, number of chunks and hardware.

A document vector is the mean of its chunk embeddings, scaled to unit length. Chunks are
back-to-back windows of tokens (the encoder's max length minus the 2 special tokens by
default), cut from the original text. No GPU is needed, but one is used if available.
Splits that already have features are skipped unless you pass --force.
"""
import argparse
import os
import time

import numpy as np

from common import dump_json, hardware_info, read_lml


def embed_documents(texts, chunk_fn, encode_fn, block_docs=128, max_chunks=0, progress=None):
    """Chunk -> encode -> mean -> L2-normalise.

    chunk_fn(list[str]) -> list[list[str]]   chunks per document (>=1 chunk each)
    encode_fn(list[str]) -> np.ndarray       [n_chunks, dim]
    Returns (doc_vectors [n_docs, dim] float32, total_chunks).
    Processes `block_docs` documents at a time so memory stays bounded.
    """
    vecs, total = [], 0
    for start in range(0, len(texts), block_docs):
        block = texts[start : start + block_docs]
        per_doc = chunk_fn(block)
        if max_chunks:
            per_doc = [c[:max_chunks] for c in per_doc]
        per_doc = [c if c else [""] for c in per_doc]
        sizes = np.array([len(c) for c in per_doc])
        flat = [c for chunks in per_doc for c in chunks]
        emb = np.asarray(encode_fn(flat), dtype=np.float32)
        offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        mean = np.add.reduceat(emb, offsets, axis=0) / sizes[:, None]
        norm = np.linalg.norm(mean, axis=1, keepdims=True)
        vecs.append(mean / np.maximum(norm, 1e-12))
        total += len(flat)
        if progress:
            progress(min(start + block_docs, len(texts)), len(texts))
    return np.vstack(vecs).astype(np.float32), total


def make_token_chunker(tokenizer, chunk_tokens):
    """Chunk by encoder tokens, slicing the original string at token character offsets."""

    def chunk_fn(texts):
        enc = tokenizer(texts, add_special_tokens=False, return_offsets_mapping=True)
        out = []
        for text, offs in zip(texts, enc["offset_mapping"]):
            chunks = []
            for i in range(0, len(offs), chunk_tokens):
                j = min(i + chunk_tokens, len(offs))
                chunks.append(text[offs[i][0] : offs[j - 1][1]])
            out.append(chunks)
        return out

    return chunk_fn


def short_name(model_name):
    return model_name.rstrip("/").split("/")[-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, help="folder with train.txt / test.txt")
    ap.add_argument("--dataset", help="name used in output files (default: data-dir basename)")
    ap.add_argument("--out-dir", default="features")
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--chunk-tokens", type=int, default=0, help="default: model max_seq_length - 2")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-chunks", type=int, default=0, help="cap chunks per doc (0 = no cap); speeds up CPU runs")
    ap.add_argument("--splits", nargs="+", default=["train", "test"])
    ap.add_argument("--device", default=None, help="cuda / cpu (default: auto)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    from sentence_transformers import SentenceTransformer

    dataset = args.dataset or os.path.basename(os.path.normpath(args.data_dir))
    model = SentenceTransformer(args.model, device=args.device)
    chunk_tokens = args.chunk_tokens or (model.max_seq_length - 2)
    chunk_fn = make_token_chunker(model.tokenizer, chunk_tokens)
    model.tokenizer.model_max_length = int(1e9)  # we chunk ourselves; silence length warning

    def encode_fn(chunks):
        return model.encode(
            chunks, batch_size=args.batch_size, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
        )

    hw = hardware_info()
    for split in args.splits:
        stem = os.path.join(args.out_dir, f"{dataset}__{short_name(args.model)}__{split}")
        if os.path.exists(stem + ".npy") and not args.force:
            print(f"[skip] {stem}.npy exists")
            continue
        _, texts = read_lml(os.path.join(args.data_dir, f"{split}.txt"))
        print(f"[{dataset}/{split}] {len(texts)} docs, chunk_tokens={chunk_tokens}, device={model.device}")
        t0 = time.perf_counter()
        last = [t0]

        def progress(done, n):
            if time.perf_counter() - last[0] > 30 or done == n:
                last[0] = time.perf_counter()
                print(f"  {done}/{n} docs  ({last[0] - t0:.0f}s)", flush=True)

        feats, n_chunks = embed_documents(texts, chunk_fn, encode_fn, max_chunks=args.max_chunks, progress=progress)
        secs = time.perf_counter() - t0
        os.makedirs(args.out_dir, exist_ok=True)
        np.save(stem + ".npy", feats)
        dump_json(
            stem + ".meta.json",
            {
                "dataset": dataset,
                "split": split,
                "model": args.model,
                "n_docs": len(texts),
                "n_chunks": n_chunks,
                "chunk_tokens": chunk_tokens,
                "max_chunks": args.max_chunks,
                "feature_seconds": secs,
                "device": str(model.device),
                "hardware": hw,
            },
        )
        print(f"  done: {n_chunks} chunks in {secs:.0f}s -> {stem}.npy")


if __name__ == "__main__":
    main()
