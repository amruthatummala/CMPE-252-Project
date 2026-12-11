"""
Extract TF-IDF features for LibMultiLabel datasets and save them for reuse
"""
import argparse
import os
import pickle

import scipy.sparse as sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from common import dump_json, hardware_info, read_lml, timer

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, help="folder with train.txt / test.txt")
    ap.add_argument("--dataset", help="name used in output files (default: data-dir basename)")
    ap.add_argument("--out-dir", default="features")
    ap.add_argument("--ngram_range", nargs=2, type=int, default=[1,1], help="N-gram range for TF-IDF (default is unigram)")
    ap.add_argument("--stop-words", choices=["none", "english"], default="none", help="Stop-word removal option (default is none)")
    ap.add_argument("--force", action="store_true")

    args = ap.parse_args()

    dataset = args.dataset or os.path.basename(os.path.normpath(args.data_dir))
    ngram_range = tuple(args.ngram_range)
    ngram_tag = f"tfidf-{ngram_range[0]}-{ngram_range[1]}"
    stop_tag = f"stop-{args.stop_words}"
    feature_tag = f"{ngram_tag}-{stop_tag}"
    os.makedirs(args.out_dir, exist_ok=True)
    hw = hardware_info()

    stems = {
        split: os.path.join(
            args.out_dir, f"{dataset}__{feature_tag}__{split}") for split in ["train", "test"]
    }

    vectorizer_path = os.path.join(args.out_dir, f"{dataset}__{feature_tag}__vectorizer.pkl")

    expected_files = [stems["train"] + ".npz", stems["test"] + ".npz", vectorizer_path]
    if all(os.path.exists(file) for file in expected_files) and not args.force:
        print("[skip] TF-IDF features already exist")
        return

    train_labels, train_texts = read_lml(os.path.join(args.data_dir, "train.txt"))
    test_labels, test_texts = read_lml(os.path.join(args.data_dir, "test.txt"))

    stop_words = None
    if args.stop_words == "english":
        stop_words = "english"
    vectorizer = TfidfVectorizer(ngram_range=ngram_range, stop_words=stop_words)

    times = {}
    with timer(times, "feature_seconds"):
        train_features = vectorizer.fit_transform(train_texts)
        test_features = vectorizer.transform(test_texts)
    
    for split, features in [("train", train_features), ("test", test_features)]:
        sparse.save_npz(stems[split] + ".npz", features)
    
    with open(vectorizer_path, "wb") as f:
        pickle.dump(vectorizer, f)
    
    for split, features, texts in [("train", train_features, train_texts), ("test", test_features, test_texts)]:
        dump_json(
            stems[split] + ".meta.json",
            {
                "dataset": dataset,
                "split": split,
                "representation": "tfidf",
                "ngram_range": list(ngram_range),
                "stop_words": args.stop_words,
                "n_features": features.shape[1],
                "n_docs": len(texts),
                "feature_seconds": times["feature_seconds"],
                "hardware": hw,
            }
        )

if __name__ == "__main__":
    main()