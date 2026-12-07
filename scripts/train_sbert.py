"""Train a linear SVM or logistic regression on the Sentence-BERT features.

    python train_sbert.py --repo . --data-dir data_linear/scotus --classifier svm --multi-class

This calls the training and metric code from Lin et al.'s libmultilabel, so the F1
scores are computed the same way as in the TF-IDF runs. The flags match
run_experiments.sh: --multi-class for SCOTUS / LEDGAR / 20NG, --zero for ECtHR.

Each run saves logs.json (F1, timing, model size, hardware) and predictions.txt in
the same format as their --save_k_predictions, so length_analysis.py can read it.
Run sbert_features.py first to make the features.
"""
import argparse
import datetime
import os
import sys
from math import ceil

import numpy as np
import scipy.sparse as sparse

from common import dump_json, hardware_info, read_lml, timer

LIBLINEAR = {"svm": "-s 2", "lr": "-s 0"}  # L2-reg L2-loss SVM / L2-reg logistic regression


def load_features(features_dir, dataset, model_tag, split):
    stem = os.path.join(features_dir, f"{dataset}__{model_tag}__{split}")
    import json

    feats = np.load(stem + ".npy")
    with open(stem + ".meta.json") as f:
        meta = json.load(f)
    return feats, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True, help="path to text_classification_baseline_code")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--dataset", help="default: data-dir basename")
    ap.add_argument("--features-dir", default="features")
    ap.add_argument("--model-tag", default="all-MiniLM-L6-v2", help="short model name used by sbert_features.py")
    ap.add_argument("--classifier", choices=["svm", "lr"], required=True)
    ap.add_argument("--technique", choices=["1vsrest", "thresholding", "cost_sensitive"], default="1vsrest")
    ap.add_argument("--C", type=float, default=1.0, help="liblinear -c (default 1, like Lin et al.)")
    ap.add_argument("--multi-class", action="store_true")
    ap.add_argument("--zero", action="store_true")
    ap.add_argument("--out-dir", default="runs_sbert")
    ap.add_argument("--save-k", type=int, default=100, help="top-k scores saved per test doc (use >= #labels)")
    ap.add_argument("--eval-batch-size", type=int, default=256)
    args = ap.parse_args()

    sys.path.insert(0, args.repo)
    import libmultilabel.linear as linear
    from sklearn.preprocessing import MultiLabelBinarizer

    np.random.seed(1337)  # same seed as their configs
    dataset = args.dataset or os.path.basename(os.path.normpath(args.data_dir))
    times = {}

    # ---- data -----------------------------------------------------------
    train_labels, _ = read_lml(os.path.join(args.data_dir, "train.txt"))
    test_labels, _ = read_lml(os.path.join(args.data_dir, "test.txt"))
    xtr, meta_tr = load_features(args.features_dir, dataset, args.model_tag, "train")
    xte, meta_te = load_features(args.features_dir, dataset, args.model_tag, "test")
    assert len(xtr) == len(train_labels) and len(xte) == len(test_labels), "features/labels row mismatch"

    binarizer = MultiLabelBinarizer(sparse_output=True)  # classes from train only, like Preprocessor
    binarizer.fit(train_labels)
    ytr = binarizer.transform(train_labels).astype("d")
    yte = binarizer.transform(test_labels).astype("d")
    xtr, xte = sparse.csr_matrix(xtr), sparse.csr_matrix(xte)

    # ---- train ----------------------------------------------------------
    options = f"{LIBLINEAR[args.classifier]} -B 1 -e 0.0001 -c {args.C} -q"
    train_fn = {
        "1vsrest": linear.train_1vsrest,
        "thresholding": linear.train_thresholding,
        "cost_sensitive": linear.train_cost_sensitive,
    }[args.technique]
    with timer(times, "train_seconds"):
        model = train_fn(ytr, xtr, options)

    # ---- test (mirrors linear_trainer.linear_test) ----------------------
    metrics = linear.get_metrics(0, ["Micro-F1", "Macro-F1"], yte.shape[1], args.zero, args.multi_class)
    n = xte.shape[0]
    k = min(args.save_k, yte.shape[1])
    top_idx = np.zeros((n, k), dtype="i")
    top_score = np.zeros((n, k), dtype="d")
    n_correct = 0
    with timer(times, "predict_seconds"):
        for i in range(ceil(n / args.eval_batch_size)):
            sl = np.s_[i * args.eval_batch_size : (i + 1) * args.eval_batch_size]
            preds = linear.predict_values(model, xte[sl])
            target = yte[sl].toarray()
            metrics.update(preds, target)
            if args.multi_class:
                n_correct += int((preds.argmax(1) == target.argmax(1))[target.sum(1) > 0].sum())
            order = np.argsort(-preds, axis=1)[:, :k]
            top_idx[sl] = order
            top_score[sl] = np.take_along_axis(preds, order, axis=1)
    result = metrics.compute()

    # ---- save -----------------------------------------------------------
    stamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
    run = f"{dataset}_sbert-{args.model_tag}_{args.classifier}_{args.technique}_{stamp}"
    run_dir = os.path.join(args.out_dir, run)
    os.makedirs(run_dir, exist_ok=True)
    classes = binarizer.classes_
    with open(os.path.join(run_dir, "predictions.txt"), "w") as f:
        for idx, sc in zip(top_idx, top_score):
            f.write(" ".join(f"{classes[j]}:{s:.4}" for j, s in zip(idx, sc)) + "\n")

    feat_secs = meta_tr["feature_seconds"] + meta_te["feature_seconds"]
    log = {
        "run": run,
        "dataset": dataset,
        "representation": f"sbert:{args.model_tag}",
        "classifier": args.classifier,
        "technique": args.technique,
        "liblinear_options": options,
        "multi_class": args.multi_class,
        "zero": args.zero,
        "test": [{k_: float(v) for k_, v in result.items()}],  # list, same shape as their logs.json
        "test_percent": {k_: round(100 * float(v), 2) for k_, v in result.items()},
        "accuracy_percent": round(100 * n_correct / n, 2) if args.multi_class else None,
        "feature_seconds": feat_secs,
        "train_seconds": times["train_seconds"],
        "predict_seconds": times["predict_seconds"],
        "total_seconds": feat_secs + times["train_seconds"] + times["predict_seconds"],
        "n_parameters": int(model["weights"].size),
        "model_size_mb": round(model["weights"].nbytes / 1e6, 3),
        "n_train": int(xtr.shape[0]),
        "n_test": int(n),
        "n_features": int(xtr.shape[1]),
        "feature_hardware": meta_tr["hardware"],
        "feature_device": meta_tr["device"],
        "train_hardware": hardware_info(),
    }
    dump_json(os.path.join(run_dir, "logs.json"), log)
    print(f"\n{run}")
    print(f"  Micro-F1 {log['test_percent']['Micro-F1']}   Macro-F1 {log['test_percent']['Macro-F1']}")
    if log["accuracy_percent"] is not None:
        print(f"  Accuracy {log['accuracy_percent']}")
    print(f"  features {feat_secs:.0f}s  train {times['train_seconds']:.1f}s  model {log['model_size_mb']} MB")
    print(f"  saved to {run_dir}")


if __name__ == "__main__":
    main()
