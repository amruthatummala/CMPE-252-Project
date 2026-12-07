"""Dataset statistics for the "does anything predict the BERT gap?" analysis.

    python dataset_stats.py --data data_linear/ecthr_a data_linear/scotus \\
        data_linear/ledgar data_linear/20ng --out dataset_stats.csv

For each dataset (train and test together) it reports the number of documents and labels,
average and median words, average BERT tokens, the share of documents over 512 tokens,
labels per document, the share with no label, and how big the most common label is.

To also get the gap table, pass --results with a CSV of dataset,model,micro_f1,macro_f1.
The model name "bert" is the published BERT score and "longformer" is ignored here; every other row is one of our linear runs.
The gap is BERT minus our best linear score on each dataset (positive means BERT is ahead).
There are only a few datasets, so this is a table to look at and not a regression.
published_bert.csv has the BERT numbers from Lin et al.'s README to start from.
"""
import argparse
import csv
import os
from collections import Counter

import numpy as np

from common import Tokenizer, read_lml


def dataset_name(path):
    return os.path.basename(os.path.normpath(path))


def stats_for(path, tokenizer):
    tr_lab, tr_txt = read_lml(os.path.join(path, "train.txt"))
    te_lab, te_txt = read_lml(os.path.join(path, "test.txt"))
    labels, texts = tr_lab + te_lab, tr_txt + te_txt
    words = np.array([len(t.split()) for t in texts])
    row = {
        "dataset": dataset_name(path),
        "n_train": len(tr_txt),
        "n_test": len(te_txt),
        "n_labels": len({c for l in tr_lab for c in l}),
        "avg_words": round(float(words.mean()), 1),
        "median_words": int(np.median(words)),
        "labels_per_doc": round(float(np.mean([len(l) for l in labels])), 2),
        "pct_no_label": round(100 * float(np.mean([len(l) == 0 for l in labels])), 1),
    }
    counts = Counter(c for l in labels for c in l)
    total = sum(counts.values())
    row["top_label_share_pct"] = round(100 * max(counts.values()) / total, 1) if total else 0.0
    if tokenizer is not None:
        tok = tokenizer.count(texts)
        row["avg_tokens"] = round(float(tok.mean()), 1)
        row["pct_over_512_tokens"] = round(100 * float(np.mean(tok > 512)), 1)
    return row


def read_results(path):
    best = {}
    bert = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if not r.get("micro_f1"):
                continue
            ds, model = r["dataset"], r["model"].strip().lower()
            mi, ma = float(r["micro_f1"]), float(r["macro_f1"])
            if model == "bert":
                bert[ds] = (mi, ma)
            elif model == "longformer":
                continue  # published number, not one of our linear runs
            else:
                b = best.setdefault(ds, [mi, ma])
                b[0], b[1] = max(b[0], mi), max(b[1], ma)
    return bert, best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True, help="dataset folders with train.txt/test.txt")
    ap.add_argument("--tokenizer", default="bert-base-uncased", help="'whitespace' to skip BERT tokens")
    ap.add_argument("--results", help="CSV: dataset,model,micro_f1,macro_f1 (model 'bert' = published BERT)")
    ap.add_argument("--out", default="dataset_stats.csv")
    args = ap.parse_args()

    tok = Tokenizer(args.tokenizer) if args.tokenizer != "whitespace" else None
    rows = [stats_for(p, tok) for p in args.data]

    if args.results:
        bert, best = read_results(args.results)
        for r in rows:
            ds = r["dataset"]
            if ds in bert and ds in best:
                r["bert_micro"], r["bert_macro"] = bert[ds]
                r["best_linear_micro"], r["best_linear_macro"] = best[ds]
                r["gap_micro"] = round(bert[ds][0] - best[ds][0], 2)
                r["gap_macro"] = round(bert[ds][1] - best[ds][1], 2)

    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    for r in rows:
        print(f"\n== {r['dataset']}")
        for k, v in r.items():
            if k != "dataset":
                print(f"  {k:<22}{v}")
    if args.results:
        have = [r for r in rows if "gap_micro" in r]
        if have:
            print("\nBERT minus best linear (positive = BERT ahead), sorted by avg words:")
            print(f"{'dataset':<14}{'avg_words':>10}{'n_labels':>9}{'gap_micro':>10}{'gap_macro':>10}")
            for r in sorted(have, key=lambda r: r["avg_words"]):
                print(f"{r['dataset']:<14}{r['avg_words']:>10}{r['n_labels']:>9}{r['gap_micro']:>10}{r['gap_macro']:>10}")
        missing = [r["dataset"] for r in rows if "gap_micro" not in r]
        if missing:
            print(f"\n(no BERT/linear pair for: {', '.join(missing)})")
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
