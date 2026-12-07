"""Micro-F1 and macro-F1 by document length, using saved test predictions.

    python length_analysis.py --test-file data_linear/scotus/test.txt --multi-class \\
        --pred svm=runs/scotus_l2svm_.../predictions.txt \\
        --pred sbert=runs_sbert/scotus_sbert-..._svm_1vsrest_.../predictions.txt \\
        --out length_scotus.csv

Works on predictions from Lin et al.'s main.py (run with --save_k_predictions) and from
train_sbert.py. Line i of a predictions file has to be test document i.

Test documents are grouped by BERT token count: under 512, 512 to 2000, and 2000+.
A document is predicted as (same rule as their metric code):
  multi-class: the class with the highest score
  multi-label: every class with a score above 0
--multi-class and --zero mean the same as in run_experiments.sh.

Output columns: group size, micro/macro F1, micro precision/recall, and macro_f1_present.
macro_f1 divides by all classes, so a class missing from a small group counts as 0.
macro_f1_present only averages over classes that show up in that group, which is
easier to read when a group is small. The "all" row should match the run's logs.json
and the script prints that check when it finds the log.
"""
import argparse
import csv
import json
import os

import numpy as np

from common import Tokenizer, read_lml


def parse_predictions(path):
    """-> list of dict(class -> score), one per line."""
    rows = []
    with open(path) as f:
        for line in f:
            d = {}
            for tok in line.split():
                cls, _, score = tok.rpartition(":")
                d[cls] = float(score)
            rows.append(d)
    return rows


def build_matrices(gold, preds, multi_class, zero):
    """Binary gold (Y) and prediction (P) matrices over the classes in the predictions."""
    classes = sorted({c for d in preds for c in d})
    idx = {c: i for i, c in enumerate(classes)}
    n, C = len(preds), len(classes)
    Y = np.zeros((n, C), dtype=bool)
    P = np.zeros((n, C), dtype=bool)
    for r, (g, d) in enumerate(zip(gold, preds)):
        for c in g:
            if c in idx:  # labels never seen in training are dropped, as in their binarizer
                Y[r, idx[c]] = True
        if multi_class:
            P[r, idx[max(d, key=d.get)]] = True
        else:
            for c, s in d.items():
                if s > 0:
                    P[r, idx[c]] = True
    if zero:  # ECtHR: no-label cases become an extra class (Chalkidis et al. evaluation)
        Y = np.hstack([Y, ~Y.any(axis=1, keepdims=True)])
        P = np.hstack([P, ~P.any(axis=1, keepdims=True)])
    return Y, P, classes


def f1_scores(Y, P):
    tp = (Y & P).sum(0).astype(float)
    fp = (~Y & P).sum(0).astype(float)
    fn = (Y & ~P).sum(0).astype(float)
    denom = 2 * tp + fp + fn
    with np.errstate(divide="ignore", invalid="ignore"):
        per_class = np.where(denom > 0, 2 * tp / denom, np.nan)
        micro = 2 * tp.sum() / denom.sum() if denom.sum() > 0 else 0.0
    macro = np.nansum(per_class) / Y.shape[1]
    present = ~np.isnan(per_class)
    macro_present = per_class[present].mean() if present.any() else float("nan")
    precision = tp.sum() / max(tp.sum() + fp.sum(), 1)
    recall = tp.sum() / max(tp.sum() + fn.sum(), 1)
    return micro, macro, macro_present, precision, recall


def group_labels(edges):
    labs = [f"<{edges[0]}"]
    labs += [f"{a}-{b}" for a, b in zip(edges[:-1], edges[1:])]
    labs += [f"{edges[-1]}+"]
    return labs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-file", required=True)
    ap.add_argument("--pred", action="append", required=True, help="[NAME=]predictions.txt (repeatable)")
    ap.add_argument("--multi-class", action="store_true")
    ap.add_argument("--zero", action="store_true")
    ap.add_argument("--tokenizer", default="bert-base-uncased", help="'whitespace' to count words instead")
    ap.add_argument("--edges", type=int, nargs="+", default=[512, 2000])
    ap.add_argument("--dataset", help="label for the output (default: test-file parent folder)")
    ap.add_argument("--out", default="length_analysis.csv")
    args = ap.parse_args()

    dataset = args.dataset or os.path.basename(os.path.dirname(os.path.abspath(args.test_file)))
    gold, texts = read_lml(args.test_file)
    tokens = Tokenizer(args.tokenizer).count(texts)
    edges = args.edges
    group_of = np.digitize(tokens, edges)  # 0: <e0, 1: e0..e1, ..., len(edges): >=last
    labels = group_labels(edges)

    rows = []
    for spec in args.pred:
        name, _, path = spec.rpartition("=")
        path = path or spec
        name = name or os.path.basename(os.path.dirname(os.path.abspath(path)))
        preds = parse_predictions(path)
        if len(preds) != len(gold):
            raise SystemExit(f"{path}: {len(preds)} prediction lines but {len(gold)} test docs")
        Y, P, classes = build_matrices(gold, preds, args.multi_class, args.zero)
        if min(len(d) for d in preds) < len(classes):
            print(f"[warn] {name}: some lines list fewer classes than exist ({len(classes)}); "
                  "re-run with --save_k_predictions >= number of classes")

        for g_name, mask in [("all", np.ones(len(gold), bool))] + [
            (lab, group_of == i) for i, lab in enumerate(labels)
        ]:
            n = int(mask.sum())
            if n == 0:
                rows.append(dict(dataset=dataset, run=name, group=g_name, n_docs=0))
                continue
            micro, macro, macro_p, prec, rec = f1_scores(Y[mask], P[mask])
            rows.append(
                dict(dataset=dataset, run=name, group=g_name, n_docs=n,
                     share_pct=round(100 * n / len(gold), 1),
                     micro_f1=round(100 * micro, 2), macro_f1=round(100 * macro, 2),
                     macro_f1_present=round(100 * macro_p, 2),
                     micro_precision=round(100 * prec, 2), micro_recall=round(100 * rec, 2))
            )

        log = os.path.join(os.path.dirname(os.path.abspath(path)), "logs.json")
        if os.path.exists(log):
            with open(log) as f:
                t = json.load(f).get("test")
            t = t[-1] if isinstance(t, list) else t
            if t and "Micro-F1" in t:
                mine = next(r for r in rows if r["run"] == name and r["group"] == "all")
                print(f"[check] {name}: logs.json micro/macro = {100*t['Micro-F1']:.2f}/{100*t['Macro-F1']:.2f}"
                      f"   recomputed = {mine['micro_f1']}/{mine['macro_f1']}")

    fields = ["dataset", "run", "group", "n_docs", "share_pct", "micro_f1", "macro_f1", "macro_f1_present",
              "micro_precision", "micro_recall"]
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    print(f"\n{dataset}: token counts min/median/max = {tokens.min()}/{int(np.median(tokens))}/{tokens.max()}")
    print(f"{'run':<28}{'group':<10}{'n':>6}{'micro':>8}{'macro':>8}{'macro*':>8}")
    for r in rows:
        if r["n_docs"] == 0:
            print(f"{r['run']:<28}{r['group']:<10}{0:>6}{'-':>8}{'-':>8}{'-':>8}")
        else:
            print(f"{r['run']:<28}{r['group']:<10}{r['n_docs']:>6}{r['micro_f1']:>8}{r['macro_f1']:>8}{r['macro_f1_present']:>8}")
    print("\nmacro* = macro_f1_present (only classes that occur in the group). Saved:", args.out)


if __name__ == "__main__":
    main()
