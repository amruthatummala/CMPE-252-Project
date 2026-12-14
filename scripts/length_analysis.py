# Micro-F1 and macro-F1 by document length, from saved test predictions.
# Usage: python scripts/length_analysis.py --test-file data_linear/scotus/test.txt --multi-class \
#          --pred svm=runs/scotus_l2svm_.../predictions.txt --out length_scotus.csv
# The predictions come from main.py (with --save_k_predictions, which must equal the number of
# classes) or from train_sbert.py. Line i of a predictions file is test document i.
# Documents are grouped by BERT token count: under 512, 512 to 2000, and 2000+.
# Multi-class: the highest scoring class is the prediction. Multi-label: every class with score > 0.
# --multi-class and --zero mean the same as in run_experiments.sh.
# macro_f1 divides by all classes, so a class missing from a small group counts as 0.
# macro_f1_present only averages over the classes that appear in the group.
import argparse
import csv
import json
import os

import numpy as np

from common import count_tokens, read_data

GROUPS = ['<512', '512-2000', '2000+']


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--test-file', required=True)
    parser.add_argument('--pred', action='append', required=True, help='name=predictions.txt (can be repeated)')
    parser.add_argument('--multi-class', action='store_true')
    parser.add_argument('--zero', action='store_true')
    parser.add_argument('--tokenizer', default='bert-base-uncased', help="'whitespace' counts words instead")
    parser.add_argument('--out', default='length_analysis.csv')
    args = parser.parse_args()
    return args


def read_predictions(path):
    # each line is "class:score class:score ...", one dict per test document
    predictions = []
    with open(path) as f:
        for line in f:
            scores = {}
            for item in line.split():
                label, _, score = item.rpartition(':')
                scores[label] = float(score)
            predictions.append(scores)
    return predictions


def get_matrices(gold_labels, predictions, multi_class, zero):
    classes = sorted({label for scores in predictions for label in scores})
    index = {label: i for i, label in enumerate(classes)}
    gold = np.zeros((len(predictions), len(classes)), dtype=bool)
    pred = np.zeros((len(predictions), len(classes)), dtype=bool)
    for row, (labels, scores) in enumerate(zip(gold_labels, predictions)):
        for label in labels:
            if label in index:  # labels not in the training set are dropped, like in main.py
                gold[row, index[label]] = True
        if multi_class:
            pred[row, index[max(scores, key=scores.get)]] = True
        else:
            for label, score in scores.items():
                if score > 0:
                    pred[row, index[label]] = True
    if zero:  # documents with no label count as one extra class
        gold = np.hstack([gold, ~gold.any(axis=1, keepdims=True)])
        pred = np.hstack([pred, ~pred.any(axis=1, keepdims=True)])
    return gold, pred


def get_f1(gold, pred):
    tp = (gold & pred).sum(axis=0).astype(float)
    fp = (~gold & pred).sum(axis=0)
    fn = (gold & ~pred).sum(axis=0)
    total = 2 * tp + fp + fn
    micro = 2 * tp.sum() / total.sum()
    per_class = np.where(total > 0, 2 * tp / np.maximum(total, 1), np.nan)
    macro = np.nansum(per_class) / gold.shape[1]
    macro_present = np.nanmean(per_class)
    return micro, macro, macro_present


def main():
    args = get_args()
    gold_labels, texts = read_data(args.test_file)
    tokens = count_tokens(texts, args.tokenizer)
    group_ids = np.digitize(tokens, [512, 2000])
    dataset = os.path.basename(os.path.dirname(os.path.abspath(args.test_file)))

    rows = []
    for item in args.pred:
        name, _, path = item.rpartition('=')
        name = name or os.path.basename(os.path.dirname(os.path.abspath(path)))
        predictions = read_predictions(path)
        assert len(predictions) == len(gold_labels), f'{path}: {len(predictions)} lines but {len(gold_labels)} test documents'
        gold, pred = get_matrices(gold_labels, predictions, args.multi_class, args.zero)
        if min(len(scores) for scores in predictions) < gold.shape[1] - args.zero:
            print(f'[warn] {name}: some lines have fewer classes than exist, rerun with --save_k_predictions = number of classes')

        masks = [('all', np.ones(len(gold_labels), dtype=bool))] + [(g, group_ids == i) for i, g in enumerate(GROUPS)]
        for group, mask in masks:
            if mask.sum() == 0:
                rows.append({'dataset': dataset, 'run': name, 'group': group, 'n_docs': 0})
                continue
            micro, macro, macro_present = get_f1(gold[mask], pred[mask])
            rows.append({'dataset': dataset, 'run': name, 'group': group, 'n_docs': int(mask.sum()),
                         'micro_f1': round(100 * micro, 2), 'macro_f1': round(100 * macro, 2),
                         'macro_f1_present': round(100 * macro_present, 2)})

        # check that we get the same scores as the run itself
        log_path = os.path.join(os.path.dirname(os.path.abspath(path)), 'logs.json')
        if os.path.exists(log_path):
            with open(log_path) as f:
                logged = json.load(f)['test'][-1]
            ours = [r for r in rows if r['run'] == name and r['group'] == 'all'][0]
            print(f"[check] {name}: logs.json micro/macro = {100 * logged['Micro-F1']:.2f}/{100 * logged['Macro-F1']:.2f}"
                  f"   recomputed = {ours['micro_f1']}/{ours['macro_f1']}")

    fields = ['dataset', 'run', 'group', 'n_docs', 'micro_f1', 'macro_f1', 'macro_f1_present']
    with open(args.out, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print(f'\n{dataset}: token counts min/median/max = {tokens.min()}/{int(np.median(tokens))}/{tokens.max()}')
    print(f"{'run':<28}{'group':<10}{'n':>6}{'micro':>8}{'macro':>8}{'macro*':>8}")
    for r in rows:
        if r['n_docs'] == 0:
            print(f"{r['run']:<28}{r['group']:<10}{0:>6}{'-':>8}{'-':>8}{'-':>8}")
        else:
            print(f"{r['run']:<28}{r['group']:<10}{r['n_docs']:>6}{r['micro_f1']:>8}{r['macro_f1']:>8}{r['macro_f1_present']:>8}")
    print(f'\nmacro* = macro_f1_present (only the classes that occur in the group). Saved: {args.out}')


if __name__ == '__main__':
    main()
