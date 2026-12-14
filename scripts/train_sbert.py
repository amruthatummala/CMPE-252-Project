# Train a linear SVM or logistic regression on the Sentence-BERT features (run sbert_features.py first).
# Usage: python scripts/train_sbert.py --repo . --data-dir data_linear/20_newsgroups --classifier svm --multi-class
# It uses the training and metric code from libmultilabel, so the F1 scores are computed
# the same way as in the TF-IDF runs. Use --multi-class for scotus, ledgar and 20_newsgroups,
# and --zero for ecthr_a (same as run_experiments.sh).
import argparse
import datetime
import json
import os
import platform
import sys
import time

import numpy as np
import scipy.sparse as sparse

from common import read_data


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', default='.', help='folder with libmultilabel')
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--model-tag', default='all-MiniLM-L6-v2', help='model name used by sbert_features.py')
    parser.add_argument('--classifier', choices=['svm', 'lr'], required=True)
    parser.add_argument('--technique', choices=['1vsrest', 'thresholding', 'cost_sensitive'], default='1vsrest')
    parser.add_argument('--multi-class', action='store_true')
    parser.add_argument('--zero', action='store_true')
    args = parser.parse_args()
    return args


def load_features(dataset, model_tag, split):
    path = f'features/{dataset}__{model_tag}__{split}'
    with open(path + '.meta.json') as f:
        meta = json.load(f)
    return np.load(path + '.npy'), meta


def main():
    args = get_args()
    sys.path.insert(0, args.repo)
    import libmultilabel.linear as linear
    from sklearn.preprocessing import MultiLabelBinarizer

    np.random.seed(1337)  # same seed as the configs
    dataset = os.path.basename(os.path.normpath(args.data_dir))

    train_labels, _ = read_data(os.path.join(args.data_dir, 'train.txt'))
    test_labels, _ = read_data(os.path.join(args.data_dir, 'test.txt'))
    x_train, train_meta = load_features(dataset, args.model_tag, 'train')
    x_test, test_meta = load_features(dataset, args.model_tag, 'test')
    binarizer = MultiLabelBinarizer(sparse_output=True)  # the classes come from the training set only
    binarizer.fit(train_labels)
    y_train = binarizer.transform(train_labels).astype('d')
    y_test = binarizer.transform(test_labels).astype('d')
    x_train, x_test = sparse.csr_matrix(x_train), sparse.csr_matrix(x_test)

    options = '-s 2 -B 1 -e 0.0001 -c 1 -q' if args.classifier == 'svm' else '-s 0 -B 1 -e 0.0001 -c 1 -q'
    train_fn = {
        '1vsrest': linear.train_1vsrest,
        'thresholding': linear.train_thresholding,
        'cost_sensitive': linear.train_cost_sensitive,
    }[args.technique]
    start_time = time.time()
    model = train_fn(y_train, x_train, options)
    train_seconds = time.time() - start_time

    start_time = time.time()
    scores = linear.predict_values(model, x_test)
    predict_seconds = time.time() - start_time
    target = y_test.toarray()
    metrics = linear.get_metrics(0, ['Micro-F1', 'Macro-F1'], target.shape[1], args.zero, args.multi_class)
    metrics.update(scores, target)
    result = {key: float(value) for key, value in metrics.compute().items()}

    # save the scores of every class, in the same format as --save_k_predictions in main.py
    run_name = f'{dataset}_sbert-{args.model_tag}_{args.classifier}_{args.technique}_{datetime.datetime.now():%Y%m%d%H%M%S}'
    run_dir = os.path.join('runs_sbert', run_name)
    os.makedirs(run_dir)
    classes = binarizer.classes_
    order = np.argsort(-scores, axis=1)
    with open(os.path.join(run_dir, 'predictions.txt'), 'w') as f:
        for row, indices in enumerate(order):
            f.write(' '.join(f'{classes[j]}:{scores[row, j]:.4}' for j in indices) + '\n')

    feature_seconds = train_meta['feature_seconds'] + test_meta['feature_seconds']
    log = {
        'run': run_name,
        'dataset': dataset,
        'classifier': args.classifier,
        'technique': args.technique,
        'liblinear_options': options,
        'test': [result],
        'feature_seconds': feature_seconds,
        'train_seconds': train_seconds,
        'predict_seconds': predict_seconds,
        'total_seconds': feature_seconds + train_seconds + predict_seconds,
        'n_features': int(x_train.shape[1]),
        'n_parameters': int(model['weights'].size),
        'model_size_mb': round(model['weights'].nbytes / 1e6, 3),
        'feature_hardware': train_meta['hardware'],
        'train_hardware': {'platform': platform.platform(), 'cpu_count': os.cpu_count()},
    }
    with open(os.path.join(run_dir, 'logs.json'), 'w') as f:
        json.dump(log, f, indent=2)

    print(f'\n{run_name}')
    print(f"  Micro-F1 {100 * result['Micro-F1']:.2f}   Macro-F1 {100 * result['Macro-F1']:.2f}")
    print(f'  features {feature_seconds:.0f}s  train {train_seconds:.1f}s  model {log["model_size_mb"]} MB')
    print(f'  saved to {run_dir}')


if __name__ == '__main__':
    main()
