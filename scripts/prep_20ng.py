"""Get 20 Newsgroups into LibMultiLabel format, at full length and truncated.

Run this from the root of Lin et al.'s repo so the files land next to data_linear/ and config/:

    python prep_20ng.py                    # 64, 128, 256 and 512 token versions
    python prep_20ng.py --lengths 64 128   # only some of them

Writes
    data_linear/20ng/{train,test}.txt       full documents
    data_linear/20ng_t64/{train,test}.txt   first 64 BERT tokens of every document (also t128, t256, t512)
    config/<dataset>/l2svm.yml, l2lr.yml    same settings as their l2svm.yml, plus a logistic regression one
    run_20ng.sh                             runs every dataset with the SVM and logistic regression

We use scikit-learn's default settings, so the metadata (headers, footers, quotes) is kept,
which is what Lin et al. did. Whitespace is cleaned the same way as their generate_data.py.
20 Newsgroups only comes with train and test, so there is no validation set to merge.
"""
import argparse
import os

from common import Tokenizer, normalize_ws, write_lml

LENGTHS = [64, 128, 256, 512]

CONFIG_TMPL = """# data
data_dir: {data_dir}
data_name: {name}

# train
seed: 1337
linear: true
liblinear_options: "{opts}"
linear_technique: 1vsrest

# eval
eval_batch_size: 256
monitor_metrics: [Micro-F1, Macro-F1]
metric_threshold: 0
multi_class: true
save_k_predictions: 20

data_format: txt
"""

# -s 2: L2-regularised L2-loss SVM (Lin et al.'s setting); -s 0: L2-regularised logistic regression
CLASSIFIERS = {
    "l2svm": "-s 2 -B 1 -e 0.0001 -q",
    "l2lr": "-s 0 -B 1 -e 0.0001 -q",
}


def load_20ng():
    """Default sklearn load: remove=() keeps headers, footers and quotes."""
    from sklearn.datasets import fetch_20newsgroups

    out = {}
    for split in ("train", "test"):
        d = fetch_20newsgroups(subset=split)  # defaults on purpose
        out[split] = ([str(y) for y in d.target], [normalize_ws(t) for t in d.data])
        names = d.target_names
    return out, names


def build(data, label_names, out_dir, config_dir, lengths, tokenizer, script_path=None):
    """data: {"train": (labels, texts), "test": (labels, texts)}. Returns list of dataset names."""
    names = []

    def emit(name, split_data):
        for split, (labels, texts) in split_data.items():
            write_lml(os.path.join(out_dir, name, f"{split}.txt"), labels, texts)
        for clf, opts in CLASSIFIERS.items():
            cfg = os.path.join(config_dir, name, f"{clf}.yml")
            os.makedirs(os.path.dirname(cfg), exist_ok=True)
            with open(cfg, "w") as f:
                f.write(CONFIG_TMPL.format(data_dir=os.path.join(out_dir, name), name=name, opts=opts))
        names.append(name)

    emit("20ng", data)
    for n in lengths:
        trunc = {s: (lab, tokenizer.truncate(txt, n)) for s, (lab, txt) in data.items()}
        emit(f"20ng_t{n}", trunc)

    if label_names is not None:
        with open(os.path.join(out_dir, "20ng", "label_names.txt"), "w") as f:
            for i, n in enumerate(label_names):
                f.write(f"{i}\t{n}\n")
    return names


def write_run_script(path, names):
    lines = ["#!/bin/bash", "# Run from the root of text_classification_baseline_code.", "set -e", ""]
    lines.append("for d in " + " ".join(names) + "; do")
    lines.append("  for clf in l2svm l2lr; do")
    lines.append("    python3 main.py --config config/$d/$clf.yml --linear_technique 1vsrest")
    lines.append("  done")
    lines.append("  # Lin et al.'s two extra techniques, SVM only (as in the proposal)")
    lines.append("  python3 main.py --config config/$d/l2svm.yml --linear_technique thresholding")
    lines.append("  python3 main.py --config config/$d/l2svm.yml --linear_technique cost_sensitive")
    lines.append("done")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    os.chmod(path, 0o755)


def summarize(out_dir, names):
    print(f"{'dataset':<12} {'train':>7} {'test':>7} {'empty docs':>11}")
    for n in names:
        counts, empties = [], 0
        for split in ("train", "test"):
            with open(os.path.join(out_dir, n, f"{split}.txt"), encoding="utf-8") as f:
                rows = [l.rstrip("\n").partition("\t")[2] for l in f]
            counts.append(len(rows))
            empties += sum(1 for r in rows if not r.strip())
        print(f"{n:<12} {counts[0]:>7} {counts[1]:>7} {empties:>11}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="data_linear")
    ap.add_argument("--config-dir", default="config")
    ap.add_argument("--lengths", type=int, nargs="*", default=LENGTHS)
    ap.add_argument(
        "--tokenizer",
        default="bert-base-uncased",
        help="Tokenizer used to count tokens for truncation ('whitespace' for words).",
    )
    ap.add_argument("--run-script", default="run_20ng.sh")
    args = ap.parse_args()

    data, label_names = load_20ng()
    tok = Tokenizer(args.tokenizer)
    names = build(data, label_names, args.out_dir, args.config_dir, args.lengths, tok)
    write_run_script(args.run_script, names)
    summarize(args.out_dir, names)
    print(f"\nWrote configs to {args.config_dir}/ and {args.run_script}")


if __name__ == "__main__":
    main()
