# Extra experiments: Sentence-BERT features, length analysis, dataset statistics

These scripts build on the code from Lin et al. (2023) and use its `libmultilabel.linear`
training and F1 code, so our scores are computed the same way as in the TF-IDF runs.
Run everything from the root of the repo.

## Setup

```bash
pip install liblinear-multicore scikit-learn pandas scipy pyyaml tqdm datasets transformers sentence-transformers
bash generate_data.sh linear                 # makes data_linear/{ecthr_a,scotus,ledgar,...}
python generate_20newsgroups.py              # makes data_linear/20_newsgroups
```

## 1. 20 Newsgroups truncation

```bash
python truncate_20newsgroups.py              # makes data_linear/20_newsgroups_64 ... _512
bash run_truncation.sh                       # SVM (3 methods) and logistic regression on each length
```

## 2. Sentence-BERT features

```bash
python scripts/sbert_features.py --data-dir data_linear/20_newsgroups
python scripts/train_sbert.py --data-dir data_linear/20_newsgroups --classifier svm --multi-class
python scripts/train_sbert.py --data-dir data_linear/20_newsgroups --classifier lr --multi-class
```

Use `--multi-class` for scotus, ledgar and 20_newsgroups, and `--zero` for ecthr_a (same as `run_experiments.sh`).
`--technique thresholding` or `cost_sensitive` also works for the SVM. Each document is split into chunks and the
chunk vectors are averaged. On a CPU this is slow (about 2 hours for 20 Newsgroups on 2 cores), and `--max-chunks 40`
limits the chunks per document. The features are saved in `features/`, and each run saves
`runs_sbert/<run>/logs.json` (F1, times, model size, hardware) and `predictions.txt`.

## 3. Results by document length

```bash
python scripts/length_analysis.py --test-file data_linear/scotus/test.txt --multi-class \
  --pred svm=runs/scotus_l2svm_.../predictions.txt --out length_scotus.csv
```

Groups are under 512, 512 to 2000, and 2000+ BERT tokens. It prints the number of documents, micro-F1 and macro-F1 in each
group, and a `[check]` line that compares the recomputed scores with the run's `logs.json`. The runs from `main.py` need
`--save_k_predictions` equal to the number of classes (10 for ecthr_a, 13 for scotus, 100 for ledgar, 20 for 20_newsgroups).

## 4. Dataset statistics

```bash
python scripts/dataset_stats.py --data data_linear/ecthr_a data_linear/scotus data_linear/ledgar data_linear/20_newsgroups \
  --results results.csv
```

`results.csv` has the columns `dataset,model,micro_f1,macro_f1`. Start from `published_bert.csv` and add one row per run of ours.
It prints BERT minus our best linear score for each dataset next to the statistics.
