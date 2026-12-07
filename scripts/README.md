# Extra experiments: Sentence-BERT features, 20 Newsgroups, length analysis, dataset stats

These scripts build on the code from Lin et al. (2023), `text_classification_baseline_code`, and
use its `libmultilabel.linear` training and F1 code, so our scores are computed the same way as
the TF-IDF runs. Run everything from the root of that repo.

## Setup

```bash
git clone https://github.com/JamesLYC88/text_classification_baseline_code
cd text_classification_baseline_code
pip install liblinear-multicore scikit-learn pandas scipy pyyaml tqdm datasets \
            transformers sentence-transformers
bash generate_data.sh linear     # makes data_linear/{ecthr_a,scotus,ledgar,...}
P=/path/to/these/scripts
```

The linear experiments do not need the pinned torch / Python 3.8 versions from their requirements.

## 1. 20 Newsgroups truncation

Your partner's `generate_20newsgroups.py` makes the full 20 Newsgroups data. The files in `repo_files/`
cut it down to the first 64 / 128 / 256 / 512 BERT tokens (train and test), and run the classifiers on each:

```bash
python truncate_20newsgroups.py     # makes data_linear/20_newsgroups_64 ... _512
bash run_truncation.sh              # SVM (1vsrest, thresholding, cost_sensitive) and logistic regression
```

The labels stay the same, so any change in score comes from the length. `prep_20ng.py` in this folder is
my older version that does everything itself; it is not needed any more.

## 2. Sentence-BERT features

```bash
python $P/sbert_features.py --data-dir data_linear/scotus
python $P/train_sbert.py --repo . --data-dir data_linear/scotus --classifier svm --multi-class
python $P/train_sbert.py --repo . --data-dir data_linear/scotus --classifier lr  --multi-class
```

Use `--multi-class` for scotus, ledgar and 20_newsgroups, and `--zero` for ecthr_a (same as `run_experiments.sh`).
`--technique thresholding` or `cost_sensitive` also works for the SVM. The default encoder is
`all-MiniLM-L6-v2` because it is fast on CPU. Change it with `--model` and pass its short name as
`--model-tag`. Long documents are split into chunks and the chunk vectors are averaged. If SCOTUS is
too slow on Colab's CPU, `--max-chunks 40` caps the chunks per document (mention this in the report).

Each run's `logs.json` has micro/macro-F1, feature / train / predict / total time, model size,
number of parameters and the hardware, which are the things the proposal says to record.

## 3. Results by document length

```bash
python $P/length_analysis.py --test-file data_linear/scotus/test.txt --multi-class \
  --pred svm=runs/scotus_l2svm_.../predictions.txt \
  --pred sbert=runs_sbert/scotus_sbert-..._svm_1vsrest_.../predictions.txt --out length_scotus.csv
```

Groups are under 512, 512 to 2000, and 2000+ BERT tokens. The output has the number of test documents
in each group, micro-F1, macro-F1, and micro precision / recall. It also prints a check against the
run's own `logs.json`, which should match. For small groups use `macro_f1_present`, which only
averages over classes that appear in the group.

The runs from Lin et al.'s `main.py` have to save their predictions, and `--save_k_predictions` has
to equal the number of classes: 10 for ecthr_a, 14 for scotus, 100 for ledgar, 20 for 20_newsgroups.
Their code crashes when it is bigger than the number of classes, and a bare `--save_k_predictions`
means 100.

## 4. Dataset statistics

```bash
python $P/dataset_stats.py --data data_linear/ecthr_a data_linear/scotus data_linear/ledgar data_linear/20_newsgroups \
  --results results.csv
```

`results.csv` has the columns `dataset,model,micro_f1,macro_f1`. Start from `published_bert.csv`
(model `bert`) and add one row per run of ours. The script then prints BERT minus our best linear
score for each dataset next to the statistics. The BERT row for 20_newsgroups is empty because it is not in
the README of Lin et al., so it has to come from their appendix. We have no published Longformer
numbers in the file yet.

## Testing

`python smoke_test.py --repo .` runs all the scripts on small made-up data, with no downloads.

I wrote these without access to LexGLUE, the 20 Newsgroups download or the Hugging Face models, so
those parts (the real data, the MiniLM weights and the BERT tokenizer) have not been run yet.
