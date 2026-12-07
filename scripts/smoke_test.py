"""Offline smoke test of every script, on synthetic data (no downloads, no GPU).

    python smoke_test.py --repo /path/to/text_classification_baseline_code

Builds a tiny local fast tokenizer and a fake sentence encoder so the real code paths
(offset-based truncation/chunking, feature caching, liblinear training, length analysis)
all run. Also runs Lin et al.'s own main.py on the same data and checks that
length_analysis.py reproduces the F1 their code reports from their predictions file.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from common import Tokenizer, read_lml, write_lml  # noqa: E402

rng = np.random.default_rng(0)
CLASS_WORDS = [[f"c{c}w{i}" for i in range(30)] for c in range(5)]
COMMON = [f"common{i}" for i in range(200)]


def make_doc(cls_list, n_words):
    words = []
    for _ in range(n_words):
        if rng.random() < 0.25:
            c = cls_list[rng.integers(len(cls_list))]
            words.append(CLASS_WORDS[c][rng.integers(30)])
        else:
            words.append(COMMON[rng.integers(len(COMMON))])
    return " ".join(words)


def make_split(n, multi_label):
    labels, texts = [], []
    for _ in range(n):
        n_words = int(rng.choice([15, 60, 200, 700, 2500], p=[0.2, 0.25, 0.25, 0.2, 0.1]))
        if multi_label:
            k = int(rng.choice([0, 1, 2], p=[0.2, 0.5, 0.3]))
            cls = sorted(rng.choice(5, size=k, replace=False).tolist())
            doc_cls = cls or [int(rng.integers(5))]
        else:
            cls = [int(rng.integers(5))]
            doc_cls = cls
        labels.append(" ".join(map(str, cls)))
        texts.append(make_doc(doc_cls, n_words))
    return labels, texts


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        check.failed += 1


check.failed = 0


def run(cmd, cwd):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-2000:], r.stderr[-3000:])
        raise SystemExit(f"command failed: {' '.join(cmd)}")
    return r.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    args = ap.parse_args()
    repo = os.path.abspath(args.repo)
    work = tempfile.mkdtemp(prefix="smoke_")
    os.chdir(work)
    print("workdir:", work)

    # ---- synthetic datasets (LibMultiLabel format) -------------------------
    for name, ml in [("syn_mc", False), ("syn_ml", True)]:
        for split, n in [("train", 300), ("test", 120)]:
            write_lml(f"data_linear/{name}/{split}.txt", *make_split(n, ml))

    # ---- local fast tokenizer so the HF code path runs offline -------------
    from tokenizers import Tokenizer as RawTok, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {"[UNK]": 0}
    for w in COMMON + [w for ws in CLASS_WORDS for w in ws]:
        vocab[w] = len(vocab)
    raw = RawTok(models.WordLevel(vocab, unk_token="[UNK]"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]").save_pretrained("tok")

    print("\n[common.Tokenizer]")
    _, texts = read_lml("data_linear/syn_mc/test.txt")
    ws, hf = Tokenizer("whitespace"), Tokenizer("tok")
    check((ws.count(texts) == hf.count(texts)).all(), "HF token counts == whitespace counts on this vocab")
    trunc = hf.truncate(texts, 64)
    check(all(len(t.split()) <= 64 for t in trunc), "truncate(64) never exceeds 64 tokens")
    check(all(t == " ".join(o.split()[:64]) for t, o in zip(trunc, texts)), "truncation keeps the original text prefix")
    check(trunc == ws.truncate(texts, 64), "HF offset truncation == whitespace truncation")

    # ---- prep_20ng.build ------------------------------------------------------
    print("\n[prep_20ng]")
    import prep_20ng

    data = {s: make_split(n, False) for s, n in [("train", 80), ("test", 40)]}
    names = prep_20ng.build(data, [f"group{i}" for i in range(5)], "d20", "cfg20", [16, 64], Tokenizer("tok"))
    prep_20ng.write_run_script("run_20ng.sh", names)
    check(names == ["20ng", "20ng_t16", "20ng_t64"], f"datasets written: {names}")
    for n, cap in [("20ng_t16", 16), ("20ng_t64", 64)]:
        _, tx = read_lml(f"d20/{n}/train.txt")
        _, tx2 = read_lml(f"d20/{n}/test.txt")
        check(max(len(t.split()) for t in tx + tx2) <= cap, f"{n}: all docs <= {cap} tokens")
    l_full, _ = read_lml("d20/20ng/train.txt")
    l_t, _ = read_lml("d20/20ng_t16/train.txt")
    check(l_full == l_t, "labels unchanged by truncation")
    check(os.path.exists("cfg20/20ng_t16/l2lr.yml") and "-s 0" in open("cfg20/20ng_t16/l2lr.yml").read(), "LR config uses -s 0")
    check("-s 2" in open("cfg20/20ng/l2svm.yml").read(), "SVM config uses -s 2")

    # prep_20ng.main() end to end, with sklearn's downloader faked (messy whitespace, like real posts)
    import sklearn.datasets as skd

    def fake_fetch(subset):
        lab, tx = make_split(30, False)
        d = types.SimpleNamespace()
        d.data = [t.replace(" ", "\n\t  ", 3) + "\r\n" for t in tx]
        d.target = [int(x) for x in lab]
        d.target_names = [f"group{i}" for i in range(5)]
        return d

    skd.fetch_20newsgroups = fake_fetch
    sys.argv = ["prep_20ng.py", "--out-dir", "d20b", "--config-dir", "cfg20b", "--lengths", "16", "--tokenizer", "tok", "--run-script", "run_b.sh"]
    prep_20ng.main()
    _, tx = read_lml("d20b/20ng/train.txt")
    check(len(tx) == 30 and all("\t" not in t and "\n" not in t for t in tx), "main(): messy whitespace normalised, 30 docs per split")
    check(subprocess.run(["bash", "-n", "run_b.sh"]).returncode == 0 and os.path.exists("d20b/20ng/label_names.txt"), "main(): run script parses, label names saved")

    # ---- sbert_features with a fake SentenceTransformer ------------------------
    print("\n[sbert_features]")
    from transformers import AutoTokenizer

    class FakeST:
        max_seq_length = 34  # -> chunks of 32 tokens
        device = "cpu"

        def __init__(self, name, device=None):
            self.tokenizer = AutoTokenizer.from_pretrained("tok")

        def encode(self, chunks, batch_size=64, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False):
            out = np.zeros((len(chunks), 64), dtype=np.float32)
            for i, c in enumerate(chunks):
                for w in c.split():
                    out[i, hash(w) % 64] += 1.0  # bag-of-words hashed embedding
            n = np.linalg.norm(out, axis=1, keepdims=True)
            return out / np.maximum(n, 1e-9)

    sys.modules["sentence_transformers"] = types.SimpleNamespace(SentenceTransformer=FakeST)
    os.environ["PYTHONHASHSEED"] = "0"
    import sbert_features

    for name in ["syn_mc", "syn_ml"]:
        sys.argv = ["sbert_features.py", "--data-dir", f"data_linear/{name}", "--model", "fake/fake-model", "--out-dir", "features"]
        sbert_features.main()
        f = np.load(f"features/{name}__fake-model__train.npy")
        meta = json.load(open(f"features/{name}__fake-model__train.meta.json"))
        check(f.shape == (300, 64), f"{name}: train features shape {f.shape}")
        check(np.allclose(np.linalg.norm(f, axis=1), 1.0, atol=1e-4), f"{name}: unit-norm doc vectors")
        check(meta["n_chunks"] > 300, f"{name}: long docs were split ({meta['n_chunks']} chunks for 300 docs)")

    # chunk/average correctness against a hand computation
    labs, tx = read_lml("data_linear/syn_mc/train.txt")
    long_i = int(np.argmax([len(t.split()) for t in tx]))
    words = tx[long_i].split()
    chunks = [" ".join(words[i : i + 32]) for i in range(0, len(words), 32)]
    manual = FakeST("x").encode(chunks).mean(0)
    manual /= np.linalg.norm(manual)
    got = np.load("features/syn_mc__fake-model__train.npy")[long_i]
    check(np.allclose(manual, got, atol=1e-5), f"doc {long_i} ({len(words)} words, {len(chunks)} chunks): vector == manual mean of chunk embeddings")
    n0 = len(sbert_features.embed_documents(["", "a b"], lambda ts: [[t] for t in ts], lambda c: np.ones((len(c), 4)))[0])
    check(n0 == 2, "empty document still gets a vector")

    # ---- train_sbert -----------------------------------------------------------
    print("\n[train_sbert]")
    runs = {}
    for name, flags in [("syn_mc", ["--multi-class"]), ("syn_ml", ["--zero"])]:
        for clf, tech in [("svm", "1vsrest"), ("lr", "1vsrest"), ("svm", "thresholding")]:
            out = run([sys.executable, os.path.join(HERE, "train_sbert.py"), "--repo", repo, "--data-dir", f"data_linear/{name}",
                       "--model-tag", "fake-model", "--classifier", clf, "--technique", tech, "--out-dir", "runs_sbert", *flags], work)
            log_path = [os.path.join("runs_sbert", d, "logs.json") for d in sorted(os.listdir("runs_sbert")) if d.startswith(f"{name}_sbert-fake-model_{clf}_{tech}")][-1]
            log = json.load(open(log_path))
            runs[(name, clf, tech)] = log_path
            check(0 < log["test"][0]["Micro-F1"] <= 1, f"{name} {clf}/{tech}: micro-F1 {log['test_percent']['Micro-F1']}, macro {log['test_percent']['Macro-F1']}")
    chance = 100 / 5
    mc = json.load(open(runs[("syn_mc", "svm", "1vsrest")]))
    check(mc["test_percent"]["Micro-F1"] > 3 * chance, "multi-class accuracy far above chance (features carry signal)")
    check(abs(mc["test_percent"]["Micro-F1"] - mc["accuracy_percent"]) < 0.01, "multi-class: micro-F1 == accuracy")
    check(mc["model_size_mb"] > 0 and mc["n_parameters"] == 5 * 65, f"model size logged ({mc['n_parameters']} params, {mc['model_size_mb']} MB)")

    # ---- length_analysis on our predictions: must reproduce the logged F1 ------------
    print("\n[length_analysis on train_sbert predictions]")
    for (name, clf, tech), lp in runs.items():
        flags = ["--multi-class"] if name == "syn_mc" else ["--zero"]
        out = run([sys.executable, os.path.join(HERE, "length_analysis.py"), "--test-file", f"data_linear/{name}/test.txt",
                   "--pred", f"x={os.path.dirname(lp)}/predictions.txt", "--tokenizer", "tok", "--out", "len.csv", *flags], work)
        line = [l for l in out.splitlines() if l.startswith("[check]")][0]
        nums = [float(x) for x in line.replace("=", " ").replace("/", " ").split() if x.replace(".", "", 1).isdigit()]
        check(abs(nums[0] - nums[2]) < 0.01 and abs(nums[1] - nums[3]) < 0.01, f"{name} {clf}/{tech}: recomputed F1 == library F1  ({line.split('logs.json ')[1]})")
    import csv

    rows = list(csv.DictReader(open("len.csv")))
    sizes = {r["group"]: int(r["n_docs"]) for r in rows}
    check(sizes["all"] == sum(v for k, v in sizes.items() if k != "all"), f"group sizes add up to all: {sizes}")
    check("micro_precision" in rows[0] and all(float(r["micro_recall"]) <= 100 for r in rows if r["n_docs"] != "0"), "precision/recall columns present")

    # ---- length_analysis on Lin et al.'s NATIVE predictions (their main.py) ----------------
    print("\n[length_analysis on Lin et al.'s own main.py output]")
    for name, flags, extra in [("syn_mc", ["--multi_class"], ["--multi-class"]), ("syn_ml", ["--zero"], ["--zero"])]:
        cfg = f"cfg_{name}.yml"
        open(cfg, "w").write(
            f'data_dir: {os.path.join(work, "data_linear", name)}\ndata_name: {name}\nseed: 1337\nlinear: true\n'
            'liblinear_options: "-s 2 -B 1 -e 0.0001 -q"\nlinear_technique: 1vsrest\neval_batch_size: 256\n'
            "monitor_metrics: [Micro-F1, Macro-F1]\nmetric_threshold: 0\ndata_format: txt\n"
        )
        run([sys.executable, "main.py", "--config", os.path.join(work, cfg), "--result_dir", os.path.join(work, "runs_lin"),
             # their code crashes if k > number of classes (5 here), so k must equal #classes
             "--save_k_predictions", "5", *flags], repo)
        rd = os.path.join("runs_lin", [d for d in os.listdir("runs_lin") if d.startswith(name)][0])
        out = run([sys.executable, os.path.join(HERE, "length_analysis.py"), "--test-file", f"data_linear/{name}/test.txt",
                   "--pred", f"lin={rd}/predictions.txt", "--tokenizer", "whitespace", "--out", "len_lin.csv", *extra], work)
        line = [l for l in out.splitlines() if l.startswith("[check]")]
        ok = bool(line)
        if ok:
            nums = [float(x) for x in line[0].replace("=", " ").replace("/", " ").split() if x.replace(".", "", 1).isdigit()]
            ok = abs(nums[0] - nums[2]) < 0.01 and abs(nums[1] - nums[3]) < 0.01
        check(ok, f"{name}: parses their native predictions.txt and reproduces their F1 ({line[0].split('logs.json ')[1] if line else 'no log found'})")

    # ---- dataset_stats ----------------------------------------------------------------
    print("\n[dataset_stats]")
    open("res.csv", "w").write("dataset,model,micro_f1,macro_f1\nsyn_mc,bert,90,85\nsyn_mc,svm,80,70\nsyn_mc,lr,82,60\nsyn_ml,bert,70,60\nsyn_ml,svm,71,50\n")
    out = run([sys.executable, os.path.join(HERE, "dataset_stats.py"), "--data", "data_linear/syn_mc", "data_linear/syn_ml",
               "--tokenizer", "tok", "--results", "res.csv", "--out", "stats.csv"], work)
    rows = {r["dataset"]: r for r in csv.DictReader(open("stats.csv"))}
    avg = np.mean([len(t.split()) for t in read_lml("data_linear/syn_mc/train.txt")[1] + read_lml("data_linear/syn_mc/test.txt")[1]])
    check(abs(float(rows["syn_mc"]["avg_words"]) - avg) < 0.06, f"avg_words correct ({rows['syn_mc']['avg_words']})")
    check(rows["syn_mc"]["n_labels"] == "5" and float(rows["syn_mc"]["labels_per_doc"]) == 1.0, "multi-class: 5 labels, 1 label/doc")
    check(float(rows["syn_ml"]["pct_no_label"]) > 0, f"multi-label: unlabeled docs detected ({rows['syn_ml']['pct_no_label']}%)")
    check(rows["syn_mc"]["gap_micro"] == "8.0" and rows["syn_mc"]["gap_macro"] == "15.0", "gap = BERT - best linear (best per metric)")
    check(rows["syn_ml"]["gap_micro"] == "-1.0", "negative gap when linear is ahead")

    print(f"\n{'ALL CHECKS PASSED' if not check.failed else str(check.failed) + ' CHECK(S) FAILED'}")
    sys.exit(1 if check.failed else 0)


if __name__ == "__main__":
    main()
