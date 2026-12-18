"""5-fold cross-validation over resumes (200 is too few for a single held-out split).

For each fold: fit the dictionary baseline and fine-tune RoBERTa on 4/5 of the resumes,
predict the remaining 1/5. Predictions from all folds are pooled and scored once (each resume
is predicted exactly once, by a model that never saw it); per-fold micro F1 gives the spread.

Usage:  python -m src.cv        (SMOKE=1 for a tiny run)
Writes results/metrics.json and assets/f1_by_type.png.
"""

import json
import os
from pathlib import Path

import numpy as np
import torch

from src import model as tagger
from src.audit import fp_matching_labelled_text, unlabelled_repeats
from src.baseline import DictionaryBaseline
from src.bio import bio_labels, decode, tag_names
from src.data import TYPES, load
from src.spans import score

ROOT = Path(__file__).resolve().parent.parent
SMOKE = os.environ.get("SMOKE") == "1"


def tokenisation_ceiling(tok, docs):
    """Best possible strict F1 if every token were tagged right: gold spans -> BIO -> spans."""
    index = {t: i for i, t in enumerate(tag_names(TYPES))}
    names = tag_names(TYPES)
    preds = []
    for d in docs:
        ids, offs = tagger.encode(tok, d["text"])
        preds.append(decode([names[i] for i in bio_labels(offs, d["spans"], index)], offs))
    return score([d["spans"] for d in docs], preds, TYPES)["micro"]


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    docs, report = load()
    if SMOKE:
        docs = docs[:20]
    k = 5
    folds = np.array_split(np.random.default_rng(0).permutation(len(docs)), k)
    pred_base, pred_model = [None] * len(docs), [None] * len(docs)
    per_fold, train_sec = [], []
    for f, test_idx in enumerate(folds):
        train_docs = [docs[i] for i in range(len(docs)) if i not in set(test_idx)]
        base = DictionaryBaseline().fit(train_docs)
        tok, m, sec = tagger.train(train_docs, TYPES, dev, epochs=1 if SMOKE else 8,
                                   log=lambda r, f=f: print("fold", f, r, flush=True))
        train_sec.append(sec)
        for i in test_idx:
            pred_base[i] = base.predict(docs[i]["text"])
            pred_model[i] = tagger.predict(tok, m, docs[i]["text"], TYPES, dev)
        g = [docs[i]["spans"] for i in test_idx]
        per_fold.append({"fold": f, "resumes": len(test_idx),
                         "baseline_f1": score(g, [pred_base[i] for i in test_idx], TYPES)["micro"]["f1"],
                         "roberta_f1": score(g, [pred_model[i] for i in test_idx], TYPES)["micro"]["f1"]})
        print(per_fold[-1], flush=True)
        del m
        torch.cuda.empty_cache()

    gold = [d["spans"] for d in docs]
    res = {"cleaning": report, "resumes": len(docs),
           "gold_spans_by_type": {t: sum(s[2] == t for g in gold for s in g) for t in TYPES},
           "per_fold": per_fold, "train_sec_per_fold": train_sec,
           "tokenisation_ceiling_strict": tokenisation_ceiling(tok, docs)}
    for name, preds in [("baseline", pred_base), ("roberta", pred_model)]:
        res[name] = {"strict": score(gold, preds, TYPES), "overlap": score(gold, preds, TYPES, "overlap")}
    for name in ["baseline", "roberta"]:
        f = [p[f"{name}_f1"] for p in per_fold]
        res[name]["fold_micro_f1_mean_sd"] = [round(float(np.mean(f)), 4), round(float(np.std(f)), 4)]
    fps = same = 0
    for d, g, p in zip(docs, gold, pred_model):
        a, b = fp_matching_labelled_text(d, g, p)
        fps += a
        same += b
    res["roberta_false_positives"] = {"total": fps, "same_text_as_a_labelled_span_in_that_resume": same,
                                      "share": round(same / fps, 3) if fps else None}
    res["label_audit"], res["label_audit_examples"] = unlabelled_repeats(docs)

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / ("metrics_smoke.json" if SMOKE else "metrics.json")).write_text(json.dumps(res, indent=2))
    if not SMOKE:
        from src.plots import f1_chart
        f1_chart(res, ROOT / "assets" / "f1_by_type.png")
    print(json.dumps({k: res[k] for k in ["per_fold", "roberta_false_positives", "label_audit"]}, indent=1))
    print("NER_DONE", flush=True)


if __name__ == "__main__":
    main()
