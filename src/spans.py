"""Entity-level scoring on character spans.

strict:  predicted (start, end, type) must equal a gold span exactly.
overlap: same type and the character ranges overlap (credit for 'Oracle India' vs 'Oracle').
"""

from collections import defaultdict


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4), "tp": tp, "fp": fp, "fn": fn}


def match(gold, pred, mode="strict"):
    """gold, pred: lists of (start, end, type) for ONE document. Returns per-type counts."""
    counts = defaultdict(lambda: [0, 0, 0])
    if mode == "strict":
        g, p = set(gold), set(pred)
        for s in p:
            counts[s[2]][0 if s in g else 1] += 1
        for s in g - p:
            counts[s[2]][2] += 1
        return counts
    used = set()
    for ps, pe, pt in pred:
        hit = next((i for i, (gs, ge, gt) in enumerate(gold)
                    if i not in used and gt == pt and ps < ge and gs < pe), None)
        if hit is None:
            counts[pt][1] += 1
        else:
            used.add(hit)
            counts[pt][0] += 1
    for i, (_, _, gt) in enumerate(gold):
        if i not in used:
            counts[gt][2] += 1
    return counts


def score(golds, preds, types, mode="strict"):
    total = defaultdict(lambda: [0, 0, 0])
    for g, p in zip(golds, preds):
        for t, (a, b, c) in match(g, p, mode).items():
            total[t][0] += a
            total[t][1] += b
            total[t][2] += c
    out = {t: prf(*total[t]) for t in types}
    out["micro"] = prf(*[sum(total[t][i] for t in types) for i in range(3)])
    return out
