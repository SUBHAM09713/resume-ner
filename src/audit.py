"""How complete are the labels? If annotators skipped mentions, a model that finds them is
scored as wrong, so measured precision is a lower bound.

Two checks:
- unlabelled_repeats: for each string labelled as type T somewhere in a resume, how many other
  occurrences of the same string in that same resume carry no label at all.
- (in cv.py) how many of the model's 'false positives' are the exact text of a span labelled
  with the same type elsewhere in the same resume.
"""

import re
from collections import Counter

AUDIT_TYPES = ["NAME", "EMAIL", "COMPANY", "DESIGNATION", "LOCATION", "COLLEGE", "DEGREE"]


def norm(s):
    return " ".join(s.split()).lower()


def unlabelled_repeats(docs, types=AUDIT_TYPES):
    seen, unlab = Counter(), Counter()
    examples = []
    for d in docs:
        text, spans = d["text"], d["spans"]
        covered = [(s, e) for s, e, _ in spans]
        for t in types:
            strings = {norm(text[s:e]) for s, e, tt in spans if tt == t and e - s >= 3}
            for st in strings:
                pat = r"(?<!\w)" + r"\s+".join(map(re.escape, st.split())) + r"(?!\w)"
                for m in re.finditer(pat, text, re.IGNORECASE):
                    seen[t] += 1
                    if not any(m.start() < e and s < m.end() for s, e in covered):
                        unlab[t] += 1
                        if len(examples) < 8 and t in ("COMPANY", "EMAIL"):
                            examples.append({"type": t, "text": m.group()[:60]})
    return {t: {"occurrences": seen[t], "unlabelled": unlab[t],
                "unlabelled_share": round(unlab[t] / seen[t], 3) if seen[t] else None} for t in types}, examples


def fp_matching_labelled_text(doc, gold, pred):
    """Strict false positives whose text equals a gold span of the same type in the same doc."""
    text = doc["text"]
    gold_set = set(gold)
    gold_text = {(norm(text[s:e]), t) for s, e, t in gold}
    fps = [p for p in pred if p not in gold_set]
    same = sum((norm(text[s:e]), t) in gold_text for s, e, t in fps)
    return len(fps), same
