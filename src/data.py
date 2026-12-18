"""200 real resumes from Indeed, hand-annotated by DataTurks (Entity-Recognition-In-Resumes-SpaCy).

Raw annotations need three fixes, each counted in `clean_report`:
1. End offsets are inclusive, so the span is text[start:end + 1].
2. Some offsets do not match the annotated text. If the text occurs within 60 characters of
   the given start, the span is moved there; otherwise it is dropped.
3. Spans overlap (e.g. a company name inside a long Skills block). A token can carry one tag,
   so spans are taken in order of start position, longer first, and any span that overlaps one
   already kept is dropped.
Leading/trailing whitespace is trimmed from every span. 'UNKNOWN' labels are dropped.
"""

import json
from collections import Counter
from pathlib import Path

URL = ("https://raw.githubusercontent.com/DataTurks-Engg/Entity-Recognition-In-Resumes-SpaCy/"
       "master/traindata.json")
CACHE = Path(__file__).resolve().parent.parent / "data" / "dataturks.json"

LABELS = {
    "Name": "NAME", "Designation": "DESIGNATION", "Companies worked at": "COMPANY",
    "Skills": "SKILLS", "Location": "LOCATION", "College Name": "COLLEGE", "Degree": "DEGREE",
    "Email Address": "EMAIL", "Graduation Year": "GRAD_YEAR", "Years of Experience": "YEARS_EXP",
}
TYPES = list(LABELS.values())


def download():
    if not CACHE.exists():
        import urllib.request
        CACHE.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL, CACHE)
    return [json.loads(line) for line in CACHE.read_text(encoding="utf-8").splitlines() if line.strip()]


def _trim(text, s, e):
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    return s, e


def clean_doc(row, report: Counter):
    text = row["content"]
    spans = []
    for a in row.get("annotation") or []:
        label = a["label"][0] if a["label"] else "UNKNOWN"
        if label not in LABELS:
            report["dropped_unknown_label"] += 1
            continue
        p = a["points"][0]
        s, e, want = p["start"], p["end"] + 1, p["text"]
        if text[s:e] != want:
            lo = max(0, s - 60)
            k = text.find(want, lo, s + 60 + len(want))
            if k < 0:
                report["dropped_bad_offset"] += 1
                continue
            s, e = k, k + len(want)
            report["moved_offset"] += 1
        s, e = _trim(text, s, e)
        if e <= s:
            report["dropped_empty"] += 1
            continue
        spans.append((s, e, LABELS[label]))
    spans = sorted(set(spans), key=lambda x: (x[0], -(x[1] - x[0])))
    kept, last_end = [], -1
    for s, e, t in spans:
        if s < last_end:
            report[f"dropped_overlap_{t}"] += 1
            continue
        kept.append((s, e, t))
        last_end = e
    report["kept"] += len(kept)
    return {"text": text, "spans": kept}


def load():
    report = Counter()
    docs = [clean_doc(r, report) for r in download()]
    return docs, dict(report)
