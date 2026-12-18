"""Non-learned baseline: rules + a dictionary of every entity string seen in the training folds.

- NAME: the first non-empty line, if it is 2-5 words.
- EMAIL: Indeed profile links ('indeed.com/r/<name>/' + 16 hex characters), which is what the
  annotators labelled as the email address in this dataset.
- GRAD_YEAR: a year (19xx/20xx) within 80 characters after a DEGREE or COLLEGE match.
- DESIGNATION, COMPANY, LOCATION, COLLEGE, DEGREE: case-insensitive whole-word lookup of strings labelled in training,
  longest match first, each string mapped to the type it was most often given.
"""

import re
from collections import Counter, defaultdict

EMAIL = re.compile(r"indeed\.com/r/\S+\s*[0-9a-f]{16}")
YEAR = re.compile(r"(?<!\d)(?:19|20)\d\d(?!\d)")
DICT_TYPES = ["DESIGNATION", "COMPANY", "LOCATION", "COLLEGE", "DEGREE"]  # SKILLS and YEARS_EXP: short strings like "Java" match everywhere (precision ~2%)


class DictionaryBaseline:
    def fit(self, docs):
        seen = defaultdict(Counter)
        for d in docs:
            for s, e, t in d["spans"]:
                if t in DICT_TYPES:
                    text = " ".join(d["text"][s:e].split())
                    if len(text) >= 2:
                        seen[text.lower()][t] += 1
        self.lookup = {k: c.most_common(1)[0][0] for k, c in seen.items()}
        keys = sorted(self.lookup, key=len, reverse=True)
        # whitespace in a stored string may be any run of whitespace in a new document
        alts = [r"\s+".join(map(re.escape, k.split())) for k in keys]
        self.pattern = re.compile(r"(?<!\w)(?:" + "|".join(alts) + r")(?!\w)", re.IGNORECASE)
        return self

    def predict(self, text):
        spans = []
        first = next((m for m in re.finditer(r"[^\n]+", text) if m.group().strip()), None)
        if first and 2 <= len(first.group().split()) <= 5:
            s = first.start() + len(first.group()) - len(first.group().lstrip())
            spans.append((s, first.start() + len(first.group().rstrip()), "NAME"))
        spans += [(m.start(), m.end(), "EMAIL") for m in EMAIL.finditer(text)]
        for m in self.pattern.finditer(text):
            t = self.lookup.get(" ".join(m.group().lower().split()))
            if t:
                spans.append((m.start(), m.end(), t))
        anchors = [e for s, e, t in spans if t in ("DEGREE", "COLLEGE")]
        for m in YEAR.finditer(text):
            if any(0 <= m.start() - a <= 80 for a in anchors):
                spans.append((m.start(), m.end(), "GRAD_YEAR"))
        spans.sort(key=lambda x: (x[0], -(x[1] - x[0])))
        out, last = [], -1
        for s, e, t in spans:
            if s >= last:
                out.append((s, e, t))
                last = e
        return out
