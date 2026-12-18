from collections import Counter

from src.baseline import DictionaryBaseline
from src.bio import bio_labels, decode, tag_names, windows
from src.data import clean_doc
from src.spans import match, score

TYPES = ["NAME", "COMPANY"]


def test_clean_doc_fixes_inclusive_end_whitespace_and_overlap():
    text = "Asha Rao\nWorked at Oracle India Ltd\n"
    row = {"content": text, "annotation": [
        {"label": ["Name"], "points": [{"start": 0, "end": 8, "text": "Asha Rao\n"}]},
        {"label": ["Companies worked at"], "points": [{"start": 19, "end": 34, "text": "Oracle India Ltd"}]},
        {"label": ["Companies worked at"], "points": [{"start": 19, "end": 24, "text": "Oracle"}]},
        {"label": ["UNKNOWN"], "points": [{"start": 0, "end": 3, "text": "Asha"}]}]}
    rep = Counter()
    d = clean_doc(row, rep)
    assert (0, 8, "NAME") in d["spans"]
    assert (19, 35, "COMPANY") in d["spans"] and (19, 25, "COMPANY") not in d["spans"]
    assert rep["dropped_overlap_COMPANY"] == 1 and rep["dropped_unknown_label"] == 1


def test_clean_doc_moves_shifted_offsets():
    text = "xx Oracle yy"
    row = {"content": text, "annotation": [
        {"label": ["Companies worked at"], "points": [{"start": 1, "end": 6, "text": "Oracle"}]}]}
    rep = Counter()
    assert clean_doc(row, rep)["spans"] == [(3, 9, "COMPANY")] and rep["moved_offset"] == 1


def test_bio_round_trip_and_windows():
    offsets = [(0, 4), (5, 8), (9, 15), (16, 21)]
    spans = [(0, 8, "NAME"), (16, 21, "COMPANY")]
    tags = tag_names(TYPES)
    idx = {t: i for i, t in enumerate(tags)}
    lab = bio_labels(offsets, spans, idx)
    assert [tags[i] for i in lab] == ["B-NAME", "I-NAME", "O", "B-COMPANY"]
    assert decode([tags[i] for i in lab], offsets) == spans
    w = windows(1000)
    assert w[0] == (0, 510) and w[-1][1] == 1000 and all(b - a <= 510 for a, b in w)


def test_strict_and_overlap_scoring():
    gold = [(0, 8, "NAME"), (19, 35, "COMPANY")]
    pred = [(0, 8, "NAME"), (19, 25, "COMPANY")]
    assert match(gold, pred)["COMPANY"] == [0, 1, 1]
    assert match(gold, pred, "overlap")["COMPANY"] == [1, 0, 0]
    assert score([gold], [pred], TYPES)["micro"]["f1"] == 0.5


def test_dictionary_baseline_finds_seen_company_and_email():
    train = [{"text": "Ravi Kumar\nOracle", "spans": [(0, 10, "NAME"), (11, 17, "COMPANY")]}]
    b = DictionaryBaseline().fit(train)
    text = "Meena Iyer\nindeed.com/r/Meena-Iyer/0123456789abcdef\nJoined ORACLE in 2019"
    p = b.predict(text)
    assert (0, 10, "NAME") in p
    assert any(t == "EMAIL" for *_, t in p)
    assert any(t == "COMPANY" and text[s:e] == "ORACLE" for s, e, t in p)
