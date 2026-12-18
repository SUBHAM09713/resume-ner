"""Model-free pieces of the tagger: BIO tags, sliding windows, decoding tags back to spans."""

WIN, STEP = 510, 384


def tag_names(types):
    return ["O"] + [f"{p}-{t}" for t in types for p in ("B", "I")]


def bio_labels(offsets, spans, tag_index):
    labels = [0] * len(offsets)
    for s, e, t in spans:
        inside = [i for i, (a, b) in enumerate(offsets) if b > a and a < e and b > s]
        for k, i in enumerate(inside):
            labels[i] = tag_index[("B-" if k == 0 else "I-") + t]
    return labels


def windows(n):
    starts = list(range(0, max(n - WIN, 0) + 1, STEP))
    if starts[-1] + WIN < n:
        starts.append(n - WIN)
    return [(s, min(s + WIN, n)) for s in starts]


def decode(tag_seq, offsets):
    """BIO tags -> (start, end, type) character spans. An I- tag that does not continue a span
    of the same type starts a new one (lenient decoding)."""
    spans, cur = [], None
    for tag, (a, b) in zip(tag_seq, offsets):
        if b <= a:
            continue
        if tag == "O":
            if cur:
                spans.append(tuple(cur))
            cur = None
            continue
        p, t = tag.split("-", 1)
        if p == "B" or cur is None or cur[2] != t:
            if cur:
                spans.append(tuple(cur))
            cur = [a, b, t]
        else:
            cur[1] = b
    if cur:
        spans.append(tuple(cur))
    return spans
