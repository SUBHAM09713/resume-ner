"""Transformer token classification (BIO tags) over long resumes.

Resumes average ~900 tokens, more than the 512 a RoBERTa-sized model reads, so each resume
is cut into overlapping windows (510 tokens, step 384). At prediction time the logits of a
token seen in two windows are averaged. Predicted tags are turned back into character spans.
Plain PyTorch.
"""

import os
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup

BASE = "roberta-base"
from src.bio import WIN, STEP, bio_labels, decode, tag_names, windows  # noqa: F401


def encode(tok, text):
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    return enc["input_ids"], enc["offset_mapping"]


def build_examples(tok, docs, types):
    tags = tag_names(types)
    index = {t: i for i, t in enumerate(tags)}
    ex = []
    for d in docs:
        ids, offs = encode(tok, d["text"])
        lab = bio_labels(offs, d["spans"], index)
        for a, b in windows(len(ids)):
            ex.append(([tok.cls_token_id] + ids[a:b] + [tok.sep_token_id], [-100] + lab[a:b] + [-100]))
    return ex


def _pad(batch, pad_id):
    width = max(len(x) for x, _ in batch)
    ids = torch.full((len(batch), width), pad_id)
    lab = torch.full((len(batch), width), -100)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        ids[i, :len(x)] = torch.tensor(x)
        lab[i, :len(y)] = torch.tensor(y)
        mask[i, :len(x)] = 1
    return ids, mask, lab


def train(docs, types, device, epochs=8, lr=3e-5, bs=4, seed=0, log=print):
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(BASE)
    tags = tag_names(types)
    model = AutoModelForTokenClassification.from_pretrained(
        BASE, num_labels=len(tags), id2label=dict(enumerate(tags)), label2id={t: i for i, t in enumerate(tags)}).to(device)
    ex = build_examples(tok, docs, types)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * ((len(ex) + bs - 1) // bs)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    rng = np.random.default_rng(seed)
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(ex))
        total = 0.0
        for i in range(0, len(order), bs):
            ids, mask, lab = (x.to(device) for x in _pad([ex[k] for k in order[i:i + bs]], tok.pad_token_id))
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                loss = model(input_ids=ids, attention_mask=mask, labels=lab).loss
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        log({"epoch": ep + 1, "windows": len(ex), "mean_loss": round(total / (len(order) / bs), 4),
             "sec": round(time.time() - t0)})
    return tok, model, round(time.time() - t0, 1)


@torch.no_grad()
def predict(tok, model, text, types, device):
    model.eval()
    tags = tag_names(types)
    ids, offs = encode(tok, text)
    if not ids:
        return []
    acc = np.zeros((len(ids), len(tags)), dtype=np.float32)
    cnt = np.zeros(len(ids), dtype=np.float32)
    for a, b in windows(len(ids)):
        x = torch.tensor([[tok.cls_token_id] + ids[a:b] + [tok.sep_token_id]], device=device)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
            logits = model(input_ids=x).logits[0, 1:-1].float().cpu().numpy()
        acc[a:b] += logits
        cnt[a:b] += 1
    pred = (acc / cnt[:, None]).argmax(1)
    return decode([tags[p] for p in pred], offs)
