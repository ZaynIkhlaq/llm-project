"""Stage 1a: build the continual pre-training (CPT) data.

Input: the cleaned Urdu corpus from Assignment 1 (train.txt / val.txt, documents
separated by <|endoftext|>) and an English replay source (FineWeb).

Output (in data/cpt/): token blocks of 512 Qwen tokens each
  ur_train.npy   Urdu training pool
  en_train.npy   English replay pool
  val_ur.npy     held-out Urdu (Assignment 1 validation split)
  val_en.npy     held-out English (FineWeb documents never used for training)
  val_wt2.npy    WikiText-2 test, a second English check from a different source
  stats.json     what was kept and dropped at every step

The Urdu/English mix for a run is chosen at training time (train_cpt.py --urdu-ratio),
so every ratio draws from the same pools.

    python src/prep_cpt.py --urdu-train data/raw/train.txt --urdu-val data/raw/val.txt
"""
import argparse
import hashlib
import html
import random
import re
from collections import Counter

import numpy as np
from transformers import AutoTokenizer

from common import BASE_MODEL, BLOCK, DATA, SEED, write_json
from urdu_normalize import normalize

EOT = "<|endoftext|>"
TAG = re.compile(r"<[^>\n]{1,200}>")
URL = re.compile(r"(https?://|www\.)\S+")
URDU = re.compile(r"[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]")
LATIN = re.compile(r"[A-Za-z]")
WORD = re.compile(r"\w+")
REPEAT = re.compile(r"(.)\1{7,}")           # the same character 8+ times
SYMBOL_RUN = re.compile(r"[^\w\s]{6,}")     # long runs of punctuation / symbols
# Very common Urdu function words. In ordinary Urdu prose they make up roughly a
# third of all words; in garbled OCR they almost disappear.
COMMON = set("کے کی میں ہے اور سے کا کو نے پر کہ اس ہیں بھی یہ تھا ایک ہو کر وہ تو نہیں ان تھے جو گیا لیے تھی ہی جا".split())

DOC_CAP = 20_000     # characters taken from one document, so long books do not dominate
MIN_CHARS = 200
MIN_URDU_SHARE = 0.70
MIN_COMMON_SHARE = 0.15


def clean_text(text: str) -> str:
    """Remove markup and noise; fix Unicode. Used for both languages."""
    text = text.replace("�", "")              # malformed bytes decoded as U+FFFD
    text = html.unescape(text)
    text = TAG.sub(" ", text)
    text = URL.sub(" ", text)
    text = normalize(text)                         # NFC, Urdu letter variants, invisibles, digits
    text = REPEAT.sub(lambda m: m.group(1) * 3, text)
    text = SYMBOL_RUN.sub(" ", text)
    return re.sub(r"[ \t]{2,}", " ", text).strip()


def urdu_quality(text: str):
    """Return (share of letters in Urdu script, share of words that are common Urdu words)."""
    urdu, latin = len(URDU.findall(text)), len(LATIN.findall(text))
    words = WORD.findall(text)
    if not words or urdu + latin == 0:
        return 0.0, 0.0
    return urdu / (urdu + latin), sum(w in COMMON for w in words) / len(words)


def iter_docs(path, chunk=1 << 22):
    """Yield documents from a file where each ends with <|endoftext|>."""
    buf = ""
    with open(path, encoding="utf8", errors="replace") as f:
        while True:
            part = f.read(chunk)
            if not part:
                break
            buf += part
            pieces = buf.split(EOT)
            buf = pieces.pop()
            yield from pieces
    if buf.strip():
        yield buf


def window(doc: str, rng: random.Random) -> str:
    """Take at most DOC_CAP characters, starting at a paragraph boundary."""
    if len(doc) <= DOC_CAP:
        return doc
    start = rng.randrange(0, len(doc) - DOC_CAP)
    nl = doc.find("\n", start)
    start = nl + 1 if 0 <= nl < start + 2000 else start
    return doc[start:start + DOC_CAP]


def collect_urdu(path, keep_prob, rng, stats, seen_docs, seen_lines):
    """Sample, clean, filter and deduplicate Urdu documents."""
    out = []
    for doc in iter_docs(path):
        stats["docs_seen"] += 1
        if rng.random() > keep_prob:
            continue
        stats["docs_sampled"] += 1
        text = clean_text(window(doc, rng))
        # paragraph-level filtering: drop boilerplate repeats and garbled lines
        kept = []
        for line in text.split("\n"):
            line = line.strip()
            if not line:
                continue
            if len(line) >= 40:
                h = hashlib.md5(line.encode()).digest()[:8]
                if h in seen_lines:
                    stats["lines_dropped_duplicate"] += 1
                    continue
                seen_lines.add(h)
                share, common = urdu_quality(line)
                if share < MIN_URDU_SHARE or common < MIN_COMMON_SHARE / 2:
                    stats["lines_dropped_noisy"] += 1
                    continue
            kept.append(line)
        text = "\n".join(kept)
        if len(text) < MIN_CHARS:
            stats["docs_dropped_short"] += 1
            continue
        share, common = urdu_quality(text)
        if share < MIN_URDU_SHARE:
            stats["docs_dropped_not_urdu"] += 1
            continue
        if common < MIN_COMMON_SHARE:
            stats["docs_dropped_garbled"] += 1
            continue
        h = hashlib.md5(text.encode()).digest()
        if h in seen_docs:
            stats["docs_dropped_duplicate"] += 1
            continue
        seen_docs.add(h)
        stats["docs_kept"] += 1
        stats["chars_kept"] += len(text)
        out.append(text)
    return out


def collect_english(n_val_docs, need_train_tokens, tok, stats):
    """Stream FineWeb; the first documents become the held-out set."""
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceFW/fineweb", name="sample-10BT", split="train", streaming=True)
    val, train, tokens = [], [], 0
    for row in ds:
        text = clean_text(row["text"])
        if len(text) < MIN_CHARS or len(LATIN.findall(text)) < 0.6 * len(text.replace(" ", "")):
            stats["docs_dropped"] += 1
            continue
        text = text[:DOC_CAP]
        if len(val) < n_val_docs:
            val.append(text)
            continue
        train.append(text)
        tokens += len(text) // 4          # rough; exact count comes after tokenising
        if tokens >= need_train_tokens * 1.15:
            break
    stats["docs_kept"] = len(train)
    stats["chars_kept"] = sum(map(len, train))
    return train, val


def to_blocks(docs, tok, eos_id, max_blocks=None):
    """Tokenise documents, join them with the end-of-text token and cut into blocks."""
    ids = []
    for i in range(0, len(docs), 256):
        for enc in tok(docs[i:i + 256], add_special_tokens=False)["input_ids"]:
            ids.extend(enc)
            ids.append(eos_id)
        if max_blocks and len(ids) >= max_blocks * BLOCK:
            break
    n = len(ids) // BLOCK
    if max_blocks:
        n = min(n, max_blocks)
    return np.asarray(ids[:n * BLOCK], dtype=np.int32).reshape(n, BLOCK)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--urdu-train", required=True)
    ap.add_argument("--urdu-val", required=True)
    ap.add_argument("--budget-tokens", type=int, default=8_000_000,
                    help="tokens in one CPT run; the Urdu pool is this large so a 100%% Urdu run is possible")
    ap.add_argument("--max-english-share", type=float, default=0.5)
    ap.add_argument("--val-blocks", type=int, default=300)
    ap.add_argument("--chars-per-token", type=float, default=1.9,
                    help="first guess for Urdu, only used to decide how many documents to sample")
    args = ap.parse_args()

    rng = random.Random(SEED)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    eos_id = tok.convert_tokens_to_ids(EOT)
    out = DATA / "cpt"
    out.mkdir(parents=True, exist_ok=True)
    stats = {"budget_tokens": args.budget_tokens, "block": BLOCK}
    need_blocks = args.budget_tokens // BLOCK

    # ---- Urdu training pool
    import os
    file_chars = os.path.getsize(args.urdu_train) / 1.85     # about 1.85 bytes per character
    want_chars = args.budget_tokens * args.chars_per_token * 1.6   # margin for what the filters drop
    keep_prob = min(1.0, want_chars / file_chars)
    s = Counter()
    seen_docs, seen_lines = set(), set()
    ur_docs = collect_urdu(args.urdu_train, keep_prob, rng, s, seen_docs, seen_lines)
    rng.shuffle(ur_docs)
    ur = to_blocks(ur_docs, tok, eos_id, need_blocks)
    s["keep_prob"] = round(keep_prob, 4)
    s["blocks"] = len(ur)
    s["tokens"] = int(ur.size)
    stats["urdu_train"] = dict(s)
    if len(ur) < need_blocks:
        print(f"WARNING: Urdu pool has {len(ur)} blocks, wanted {need_blocks}")
    np.save(out / "ur_train.npy", ur)
    print("urdu train", dict(s))

    # ---- Urdu validation: same cleaning, never seen in training
    s = Counter()
    val_docs = collect_urdu(args.urdu_val, 1.0, rng, s, seen_docs, seen_lines)
    rng.shuffle(val_docs)
    val_ur = to_blocks(val_docs, tok, eos_id, args.val_blocks)
    s["blocks"], s["tokens"] = len(val_ur), int(val_ur.size)
    stats["urdu_val"] = dict(s)
    np.save(out / "val_ur.npy", val_ur)
    print("urdu val", dict(s))
    sample = "".join(val_docs[:50])
    stats["urdu_tokens_per_char"] = round(len(tok(sample)["input_ids"]) / max(1, len(sample)), 3)

    # ---- English replay pool and held-out English
    s = Counter()
    en_docs, en_val_docs = collect_english(400, int(args.budget_tokens * args.max_english_share), tok, s)
    en = to_blocks(en_docs, tok, eos_id, int(need_blocks * args.max_english_share))
    val_en = to_blocks(en_val_docs, tok, eos_id, args.val_blocks)
    s["blocks"], s["tokens"], s["val_blocks"] = len(en), int(en.size), len(val_en)
    stats["english"] = dict(s)
    np.save(out / "en_train.npy", en)
    np.save(out / "val_en.npy", val_en)
    print("english", dict(s))

    # ---- WikiText-2 test as an English check from another source
    from datasets import load_dataset
    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n".join(t for t in wt["text"] if t.strip())
    ids = tok(text, add_special_tokens=False)["input_ids"]
    n = min(len(ids) // BLOCK, args.val_blocks)
    np.save(out / "val_wt2.npy", np.asarray(ids[:n * BLOCK], dtype=np.int32).reshape(n, BLOCK))
    stats["wikitext2_blocks"] = n

    write_json(out / "stats.json", stats)
    print("wrote", out)


if __name__ == "__main__":
    main()
