"""Stage 1b: build the bilingual instruction dataset for supervised fine-tuning.

Sources (all open on the Hugging Face Hub):
  Urdu     large-traversaal/urdu-instruct   (CC BY-SA 4.0) instructions and answers in Urdu,
                                            including Urdu<->English translation tasks
  English  yahma/alpaca-cleaned             (CC BY 4.0)
  Both     Helsinki-NLP/opus-100, en-ur     sentence pairs turned into translation instructions

Output: data/sft/train.jsonl and val.jsonl, one chat per line:
  {"messages": [{"role": "user", ...}, {"role": "assistant", ...}], "lang": "ur", "source": ...}

    python src/prep_sft.py
"""
import argparse
import random
import re
from collections import Counter

from datasets import load_dataset

from common import DATA, SEED, write_json, write_jsonl
from prep_cpt import URDU, LATIN, clean_text

EN_UR = ["Translate into Urdu: {s}", "Translate this sentence to Urdu.\n{s}",
         "اس جملے کا اردو میں ترجمہ کریں: {s}"]
UR_EN = ["Translate into English: {s}", "Translate this sentence to English.\n{s}",
         "اس جملے کا انگریزی میں ترجمہ کریں: {s}"]


def urdu_share(text: str) -> float:
    u, l = len(URDU.findall(text)), len(LATIN.findall(text))
    return u / (u + l) if u + l else 0.0


def chat(user: str, assistant: str, lang: str, source: str) -> dict:
    return {"messages": [{"role": "user", "content": user.strip()},
                         {"role": "assistant", "content": assistant.strip()}],
            "lang": lang, "source": source}


def good(user: str, assistant: str) -> bool:
    return 5 <= len(user) <= 1500 and 2 <= len(assistant) <= 1500 and "http" not in assistant


def urdu_instruct(n: int, rng: random.Random, stats: Counter):
    ds = load_dataset("large-traversaal/urdu-instruct", split="train")
    rows = []
    for r in ds:
        user, ans = clean_text(r["instruction"] or ""), clean_text(r["output"] or "")
        if not good(user, ans):
            stats["urdu_dropped_length"] += 1
            continue
        # keep answers in the expected language: Urdu, or English when the task asks for English
        wants_english = re.search(r"english|انگریزی", user, re.I) is not None
        share = urdu_share(ans)
        if (wants_english and share > 0.3) or (not wants_english and share < 0.6):
            stats["urdu_dropped_language"] += 1
            continue
        rows.append((r["category"], chat(user, ans, "en" if wants_english else "ur", "urdu-instruct")))
    # sample evenly across categories so one task type does not dominate
    by_cat = {}
    for cat, row in rows:
        by_cat.setdefault(cat, []).append(row)
    for cat in by_cat:
        rng.shuffle(by_cat[cat])
    out, cats = [], sorted(by_cat)
    while len(out) < n and any(by_cat.values()):
        for cat in cats:
            if by_cat[cat] and len(out) < n:
                out.append(by_cat[cat].pop())
                stats[f"urdu_cat_{cat}"] += 1
    return out


def english_alpaca(n: int, rng: random.Random, stats: Counter):
    ds = load_dataset("yahma/alpaca-cleaned", split="train")
    idx = list(range(len(ds)))
    rng.shuffle(idx)
    out = []
    for i in idx:
        r = ds[i]
        user = r["instruction"] + ("\n\n" + r["input"] if r["input"].strip() else "")
        user, ans = clean_text(user), clean_text(r["output"])
        if not good(user, ans) or urdu_share(ans) > 0.05:
            stats["english_dropped"] += 1
            continue
        out.append(chat(user, ans, "en", "alpaca-cleaned"))
        if len(out) >= n:
            break
    return out


def translation_pairs(n: int, rng: random.Random, stats: Counter):
    ds = load_dataset("Helsinki-NLP/opus-100", "en-ur", split="train")
    idx = list(range(len(ds)))
    rng.shuffle(idx)
    out, seen = [], set()
    for i in idx:
        t = ds[i]["translation"]
        en, ur = clean_text(t["en"]), clean_text(t["ur"])
        ratio = len(ur) / max(1, len(en))
        if not (25 <= len(en) <= 300 and 0.5 <= ratio <= 2.0) or urdu_share(ur) < 0.9 or urdu_share(en) > 0 \
                or en in seen:
            stats["translation_dropped"] += 1
            continue
        seen.add(en)
        if len(out) % 2 == 0:
            out.append(chat(rng.choice(EN_UR).format(s=en), ur, "ur", "opus-100"))
        else:
            out.append(chat(rng.choice(UR_EN).format(s=ur), en, "en", "opus-100"))
        if len(out) >= n:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--urdu", type=int, default=8000)
    ap.add_argument("--english", type=int, default=6000)
    ap.add_argument("--translation", type=int, default=1000)
    ap.add_argument("--val", type=int, default=300)
    args = ap.parse_args()

    rng = random.Random(SEED)
    stats = Counter()
    rows = (urdu_instruct(args.urdu, rng, stats) + english_alpaca(args.english, rng, stats)
            + translation_pairs(args.translation, rng, stats))
    # drop repeated instructions
    seen, unique = set(), []
    for r in rows:
        key = r["messages"][0]["content"]
        if key in seen:
            stats["duplicates_dropped"] += 1
            continue
        seen.add(key)
        unique.append(r)
    rng.shuffle(unique)
    val, train = unique[:args.val], unique[args.val:]
    out = DATA / "sft"
    write_jsonl(out / "train.jsonl", train)
    write_jsonl(out / "val.jsonl", val)
    summary = {
        "train": len(train), "val": len(val),
        "by_language": dict(Counter(r["lang"] for r in train)),
        "by_source": dict(Counter(r["source"] for r in train)),
        "filters": dict(stats),
    }
    write_json(out / "stats.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
