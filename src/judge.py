"""Stage 4c: score every response with an LLM judge, plus two automatic checks.

The judge sees the prompt, the reference (if any) and one response. It does not
see which system wrote it. It returns three scores from 1 to 5:
  task      did the response do what was asked, correctly?
  fluency   is the language natural and grammatical?
  language  is the response in the expected language (Urdu or English)?

Automatic checks (no judge involved):
  right_language   share of responses whose script matches the expected language
  chrF             character n-gram overlap with the reference, translation tasks only

Judge backends:
  --backend colab    Gemini through google.colab.ai (free inside Colab, no key)
  --backend openai   any OpenAI-compatible endpoint: set JUDGE_BASE_URL, JUDGE_API_KEY, JUDGE_MODEL

    python src/judge.py --backend colab

Reads runs/generations.jsonl; writes runs/judged.jsonl and runs/judge_summary.json.
"""
import argparse
import json
import os
import re
import time
from collections import defaultdict

from common import RUNS, read_jsonl, write_json, write_jsonl
from prep_cpt import LATIN, URDU

RUBRIC = """You are grading the answer of an AI assistant. Be strict and consistent.

Expected answer language: {lang_name}
Task type: {task_name}

[User prompt]
{prompt}

[Reference answer]
{reference}

[Assistant answer]
{response}

Give three integer scores from 1 (very bad) to 5 (excellent):
- "task": Did the answer do what was asked, and is it correct and complete? For questions, compare with the reference. For summaries, it must be short and faithful to the passage. For translations, it must carry the same meaning as the reference. An empty, off-topic, repetitive or made-up answer gets 1.
- "fluency": Is the answer natural, grammatical text in its language, without repetition or broken words?
- "language": Is the answer written in the expected language? 5 = entirely, 3 = mixed, 1 = wrong language.

Reply with only a JSON object, for example {{"task": 3, "fluency": 4, "language": 5, "reason": "one short sentence"}}."""

TASK_NAMES = {"qa_ur": "question answering", "qa_en": "question answering",
              "sum_ur": "summarisation", "sum_en": "summarisation",
              "tr_en_ur": "translation English to Urdu", "tr_ur_en": "translation Urdu to English"}


def right_language(text: str, lang: str) -> bool:
    u, l = len(URDU.findall(text)), len(LATIN.findall(text))
    if u + l == 0:
        return False
    share = u / (u + l)
    return share >= 0.7 if lang == "ur" else share <= 0.3


def ask_colab(prompt: str, model: str) -> str:
    from google.colab import ai
    return ai.generate_text(prompt, model_name=model)


def ask_openai(prompt: str, model: str) -> str:
    import requests
    r = requests.post(os.environ["JUDGE_BASE_URL"].rstrip("/") + "/chat/completions",
                      headers={"Authorization": "Bearer " + os.environ["JUDGE_API_KEY"]},
                      json={"model": model, "temperature": 0,
                            "messages": [{"role": "user", "content": prompt}]}, timeout=120)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def parse(text: str):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        scores = {k: int(d[k]) for k in ("task", "fluency", "language")}
    except (ValueError, KeyError, TypeError):
        return None
    if not all(1 <= v <= 5 for v in scores.values()):
        return None
    return {**scores, "reason": str(d.get("reason", ""))[:300]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["colab", "openai", "none"], default="colab")
    ap.add_argument("--model", default=os.environ.get("JUDGE_MODEL", "google/gemini-3.8-flash"))
    ap.add_argument("--retries", type=int, default=4)
    args = ap.parse_args()
    if args.backend == "openai":
        missing = [k for k in ("JUDGE_BASE_URL", "JUDGE_API_KEY") if not os.environ.get(k)]
        if missing:
            ap.error("--backend openai needs " + " and ".join(missing) + " in the environment")

    rows = read_jsonl(RUNS / "generations.jsonl")
    done = {}
    if (RUNS / "judged.jsonl").exists():           # resume: keep scores already collected
        done = {(r["system"], r["id"]): r for r in read_jsonl(RUNS / "judged.jsonl") if r.get("judge")}
    ask = {"colab": ask_colab, "openai": ask_openai}.get(args.backend)

    # Attach the saved scores first, so the partial saves below never drop them.
    for r in rows:
        prev = done.get((r["system"], r["id"]))
        r["judge"] = prev["judge"] if prev and prev["response"] == r["response"] else None

    out = []
    for i, r in enumerate(rows):
        r["right_language"] = right_language(r["response"], r["lang"])
        if r["judge"]:
            pass                                       # already scored in an earlier run
        elif not r["response"].strip():
            r["judge"] = {"task": 1, "fluency": 1, "language": 1, "reason": "empty response"}
        elif ask:
            prompt = RUBRIC.format(
                lang_name="Urdu" if r["lang"] == "ur" else "English", task_name=TASK_NAMES[r["task"]],
                prompt=r["prompt"], reference=r.get("reference") or "(none; judge against the prompt)",
                response=r["response"][:3000])
            for attempt in range(args.retries):
                try:
                    r["judge"] = parse(ask(prompt, args.model))
                except Exception as e:                      # rate limits, network
                    print("judge error:", str(e)[:200])
                    time.sleep(5 * (attempt + 1))
                if r["judge"]:
                    break
        out.append(r)
        if (i + 1) % 20 == 0:
            print(f"{i + 1}/{len(rows)} judged")
            write_jsonl(RUNS / "judged.jsonl", out + rows[i + 1:])
    write_jsonl(RUNS / "judged.jsonl", out)

    # ---- summary tables
    import sacrebleu
    groups = defaultdict(list)
    for r in out:
        groups[r["system"]].append(r)

    def mean(xs):
        xs = [x for x in xs if x is not None]
        return round(sum(xs) / len(xs), 3) if xs else None

    def block(rs):
        j = [r["judge"] for r in rs if r["judge"]]
        d = {"n": len(rs), "judged": len(j),
             "task": mean([x["task"] for x in j]), "fluency": mean([x["fluency"] for x in j]),
             "language": mean([x["language"] for x in j]),
             "overall": mean([(x["task"] + x["fluency"] + x["language"]) / 3 for x in j]),
             "right_language": mean([float(r["right_language"]) for r in rs])}
        tr = [r for r in rs if r["task"].startswith("tr_") and r.get("reference")]
        if tr:
            d["chrF"] = round(sacrebleu.corpus_chrf([r["response"] for r in tr],
                                                    [[r["reference"] for r in tr]]).score, 2)
        return d

    summary = {"judge_model": args.model if ask else None, "systems": {}}
    for system, rs in groups.items():
        s = {"all": block(rs),
             "urdu": block([r for r in rs if r["lang"] == "ur"]),
             "english": block([r for r in rs if r["lang"] == "en"])}
        for task in TASK_NAMES:
            s[task] = block([r for r in rs if r["task"] == task])
        summary["systems"][system] = s
        print(system, s["all"])
    write_json(RUNS / "judge_summary.json", summary)


if __name__ == "__main__":
    main()
