"""Stage 4b: answer the evaluation prompts with every system.

Systems:
  base       Qwen2.5-0.5B, untouched
  instruct   Qwen2.5-0.5B-Instruct, the official instruction-tuned model
  <run>      one of our SFT runs (runs/<run>/adapter), on top of its starting model

Every system gets the same ChatML prompt and the same decoding settings.

    python src/generate.py --sft sft-direct sft-cpt-u75:cpt-u75

Writes runs/generations.jsonl.
"""
import argparse

import torch
from peft import PeftModel
from transformers import AutoTokenizer

from common import BASE_MODEL, INSTRUCT_MODEL, ROOT, RUNS, SYSTEM_PROMPT, device, load_base, read_jsonl, write_jsonl


def build_prompt(tok, user: str) -> str:
    chat = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
    return tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def answer(model, tok, users, max_new_tokens=256, batch=8):
    tok.padding_side = "left"
    stop = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
    outs = []
    for i in range(0, len(users), batch):
        prompts = [build_prompt(tok, u) for u in users[i:i + batch]]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             repetition_penalty=1.1, eos_token_id=stop, pad_token_id=tok.pad_token_id)
        for row in gen:
            text = tok.decode(row[enc["input_ids"].shape[1]:], skip_special_tokens=False)
            for marker in ("<|im_end|>", "<|endoftext|>", "<|im_start|>"):
                text = text.split(marker)[0]
            outs.append(text.strip())
    return outs


def load_system(spec: str):
    """spec is 'base', 'instruct', 'run' or 'run:cpt_run' (SFT adapter on a merged CPT adapter)."""
    if spec == "base":
        return "base", load_base(BASE_MODEL)
    if spec == "instruct":
        return "instruct", load_base(INSTRUCT_MODEL)
    run, _, cpt = spec.partition(":")
    model = load_base(BASE_MODEL, str(RUNS / cpt / "adapter") if cpt else None)
    return run, PeftModel.from_pretrained(model, str(RUNS / run / "adapter")).merge_and_unload()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", nargs="*", default=[], help="SFT runs, as run or run:cpt_run")
    ap.add_argument("--prompts", default=str(ROOT / "eval" / "prompts.jsonl"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    prompts = read_jsonl(args.prompts)
    if args.limit:
        prompts = prompts[:args.limit]
    rows = []
    for spec in ["base", "instruct"] + args.sft:
        name, model = load_system(spec)
        model.eval()
        outs = answer(model, tok, [p["prompt"] for p in prompts], args.max_new_tokens)
        rows += [{**p, "system": name, "response": o} for p, o in zip(prompts, outs)]
        print(name, "|", prompts[0]["prompt"][:60], "=>", outs[0][:120])
        del model
        if device() == "cuda":
            torch.cuda.empty_cache()
    write_jsonl(RUNS / "generations.jsonl", rows)
    print("wrote", len(rows), "responses")


if __name__ == "__main__":
    main()
