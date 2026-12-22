"""Stage 3: supervised fine-tuning on bilingual instructions, in ChatML.

Starts either from the untouched base model (direct SFT) or from the base model
with a CPT adapter merged in (CPT then SFT). The loss is computed on the
assistant's reply only.

    python src/train_sft.py --name sft-direct
    python src/train_sft.py --name sft-cpt-u75 --cpt-adapter runs/cpt-u75/adapter

Writes runs/<name>/adapter and runs/<name>/log.json.
"""
import argparse
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, Trainer, TrainingArguments

from common import (BASE_MODEL, DATA, LORA_TARGETS, RUNS, SEED, SYSTEM_PROMPT, device, load_base,
                    pick_precision, read_jsonl, set_seed, write_json)

MAX_LEN = 384   # 8 chats of this length fit a 15 GB GPU; longer chats are cut


def encode(tok, messages):
    """Tokenise one chat. Labels are -100 (ignored) for everything before the reply."""
    chat = [{"role": "system", "content": SYSTEM_PROMPT}] + messages[:-1]
    prompt = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    reply = messages[-1]["content"] + "<|im_end|>\n"
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    r = tok(reply, add_special_tokens=False)["input_ids"]
    ids = (p + r)[:MAX_LEN]
    labels = ([-100] * len(p) + r)[:MAX_LEN]
    return {"input_ids": ids, "labels": labels}


class Chats(torch.utils.data.Dataset):
    def __init__(self, rows, tok):
        self.items = [encode(tok, r["messages"]) for r in rows]
        self.items = [x for x in self.items if any(l != -100 for l in x["labels"])]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(batch, pad_id):
    n = max(len(x["input_ids"]) for x in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), n), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for i, x in enumerate(batch):
        k = len(x["input_ids"])
        ids[i, :k] = torch.tensor(x["input_ids"])
        labels[i, :k] = torch.tensor(x["labels"])
        mask[i, :k] = 1
    return {"input_ids": ids, "attention_mask": mask, "labels": labels}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--cpt-adapter", default=None)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N training chats (for quick tests)")
    ap.add_argument("--evals", type=int, default=8)
    args = ap.parse_args()

    set_seed()
    out = RUNS / args.name
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    rows = read_jsonl(DATA / "sft" / "train.jsonl")
    if args.limit:
        rows = rows[:args.limit]
    train = Chats(rows, tok)
    val = Chats(read_jsonl(DATA / "sft" / "val.jsonl")[:args.limit or None], tok)

    model = load_base(BASE_MODEL, args.cpt_adapter)
    sample = collate([train[0], train[1 % len(train)]], tok.pad_token_id)["input_ids"]
    precision = pick_precision(model, sample)
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
        target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    steps = int(len(train) * args.epochs) // (args.batch * args.accum)
    every = max(1, steps // args.evals)
    targs = TrainingArguments(
        output_dir=str(out / "ckpt"), seed=SEED,
        per_device_train_batch_size=args.batch, gradient_accumulation_steps=args.accum,
        per_device_eval_batch_size=8, prediction_loss_only=True,
        num_train_epochs=args.epochs, learning_rate=args.lr, lr_scheduler_type="cosine",
        warmup_steps=max(1, steps // 30), max_grad_norm=1.0,
        fp16=precision == "fp16",
        logging_steps=max(1, every // 5), eval_strategy="steps", eval_steps=every,
        save_strategy="no", report_to="none",
    )
    trainer = Trainer(model=model, args=targs, train_dataset=train, eval_dataset=val,
                      data_collator=lambda b: collate(b, tok.pad_token_id))
    start_metrics = trainer.evaluate()
    t0 = time.time()
    trainer.train()
    minutes = (time.time() - t0) / 60

    model.save_pretrained(out / "adapter")
    write_json(out / "log.json", {
        "name": args.name, "cpt_adapter": args.cpt_adapter, "train_chats": len(train),
        "val_chats": len(val), "epochs": args.epochs, "steps": steps, "batch": args.batch * args.accum,
        "lr": args.lr, "rank": args.rank, "precision": precision, "minutes": round(minutes, 1),
        "history": [{"step": 0, **start_metrics}] + trainer.state.log_history,
    })
    print(f"done {args.name}: {steps} steps in {minutes:.1f} min")


if __name__ == "__main__":
    main()
