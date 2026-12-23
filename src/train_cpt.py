"""Stage 2: continual pre-training of Qwen2.5-0.5B on a Urdu/English mix.

Next-token prediction with LoRA adapters. Every run uses the same number of
training tokens; only the share of Urdu changes, so runs can be compared.

    python src/train_cpt.py --urdu-ratio 0.75 --name cpt-u75

Writes runs/<name>/adapter (LoRA weights) and runs/<name>/log.json (loss curves).
"""
import argparse
import time

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, Trainer, TrainingArguments

from common import BASE_MODEL, DATA, LORA_TARGETS, RUNS, SEED, device, pick_precision, set_seed, write_json


class Blocks(torch.utils.data.Dataset):
    def __init__(self, arr):
        self.arr = arr

    def __len__(self):
        return len(self.arr)

    def __getitem__(self, i):
        ids = torch.from_numpy(self.arr[i].astype(np.int64))
        return {"input_ids": ids, "labels": ids}


def build_mix(urdu_ratio: float, budget_blocks: int, seed: int = SEED) -> np.ndarray:
    """Take the first blocks of each pool, so a smaller share is a subset of a larger one."""
    ur = np.load(DATA / "cpt" / "ur_train.npy")
    en = np.load(DATA / "cpt" / "en_train.npy")
    n_ur = round(budget_blocks * urdu_ratio)
    n_en = budget_blocks - n_ur
    # Rounding can ask for a block or two more than a pool holds; anything larger is a real shortfall.
    if n_ur - len(ur) <= 2: n_ur = min(n_ur, len(ur))
    if n_en - len(en) <= 2: n_en = min(n_en, len(en))
    if n_ur > len(ur) or n_en > len(en):
        raise SystemExit(f"pools too small: need {n_ur} Urdu / {n_en} English blocks, have {len(ur)} / {len(en)}")
    mix = np.concatenate([ur[:n_ur], en[:n_en]])
    np.random.default_rng(seed).shuffle(mix)
    return mix


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--urdu-ratio", type=float, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--budget-tokens", type=int, default=8_000_000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--evals", type=int, default=10, help="validation points during the run")
    ap.add_argument("--val-blocks", type=int, default=100, help="blocks per language for in-training validation")
    args = ap.parse_args()

    set_seed()
    out = RUNS / args.name
    block = np.load(DATA / "cpt" / "val_ur.npy").shape[1]
    mix = build_mix(args.urdu_ratio, args.budget_tokens // block)
    val = {
        "ur": Blocks(np.load(DATA / "cpt" / "val_ur.npy")[:args.val_blocks]),
        "en": Blocks(np.load(DATA / "cpt" / "val_en.npy")[:args.val_blocks]),
    }

    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float32).to(device())
    precision = pick_precision(model, torch.from_numpy(mix[:2].astype(np.int64)))
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
        target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    steps = len(mix) // (args.batch * args.accum)
    every = max(1, steps // args.evals)
    targs = TrainingArguments(
        output_dir=str(out / "ckpt"), seed=SEED,
        per_device_train_batch_size=args.batch, gradient_accumulation_steps=args.accum,
        per_device_eval_batch_size=4, prediction_loss_only=True,
        num_train_epochs=1, learning_rate=args.lr, lr_scheduler_type="cosine",
        warmup_steps=max(1, steps // 30), weight_decay=0.0, max_grad_norm=1.0,
        fp16=precision == "fp16",
        logging_steps=max(1, every // 5), eval_strategy="steps", eval_steps=every,
        save_strategy="no", report_to="none", dataloader_num_workers=2 if device() == "cuda" else 0,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=Blocks(mix), eval_dataset=val)
    start_metrics = trainer.evaluate()          # step 0 = the untouched base model
    t0 = time.time()
    trainer.train()
    minutes = (time.time() - t0) / 60

    model.save_pretrained(out / "adapter")
    log = [{"step": 0, **start_metrics}] + trainer.state.log_history
    write_json(out / "log.json", {
        "name": args.name, "urdu_ratio": args.urdu_ratio, "budget_tokens": args.budget_tokens,
        "blocks": len(mix), "steps": steps, "batch": args.batch * args.accum, "lr": args.lr,
        "rank": args.rank, "precision": precision, "minutes": round(minutes, 1), "history": log,
    })
    print(f"done {args.name}: {steps} steps in {minutes:.1f} min")


if __name__ == "__main__":
    main()
