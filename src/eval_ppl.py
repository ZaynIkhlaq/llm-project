"""Stage 4a: perplexity on held-out Urdu and English text.

Compares the untouched base model with each CPT run. Lower is better. Urdu
perplexity shows what CPT gained; English perplexity shows what it forgot.

    python src/eval_ppl.py --runs cpt-u100 cpt-u75 cpt-u50

Writes runs/ppl.json.
"""
import argparse
import math

import numpy as np
import torch

from common import BASE_MODEL, DATA, INSTRUCT_MODEL, RUNS, device, load_base, write_json

SETS = {"urdu_val": "val_ur.npy", "english_fineweb": "val_en.npy", "english_wikitext2": "val_wt2.npy"}


@torch.no_grad()
def perplexity(model, blocks: np.ndarray, batch: int = 16) -> float:
    """exp of the mean next-token loss over every token in the blocks."""
    total, count = 0.0, 0
    for i in range(0, len(blocks), batch):
        ids = torch.from_numpy(blocks[i:i + batch].astype(np.int64)).to(model.device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=False):
            loss = model(input_ids=ids, labels=ids).loss
        n = ids.numel() - ids.shape[0]            # the first token of a block has no target
        total += loss.item() * n
        count += n
    return math.exp(total / count)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--blocks", type=int, default=300)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    data = {k: np.load(DATA / "cpt" / f)[:args.blocks] for k, f in SETS.items()}
    systems = [("base", BASE_MODEL, None), ("instruct", INSTRUCT_MODEL, None)]
    systems += [(r, BASE_MODEL, str(RUNS / r / "adapter")) for r in args.runs]
    results = {}
    for name, path, adapter in systems:
        model = load_base(path, adapter).eval()
        results[name] = {k: round(perplexity(model, v, args.batch), 3) for k, v in data.items()}
        print(name, results[name])
        del model
        if device() == "cuda":
            torch.cuda.empty_cache()
    write_json(RUNS / "ppl.json", {"blocks": {k: len(v) for k, v in data.items()}, "ppl": results})


if __name__ == "__main__":
    main()
