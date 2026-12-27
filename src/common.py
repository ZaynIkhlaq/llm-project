"""Shared settings and helpers for every stage."""
import json
import os
import random
from pathlib import Path

import numpy as np
import torch

BASE_MODEL = "Qwen/Qwen2.5-0.5B"
INSTRUCT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SEED = 42
BLOCK = 512  # tokens per CPT training block

# One system prompt for every model we train or compare, so no system gets an
# easier prompt than another.
SYSTEM_PROMPT = (
    "You are a helpful bilingual assistant. Answer in Urdu when the user writes "
    "in Urdu and in English when the user writes in English."
)

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("PROJECT_DATA", ROOT / "data"))
RUNS = Path(os.environ.get("PROJECT_RUNS", ROOT / "runs"))


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def write_json(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def read_jsonl(path):
    with open(path, encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def pick_precision(model, sample_ids) -> str:
    """Choose mixed precision for this GPU.

    Half precision can overflow in some models. Run one batch both ways and
    keep fp16 only if the loss matches full precision.
    """
    if not torch.cuda.is_available():
        return "fp32"
    ids = sample_ids.to(model.device)
    with torch.no_grad():
        full = model(input_ids=ids, labels=ids).loss.item()
        with torch.autocast("cuda", dtype=torch.float16):
            half = model(input_ids=ids, labels=ids).loss.item()
    ok = np.isfinite(half) and abs(half - full) < 0.05 * max(1.0, abs(full))
    print(f"precision check: fp32 loss {full:.4f}, fp16 loss {half:.4f} -> {'fp16' if ok else 'fp32'}")
    return "fp16" if ok else "fp32"


def load_base(name_or_path=BASE_MODEL, cpt_adapter=None, dtype=None):
    """Load a causal LM. If cpt_adapter is given, merge that LoRA into the weights."""
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(name_or_path, dtype=dtype or torch.float32)
    if cpt_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, cpt_adapter).merge_and_unload()
    return model.to(device())


def chat_stop(model, tok):
    """Decoding settings that let a LoRA-tuned base model end its turn.

    In the base Qwen2.5-0.5B checkpoint the ChatML control tokens were never trained:
    `<|im_end|>` shares one identical output embedding with about 2,500 unused vocabulary
    entries. LoRA does not touch the output embedding, so when the tuned model wants to end
    its turn that probability is split evenly over the whole group, `<|im_end|>` never wins,
    and generation runs on into junk. Here the group is merged back into `<|im_end|>`: its
    logit gets +log(group size) and the other members are masked. For a model whose
    `<|im_end|>` was trained (the official Instruct model) the group is just that token and
    nothing changes.

    Returns (logits_processor, eos_token_ids) for `model.generate`.
    """
    import math
    from transformers import LogitsProcessor, LogitsProcessorList

    end = tok.convert_tokens_to_ids("<|im_end|>")
    w = torch.nn.functional.normalize(model.get_output_embeddings().weight.detach().float(), dim=1)
    group = ((w @ w[end]) > 0.999).nonzero().flatten()
    bonus = math.log(len(group))

    class MergeEndGroup(LogitsProcessor):
        def __call__(self, input_ids, scores):
            merged = scores[:, end] + bonus
            scores[:, group] = -float("inf")
            scores[:, end] = merged
            return scores

    return LogitsProcessorList([MergeEndGroup()]), [end, tok.convert_tokens_to_ids("<|endoftext|>")]
