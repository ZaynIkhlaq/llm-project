---
license: apache-2.0
base_model: Qwen/Qwen2.5-0.5B
language:
- ur
- en
pipeline_tag: text-generation
library_name: transformers
tags:
- urdu
- lora
- continual-pretraining
---

# Qwen2.5-0.5B Urdu–English assistant

`Qwen/Qwen2.5-0.5B` (the base model, not the Instruct one) adapted into a small assistant that
answers in Urdu and in English. CS-417 Large Language Models semester project, NUST SEECS.

Two training steps, both LoRA, both on a free Colab T4:

1. **Continual pre-training** on 8M tokens: 75% Urdu (our Assignment 1 corpus, cleaned and
   deduplicated) and 25% English replay text (FineWeb).
2. **Instruction tuning** in ChatML on 14,698 bilingual chats (Urdu instructions, English
   instructions, English↔Urdu translation), loss on the reply only.

The weights at the top of this repo are the merged final model (base + CPT adapter + SFT
adapter). Every adapter from every run is under `adapters/`, and the logs and evaluation
outputs are under `results/`.

Code, report and how to reproduce: https://github.com/ZaynIkhlaq/llm-project

Try it in the browser: https://urdu.deeznust.com

## Use it

```python
import math, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

name = "ZaynIkhlaq/qwen2.5-0.5b-urdu-english"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval()

# The base checkpoint never trained <|im_end|>: it shares one output embedding with about
# 2,500 unused tokens. Merge that group back into <|im_end|> so replies stop.
END = tok.convert_tokens_to_ids("<|im_end|>")
w = torch.nn.functional.normalize(model.get_output_embeddings().weight.detach().float(), dim=1)
GROUP = ((w @ w[END]) > 0.999).nonzero().flatten()

class MergeEndGroup(LogitsProcessor):
    def __call__(self, input_ids, scores):
        merged = scores[:, END] + math.log(len(GROUP))
        scores[:, GROUP] = -float("inf")
        scores[:, END] = merged
        return scores

chat = [
    {"role": "system", "content": "You are a helpful bilingual assistant. Answer in Urdu when the user writes in Urdu and in English when the user writes in English."},
    {"role": "user", "content": "صبح کی سیر کے تین فائدے بتائیں۔"},
]
enc = tok(tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True),
          return_tensors="pt", add_special_tokens=False)
out = model.generate(**enc, max_new_tokens=256, do_sample=False, repetition_penalty=1.1,
                     eos_token_id=[END, tok.convert_tokens_to_ids("<|endoftext|>")],
                     logits_processor=LogitsProcessorList([MergeEndGroup()]))
print(tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True))
```

Use the system prompt above: it is the one the model was tuned with.

## Results

Perplexity on held-out text (300 blocks of 512 tokens each; lower is better):

| Model | Urdu | English (FineWeb) | English (WikiText-2) |
|---|---|---|---|
| Qwen2.5-0.5B base | 16.39 | 20.56 | 16.77 |
| Qwen2.5-0.5B-Instruct | 17.67 | 22.07 | 18.24 |
| CPT, 100% Urdu | 6.39 | 24.67 | 20.29 |
| **CPT, 75% Urdu (this model's first step)** | **6.82** | **20.83** | **17.77** |
| CPT, 50% Urdu | 7.35 | 20.49 | 17.39 |

Scores from an LLM judge (Gemini 3.8 Flash, 1 to 5) on 60 bilingual prompts (QA,
summarisation, translation):

| System | Overall | Urdu prompts | Urdu fluency | English prompts | Translation chrF |
|---|---|---|---|---|---|
| Qwen2.5-0.5B base | 1.81 | 1.53 | 1.17 | 2.08 | 3.7 |
| Qwen2.5-0.5B-Instruct, its default prompt | 2.85 | 1.98 | 1.57 | 3.72 | 7.6 |
| Direct SFT, no CPT | 3.65 | 2.94 | 2.67 | 4.36 | 32.8 |
| **This model (CPT 75% Urdu, then SFT)** | **3.87** | **3.31** | **3.60** | 4.43 | 41.0 |

The full analysis is in the
[project report](https://github.com/ZaynIkhlaq/llm-project/blob/main/report/report.pdf).

## Limits

This is a 0.5B model trained for a few GPU-hours. It writes fluent Urdu and follows simple
instructions in both languages, but it gets facts wrong (it will name the wrong capital city
with full confidence), its Urdu summaries often copy the passage, and its translations are
loose. Do not rely on it for anything factual.

## Training data

- Urdu text: course Assignment 1 corpus (not redistributed here).
- English replay: `HuggingFaceFW/fineweb` (sample-10BT).
- Instructions: `large-traversaal/urdu-instruct`, `yahma/alpaca-cleaned`, `Helsinki-NLP/opus-100` (en-ur).
