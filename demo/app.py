"""Live demo: bilingual chat with the final model (CPT then SFT, merged weights).

    pip install gradio transformers torch
    python demo/app.py                       # loads the model from the Hugging Face Hub
    MODEL=path/to/merged python demo/app.py  # or a local folder

Works on CPU (a few words per second) and on GPU.
"""
import os
from threading import Thread

import gradio as gr
import torch
import math

from transformers import (AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList,
                          TextIteratorStreamer)

MODEL = os.environ.get("MODEL", "ZaynIkhlaq/qwen2.5-0.5b-urdu-english")
SYSTEM_PROMPT = (
    "You are a helpful bilingual assistant. Answer in Urdu when the user writes "
    "in Urdu and in English when the user writes in English."
)

tok = AutoTokenizer.from_pretrained(MODEL)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(device).eval()
END = tok.convert_tokens_to_ids("<|im_end|>")
stop_ids = [END, tok.convert_tokens_to_ids("<|endoftext|>")]

# The base checkpoint never trained <|im_end|>: it shares one output embedding with about 2,500
# unused tokens, so the tuned model's "end of turn" probability is split over all of them.
# Merge that group back into <|im_end|> so replies stop (same as src/common.py: chat_stop).
_w = torch.nn.functional.normalize(model.get_output_embeddings().weight.detach().float(), dim=1)
GROUP = ((_w @ _w[END]) > 0.999).nonzero().flatten()


class MergeEndGroup(LogitsProcessor):
    def __call__(self, input_ids, scores):
        merged = scores[:, END] + math.log(len(GROUP))
        scores[:, GROUP] = -float("inf")
        scores[:, END] = merged
        return scores


def reply(message, history):
    chat = [{"role": "system", "content": SYSTEM_PROMPT}]
    chat += [{"role": m["role"], "content": m["content"]} for m in history[-6:]]
    chat.append({"role": "user", "content": message})
    prompt = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    Thread(target=model.generate, kwargs=dict(
        **enc, max_new_tokens=300, do_sample=True, temperature=0.6, top_p=0.9,
        repetition_penalty=1.1, eos_token_id=stop_ids, pad_token_id=tok.pad_token_id,
        logits_processor=LogitsProcessorList([MergeEndGroup()]), streamer=streamer)).start()
    text = ""
    for piece in streamer:
        text += piece
        yield text


demo = gr.ChatInterface(
    reply, type="messages",
    title="Urdu–English assistant (Qwen2.5-0.5B, CPT + SFT)",
    description="Ask in Urdu or English. اردو یا انگریزی میں سوال پوچھیں۔",
    examples=["پاکستان کا قومی کھیل کون سا ہے؟", "صبح کی سیر کے تین فائدے بتائیں۔",
              "Translate into Urdu: Knowledge is power.", "Explain photosynthesis in two sentences."],
)

if __name__ == "__main__":
    demo.launch(share=bool(os.environ.get("SHARE")))
