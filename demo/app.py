"""Live demo: bilingual chat with the final model (CPT then SFT, merged weights).

    pip install gradio transformers torch
    python demo/app.py                       # loads the model from the Hugging Face Hub
    MODEL=path/to/merged python demo/app.py  # or a local folder

Runs on CPU (a few words per second) and on GPU. Hosted at https://urdu.deeznust.com (see demo/DEPLOY.md).
"""
import math
import os
from threading import Thread

import gradio as gr
import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList,
                          StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer)

MODEL = os.environ.get("MODEL", "ZaynIkhlaq/qwen2.5-0.5b-urdu-english")
SYSTEM_PROMPT = (
    "You are a helpful bilingual assistant. Answer in Urdu when the user writes "
    "in Urdu and in English when the user writes in English."
)

if os.environ.get("TORCH_THREADS"):
    torch.set_num_threads(int(os.environ["TORCH_THREADS"]))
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


class Cancelled(StoppingCriteria):
    """Lets the Stop button end generation instead of leaving it running in the background."""

    def __init__(self):
        self.stop = False

    def __call__(self, input_ids, scores, **kwargs):
        return self.stop


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    return " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)


def reply(message, history, creative, max_new_tokens):
    chat = [{"role": "system", "content": SYSTEM_PROMPT}]
    chat += [{"role": m["role"], "content": text_of(m["content"])} for m in history[-6:]]
    chat.append({"role": "user", "content": message})
    prompt = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    cancel = Cancelled()
    sampling = dict(do_sample=True, temperature=0.7, top_p=0.9) if creative else dict(do_sample=False)
    options = dict(
        **enc, max_new_tokens=int(max_new_tokens), repetition_penalty=1.1, eos_token_id=stop_ids,
        pad_token_id=tok.pad_token_id, logits_processor=LogitsProcessorList([MergeEndGroup()]),
        stopping_criteria=StoppingCriteriaList([cancel]), streamer=streamer, **sampling)

    def run():
        try:
            model.generate(**options)
        finally:
            streamer.end()      # also after an error, or the loop below would wait forever

    Thread(target=run, daemon=True).start()
    text = ""
    try:
        for piece in streamer:
            text += piece
            yield text
    finally:
        cancel.stop = True


CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;650&family=Noto+Naskh+Arabic:wght@400;600&display=swap');
.gradio-container { max-width: 860px !important; margin: 0 auto !important; }
.gradio-container, .gradio-container * { font-family: 'Inter', 'Noto Naskh Arabic', system-ui, sans-serif; }
#head { text-align: center; padding: 18px 0 2px; }
#head h1 { font-size: 1.7rem; font-weight: 650; margin: 0; letter-spacing: -0.01em; }
#head p { margin: 6px 0 0; opacity: .72; font-size: .98rem; }
/* Urdu reads right to left, English left to right: let each paragraph pick its own direction. */
.gradio-container p, .gradio-container li, .gradio-container span, .gradio-container button, textarea {
  unicode-bidi: plaintext; text-align: start; }
#head p, #head h1, #note { text-align: center; }
.message { font-size: 1.04rem !important; line-height: 1.75 !important; }
#note { text-align: center; opacity: .62; font-size: .85rem; padding: 6px 0 14px; }
"""

HEAD = """
<div id="head">
  <h1>اردو · English assistant</h1>
  <p>Ask in Urdu or in English and it answers in the same language.</p>
  <p dir="rtl">اردو یا انگریزی میں پوچھیں، جواب اسی زبان میں ملے گا۔</p>
</div>
"""

NOTE = """
<div id="note">
  A 0.5B model (Qwen2.5-0.5B, continual pre-training on Urdu + instruction tuning) running on a small CPU server, so it is
  slow and it gets facts wrong. Course project, CS-417, NUST SEECS ·
  <a href="https://huggingface.co/ZaynIkhlaq/qwen2.5-0.5b-urdu-english" target="_blank">model</a> ·
  <a href="https://github.com/ZaynIkhlaq/llm-project" target="_blank">code and report</a>
</div>
"""

THEME = gr.themes.Soft(primary_hue="emerald", neutral_hue="slate", radius_size="lg")

with gr.Blocks(title="Urdu · English assistant") as demo:
    gr.HTML(HEAD)
    creative = gr.Checkbox(label="Creative answers (sampling)", value=False, render=False)
    length = gr.Slider(32, 400, value=200, step=8, label="Longest answer (tokens)", render=False)
    gr.ChatInterface(
        reply,
        chatbot=gr.Chatbot(height=460, show_label=False,
                           placeholder="Pick an example below, or type your own question."),
        textbox=gr.Textbox(placeholder="Type a question · اپنا سوال لکھیں", show_label=False),
        examples=[["صبح کی سیر کے تین فائدے بتائیں۔"], ["استاد کے نام چھٹی کی مختصر درخواست لکھیں۔"],
                  ["اس جملے کا انگریزی میں ترجمہ کریں: علم سب سے بڑی دولت ہے۔"],
                  ["Explain photosynthesis in two sentences."], ["Give me three tips for a job interview."],
                  ["Translate into Urdu: The weather is very pleasant today."]],
        additional_inputs=[creative, length],
        additional_inputs_accordion=gr.Accordion("Settings", open=False, render=False),
        cache_examples=False,
    )
    gr.HTML(NOTE)

if __name__ == "__main__":
    demo.queue(max_size=16, default_concurrency_limit=1).launch(
        share=bool(os.environ.get("SHARE")), theme=THEME, css=CSS, footer_links=[])
