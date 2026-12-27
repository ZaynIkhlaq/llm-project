# Bilingual Urdu–English Qwen2.5-0.5B

CS-417 Large Language Models, semester project (NUST SEECS, Fall 2026).

We adapt the base model `Qwen/Qwen2.5-0.5B` into a small assistant that answers in Urdu
and in English, in two steps:

1. **Continual pre-training (CPT)** on our Assignment 1 Urdu corpus mixed with English
   replay text, so the model reads and writes Urdu better without forgetting English.
2. **Supervised fine-tuning (SFT)** on bilingual instructions in ChatML, so it follows
   instructions and replies in the language it was asked in.

- **Try it:** https://urdu.deeznust.com
- **Weights:** https://huggingface.co/ZaynIkhlaq/qwen2.5-0.5b-urdu-english (merged final model, plus every adapter)
- **Report:** [report/report.pdf](report/report.pdf)

## Results

Scores from an LLM judge (Gemini 3.8 Flash, 1 to 5) on 60 bilingual prompts: QA, summarisation
and translation, ten of each per language.

| System | Overall | Urdu prompts | Urdu fluency | English prompts | Translation chrF |
|---|---|---|---|---|---|
| Qwen2.5-0.5B base | 1.81 | 1.53 | 1.17 | 2.08 | 3.7 |
| Qwen2.5-0.5B-Instruct, its default prompt | 2.85 | 1.98 | 1.57 | 3.72 | 7.6 |
| Qwen2.5-0.5B-Instruct, our bilingual prompt | 1.97 | 2.32 | 1.33 | 1.62 | 8.6 |
| Direct SFT, no CPT | 3.65 | 2.94 | 2.67 | 4.36 | 32.8 |
| CPT 100% Urdu, then SFT | 3.84 | 3.24 | 3.27 | 4.43 | 43.3 |
| **CPT 75% Urdu, then SFT (released)** | **3.87** | **3.31** | **3.60** | 4.43 | 41.0 |
| CPT 50% Urdu, then SFT | 3.81 | 3.20 | 3.17 | 4.42 | 36.5 |

Perplexity after CPT alone (lower is better):

| Model | Urdu | English (FineWeb) | English (WikiText-2) |
|---|---|---|---|
| Base | 16.39 | 20.56 | 16.77 |
| CPT, 100% Urdu | 6.39 | 24.67 | 20.29 |
| CPT, 75% Urdu | 6.82 | 20.83 | 17.77 |
| CPT, 50% Urdu | 7.35 | 20.49 | 17.39 |

- **More Urdu in CPT helps Urdu and hurts English**, but only badly with no English at all:
  100% Urdu raises English perplexity by 20%, a 25% English buffer by about 1%.
- **CPT then SFT beats SFT alone** (3.87 against 3.65). The gain is in Urdu fluency and
  translation, not in getting facts right.
- **Where it fails:** facts in Urdu are often wrong, English-to-Urdu translation is poor, and
  Urdu summaries tend to copy the passage. The report has the examples.

![Judge scores](report/fig/judge.png)

The base checkpoint's `<|im_end|>` output embedding is untrained (identical to about 2,480
unused tokens), so LoRA-tuned models never end their turn. `chat_stop` in `src/common.py`
fixes that at decoding; see section 2 of the report.

Everything behind these numbers is in `results/`: training logs, all 420 answers and the
judge's score and reason for each.

## Pipeline

| Stage | Script | What it does |
|---|---|---|
| 1 Data | `src/prep_cpt.py` | Samples the Assignment 1 corpus, removes markup, bad Unicode, garbled OCR and repeated lines, deduplicates, and cuts Urdu and English (FineWeb) text into 512-token blocks |
| 1 Data | `src/prep_sft.py` | Builds 15k bilingual chats from `large-traversaal/urdu-instruct`, `yahma/alpaca-cleaned` and `Helsinki-NLP/opus-100` (en-ur) |
| 2 CPT | `src/train_cpt.py` | LoRA next-token training on a chosen Urdu share (`--urdu-ratio`), same token budget for every run, Urdu and English validation loss logged during training |
| 3 SFT | `src/train_sft.py` | LoRA instruction tuning in ChatML, loss on the reply only, from the base model or from a CPT checkpoint |
| 4 Eval | `src/eval_ppl.py` | Perplexity on held-out Urdu and English |
| 4 Eval | `src/generate.py`, `src/judge.py` | Answers to 60 bilingual prompts (`eval/prompts.jsonl`) from every system, scored by an LLM judge, plus a script check of the answer language and chrF for translation |
| Report | `src/plots.py` | Loss curves and result tables |
| Demo | `demo/app.py` | Gradio chat, live at https://urdu.deeznust.com (how it is hosted: `demo/DEPLOY.md`) |

## Run it

On Google Colab (T4 GPU): open `notebooks/run_colab.ipynb` and run the cells top to bottom.

On any machine with a GPU:

```bash
pip install -r requirements.txt
bash run_all.sh                 # every stage; finished steps are skipped on restart
python src/judge.py --backend openai   # needs JUDGE_BASE_URL, JUDGE_API_KEY, JUDGE_MODEL
python src/plots.py
```

To rebuild the figures and tables without a GPU, run `python src/plots.py` in a fresh clone:
with no `runs/` folder it reads the published logs in `results/`.

Tests for the text cleaning and the judge need no GPU: `pip install pytest && python -m pytest tests`.

`run_all.sh` downloads the Assignment 1 corpus (train/val text) from our course Drive folder.

## Team

Zain Ikhlaq, Okasha Rehman, Shahzil Asif, Muhammad Haadhee Sheeraz Mian
