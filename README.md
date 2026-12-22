# Bilingual Urdu–English Qwen2.5-0.5B

CS-417 Large Language Models, semester project (NUST SEECS, Fall 2026).

We adapt the base model `Qwen/Qwen2.5-0.5B` into a small assistant that answers in Urdu
and in English, in two steps:

1. **Continual pre-training (CPT)** on our Assignment 1 Urdu corpus mixed with English
   replay text, so the model reads and writes Urdu better without forgetting English.
2. **Supervised fine-tuning (SFT)** on bilingual instructions in ChatML, so it follows
   instructions and replies in the language it was asked in.

Results, figures and the report are added below once the runs finish.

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
| Demo | `demo/app.py` | Gradio chat |

## Run it

On Google Colab (T4 GPU): open `notebooks/run_colab.ipynb` and run the cells top to bottom.

On any machine with a GPU:

```bash
pip install -r requirements.txt
bash run_all.sh                 # every stage; finished steps are skipped on restart
python src/judge.py --backend openai   # needs JUDGE_BASE_URL, JUDGE_API_KEY, JUDGE_MODEL
python src/plots.py
```

`run_all.sh` downloads the Assignment 1 corpus (train/val text) from our course Drive folder.

## Team

Zain Ikhlaq, Okasha Rehman, Shahzil Asif, Muhammad Haadhee Sheeraz Mian
