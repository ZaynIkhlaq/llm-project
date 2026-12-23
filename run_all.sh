#!/usr/bin/env bash
# Runs the whole pipeline in order. Every step is skipped if its output exists,
# so the script can be restarted after an interruption.
#
#   BUDGET=8000000 bash run_all.sh        # tokens per CPT run
#
# With HF_TOKEN set, adapters and logs are uploaded after each stage.
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")"
BUDGET=${BUDGET:-8000000}
CORPUS_ID=${CORPUS_ID:-1LxAFGZEiDb0pJTO07FjWzHScsws882Sg}   # Assignment 1 corpus on Google Drive
push() { if [ -n "${HF_TOKEN:-}" ]; then python src/push_hub.py "$@" || echo "upload failed, continuing"; fi; }
# With UPLOAD_URL set, each finished run is also copied there (HTTP PUT), so a lost runtime costs one step.
save() {
  if [ -n "${UPLOAD_URL:-}" ]; then
    tar czf /tmp/$1.tgz --exclude=ckpt --exclude=_upload "${@:2}" && curl -s -m 900 -T /tmp/$1.tgz "$UPLOAD_URL/$1.tgz" || echo "copy failed, continuing"
  fi
}
# A run that another machine already finished and copied to UPLOAD_URL is downloaded instead of repeated.
fetch() {
  if [ -n "${UPLOAD_URL:-}" ] && [ ! -f "runs/$1/log.json" ]; then
    if curl -sf -m 900 -o /tmp/$1.in.tgz "$UPLOAD_URL/$1.tgz" && tar xzf /tmp/$1.in.tgz 2>/dev/null && [ -f "runs/$1/log.json" ]; then
      echo "fetched $1 from the upload copy"
    fi
  fi
}
step() { echo; echo "=== $(date -u +%H:%M:%S) $* ==="; }

# ---- Stage 1: data
if [ ! -f data/raw/train.txt ]; then
  step "download Assignment 1 Urdu corpus"
  mkdir -p data/raw
  curl -sL -o data/raw/corpus.zip "https://drive.usercontent.google.com/download?id=${CORPUS_ID}&export=download&confirm=t"
  unzip -j -o -q data/raw/corpus.zip data/train.txt data/val.txt -d data/raw
  rm data/raw/corpus.zip
fi
if [ ! -f data/cpt/stats.json ]; then
  step "prepare CPT data"
  python src/prep_cpt.py --urdu-train data/raw/train.txt --urdu-val data/raw/val.txt --budget-tokens "$BUDGET"
fi
if [ ! -f data/sft/stats.json ]; then
  step "prepare SFT data"
  python src/prep_sft.py
fi
save data-stats data/cpt/stats.json data/sft/stats.json

cpt() {  # cpt <percent Urdu>
  fetch "cpt-u$1"
  if [ ! -f "runs/cpt-u$1/log.json" ]; then
    step "CPT with $1% Urdu"
    python src/train_cpt.py --urdu-ratio "$(python -c "print($1/100)")" --name "cpt-u$1" --budget-tokens "$BUDGET"
    save "cpt-u$1" "runs/cpt-u$1"
    push
  fi
}
sft() {  # sft <name> [cpt run]
  fetch "$1"
  if [ ! -f "runs/$1/log.json" ]; then
    step "SFT $1"
    if [ -n "${2:-}" ]; then python src/train_sft.py --name "$1" --cpt-adapter "runs/$2/adapter"
    else python src/train_sft.py --name "$1"; fi
    save "$1" "runs/$1"
    push
  fi
}

# ---- Stages 2 and 3: the main model first, then the comparison runs
cpt 75
sft sft-direct
sft sft-cpt-u75 cpt-u75
step "upload merged final model"; push --final sft-cpt-u75:cpt-u75
cpt 50
sft sft-cpt-u50 cpt-u50
cpt 100
sft sft-cpt-u100 cpt-u100

# ---- Stage 4: evaluation (the judge runs from the notebook, see notebooks/run_colab.ipynb)
step "perplexity"
python src/eval_ppl.py --runs cpt-u100 cpt-u75 cpt-u50
save ppl runs/ppl.json
step "generate answers to the 60 evaluation prompts"
python src/generate.py --sft sft-direct sft-cpt-u75:cpt-u75 sft-cpt-u100:cpt-u100 sft-cpt-u50:cpt-u50
save generations runs/generations.jsonl
push
step "ALL DONE"
