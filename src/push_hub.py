"""Upload adapters, logs and (optionally) the merged final model to one Hugging Face repo.

Layout of the repo:
  /                     merged final model (base + CPT adapter + SFT adapter), loads with transformers
  adapters/<run>/       every LoRA adapter (CPT and SFT runs)
  results/              loss logs, perplexity, generations, judge scores, data statistics

Needs HF_TOKEN in the environment.

    python src/push_hub.py                                   # adapters + results
    python src/push_hub.py --final sft-cpt-u75:cpt-u75       # also the merged model
"""
import argparse
import os
import shutil

from huggingface_hub import HfApi

from common import BASE_MODEL, DATA, ROOT, RUNS

REPO_NAME = "qwen2.5-0.5b-urdu-english"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", default=None, help="sft_run:cpt_run to merge and upload as the main model")
    args = ap.parse_args()

    api = HfApi(token=os.environ["HF_TOKEN"])
    repo = f"{api.whoami()['name']}/{REPO_NAME}"
    api.create_repo(repo, exist_ok=True)

    stage = RUNS / "_upload"
    shutil.rmtree(stage, ignore_errors=True)
    (stage / "results").mkdir(parents=True)
    for run in sorted(p.parent for p in RUNS.glob("*/log.json")):
        if (run / "adapter").exists():
            shutil.copytree(run / "adapter", stage / "adapters" / run.name)
        shutil.copy(run / "log.json", stage / "results" / f"{run.name}.log.json")
    for f in ("ppl.json", "generations.jsonl", "judged.jsonl", "judge_summary.json"):
        if (RUNS / f).exists():
            shutil.copy(RUNS / f, stage / "results" / f)
    for kind in ("cpt", "sft"):
        if (DATA / kind / "stats.json").exists():
            shutil.copy(DATA / kind / "stats.json", stage / "results" / f"data_{kind}_stats.json")
    if (ROOT / "MODEL_CARD.md").exists():
        shutil.copy(ROOT / "MODEL_CARD.md", stage / "README.md")

    if args.final:
        from peft import PeftModel
        from transformers import AutoTokenizer
        from common import load_base
        sft, _, cpt = args.final.partition(":")
        model = load_base(BASE_MODEL, str(RUNS / cpt / "adapter") if cpt else None)
        model = PeftModel.from_pretrained(model, str(RUNS / sft / "adapter")).merge_and_unload()
        model.save_pretrained(stage)
        AutoTokenizer.from_pretrained(BASE_MODEL).save_pretrained(stage)

    api.upload_folder(folder_path=str(stage), repo_id=repo, commit_message="Update adapters and results")
    print("uploaded to https://huggingface.co/" + repo)


if __name__ == "__main__":
    main()
