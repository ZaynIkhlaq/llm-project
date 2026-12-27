"""Turn the training and evaluation logs into the figures and tables used in the report.

    python src/plots.py

Reads runs/ after a pipeline run. In a fresh clone runs/ is empty, so the published
logs in results/ are used instead and the report can be rebuilt without a GPU.

Writes report/fig/*.png and report/results.md.
"""
import matplotlib
matplotlib.use("Agg")
import math

import matplotlib.pyplot as plt

from common import ROOT, RUNS, read_json

FIG = ROOT / "report" / "fig"
RESULTS = ROOT / "results"      # the published copy of the logs, one flat folder
COLORS = {"cpt-u100": "#c0392b", "cpt-u75": "#2471a3", "cpt-u50": "#1e8449",
          "sft-direct": "#7d3c98", "sft-cpt-u100": "#c0392b", "sft-cpt-u75": "#2471a3", "sft-cpt-u50": "#1e8449"}


def series(history, key):
    pts = [(h["step"], h[key]) for h in history if key in h]
    return [p[0] for p in pts], [p[1] for p in pts]


def cpt_curves(runs):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for name, log in runs.items():
        c = COLORS.get(name)
        label = f"{round(log['urdu_ratio'] * 100)}% Urdu"
        x, y = series(log["history"], "loss")
        k = max(1, len(y) // 40)                     # light smoothing of the training loss
        ys = [sum(y[max(0, i - k):i + 1]) / len(y[max(0, i - k):i + 1]) for i in range(len(y))]
        axes[0].plot(x, ys, color=c, label=label)
        for ax, key in ((axes[1], "eval_ur_loss"), (axes[2], "eval_en_loss")):
            x, y = series(log["history"], key)
            ax.plot(x, y, marker="o", ms=3, color=c, label=label)
    for ax, title in zip(axes, ("CPT training loss", "Validation loss, Urdu", "Validation loss, English")):
        ax.set_title(title)
        ax.set_xlabel("step")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("cross-entropy")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(FIG / "cpt_loss.png", dpi=160)
    plt.close(fig)


def sft_curves(runs):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for name, log in runs.items():
        c = COLORS.get(name)
        label = f"CPT {name.split('-u')[-1]}% Urdu, then SFT" if log.get("cpt_adapter") else "direct SFT"
        x, y = series(log["history"], "loss")
        k = max(1, len(y) // 40)
        y = [sum(y[max(0, i - k):i + 1]) / len(y[max(0, i - k):i + 1]) for i in range(len(y))]
        axes[0].plot(x, y, color=c, label=label)
        x, y = series(log["history"], "eval_loss")
        axes[1].plot(x, y, marker="o", ms=3, color=c, label=label)
    for ax, title in zip(axes, ("SFT training loss", "SFT validation loss")):
        ax.set_title(title)
        ax.set_xlabel("step")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("cross-entropy on the reply")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(FIG / "sft_loss.png", dpi=160)
    plt.close(fig)


def ppl_bars(ppl, cpt):
    names = ["base"] + sorted(cpt, key=lambda n: cpt[n]["urdu_ratio"])
    labels = ["base"] + [f"{round(cpt[n]['urdu_ratio'] * 100)}% Urdu" for n in names[1:]]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, key, title in ((axes[0], "urdu_val", "Urdu perplexity (held-out)"),
                           (axes[1], "english_fineweb", "English perplexity (held-out)")):
        vals = [ppl[n][key] for n in names]
        bars = ax.bar(labels, vals, color=["#7f8c8d"] + [COLORS.get(n, "#2471a3") for n in names[1:]])
        ax.bar_label(bars, fmt="%.2f")
        ax.set_title(title)
        ax.set_ylim(0, max(vals) * 1.18)
    fig.tight_layout()
    fig.savefig(FIG / "ppl.png", dpi=160)
    plt.close(fig)


def judge_bars(summary):
    systems = list(summary["systems"])
    fig, ax = plt.subplots(figsize=(11, 3.8))
    w = 0.8 / len(systems)
    groups = ["all", "urdu", "english"]
    palette = ["#7f8c8d", "#b9770e", "#d4ac0d", "#7d3c98", "#2471a3", "#c0392b", "#1e8449"]
    for i, s in enumerate(systems):
        vals = [summary["systems"][s][g]["overall"] or 0 for g in groups]
        bars = ax.bar([j + i * w for j in range(len(groups))], vals, w, label=s, color=palette[i % len(palette)])
        ax.bar_label(bars, fmt="%.2f", fontsize=6.5)
    ax.set_xticks([j + w * (len(systems) - 1) / 2 for j in range(len(groups))])
    ax.set_xticklabels(["all 60 prompts", "Urdu answers", "English answers"])
    ax.set_ylabel("judge score (1-5)")
    ax.set_ylim(0, 5.4)
    ax.legend(ncol=4, fontsize=8, loc="upper center")
    ax.set_ylim(0, 6.4)
    fig.tight_layout()
    fig.savefig(FIG / "judge.png", dpi=160)
    plt.close(fig)


def find_logs():
    """Return (source folder, {run name: log path}). Never mixes runs/ with results/."""
    logs = {p.parent.name: p for p in sorted(RUNS.glob("*/log.json"))}
    if logs or any((RUNS / f).exists() for f in ("ppl.json", "judge_summary.json")):
        return RUNS, logs
    return RESULTS, {p.name.removesuffix(".log.json"): p for p in sorted(RESULTS.glob("*.log.json"))}


def main():
    source, logs = find_logs()
    if not logs and not any((source / f).exists() for f in ("ppl.json", "judge_summary.json")):
        raise SystemExit(f"no logs found in {RUNS} or {RESULTS}")    # keep the existing report files
    print("reading logs from", source)
    FIG.mkdir(parents=True, exist_ok=True)
    cpt = {n: read_json(p) for n, p in logs.items() if n.startswith("cpt-")}
    sft = {n: read_json(p) for n, p in logs.items() if n.startswith("sft-")}
    md = []
    if cpt:
        cpt_curves(cpt)
    if sft:
        sft_curves(sft)
    if (source / "ppl.json").exists():
        ppl = read_json(source / "ppl.json")["ppl"]
        if cpt:
            ppl_bars(ppl, cpt)
        md += ["## Perplexity", "", "| model | Urdu val | English (FineWeb) | English (WikiText-2) |", "|---|---|---|---|"]
        md += [f"| {n} | {v['urdu_val']:.2f} | {v['english_fineweb']:.2f} | {v['english_wikitext2']:.2f} |"
               for n, v in ppl.items()]
    if (source / "judge_summary.json").exists():
        summary = read_json(source / "judge_summary.json")
        judge_bars(summary)
        md += ["", f"## Judge scores ({summary['judge_model']})", "",
               "| system | subset | task | fluency | language | overall | right language | chrF |", "|---|---|---|---|---|---|---|---|"]
        for s, d in summary["systems"].items():
            for g in ("all", "urdu", "english", "qa_ur", "qa_en", "sum_ur", "sum_en", "tr_en_ur", "tr_ur_en"):
                b = d[g]
                md.append(f"| {s} | {g} | {b['task']} | {b['fluency']} | {b['language']} | {b['overall']} | "
                          f"{b['right_language']} | {b.get('chrF', '')} |")
    for name, log in {**cpt, **sft}.items():
        md.append(f"\n- {name}: {log['steps']} steps, batch {log['batch']}, lr {log['lr']}, rank {log['rank']}, "
                  f"{log['precision']}, {log['minutes']} min")
    (ROOT / "report" / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
