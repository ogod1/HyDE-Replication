import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LABELS = {"query": "Query", "expansion": "Expansion", "neutral": "Neutral", "hyde": "HyDE"}
BLUE, SAGE, CLAY = "#607F8C", "#7FA397", "#C28B77"
INK, GRID, GRAY = "#474747", "#DFDFDA", "#AAA69F"
COLORS = {"query": BLUE, "expansion": CLAY, "neutral": "#9885A6", "hyde": SAGE}

# Reference from VLM4Rec – https://arxiv.org/abs/2603.12625


def load_run(path):
    manifest = json.loads((path / "manifest.json").read_text())
    metrics = json.loads((path / "metrics.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError("Run is not complete")
    expected = set(manifest["comparison_identity"]["query_ids"])
    for result in metrics.values():
        if set(result["per_query"]) != expected or result["query_count"] != len(expected):
            raise ValueError("Metrics and manifest have different query sets")
    return manifest, metrics


def header(fig, title, subtitle):
    fig.suptitle(title, x=.5, y=.96, fontsize=19, fontweight="normal")
    fig.text(.5, .875, subtitle, ha="center", fontsize=10)


def save_figure(fig, output, name, caption, note):
    fig.text(.04, .095, note, fontsize=9)
    fig.text(.04, .06, caption["context"], fontsize=9)
    fig.text(.96, .025, caption["source"], ha="right", fontsize=8)
    for extension in ("png", "svg"):
        fig.savefig(output / f"{name}.{extension}", dpi=300, facecolor="white")
    plt.close(fig)


def plot_metrics(metrics, output, caption):
    methods = [method for method in LABELS if method in metrics]
    y = np.arange(len(methods))
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.2), sharey=True)
    fig.subplots_adjust(left=.15, right=.95, top=.73, bottom=.23, wspace=.25)
    header(fig, "Figure 1. Retrieval quality", "Same evaluated queries | Higher is better")
    for ax, metric, title in zip(axes, ("ndcg@10", "recall@100"), ("nDCG@10", "Recall@100")):
        values = [metrics[method]["mean"][metric] for method in methods]
        ax.barh(y, values, height=.32, color=[COLORS[m] for m in methods])
        for row, value in zip(y, values):
            ax.annotate(f"{value:.3f}", (value, row), xytext=(0, 13),
                        textcoords="offset points", ha="center", fontsize=10)
        ax.set(title=title, xlabel="Mean score (0–1)", xlim=(0, 1),
               yticks=y, yticklabels=[LABELS[m] for m in methods])
        ax.set_xticks(np.linspace(0, 1, 6))
        ax.grid(axis="x")
        padding = max(0, 3 - len(methods)) / 2
        ax.set_ylim(len(methods) - .45 + padding, -.55 - padding)
    save_figure(fig, output, "retrieval_metrics", caption,
                ("Bars: query-averaged scores. One generation seed; no seed-variability estimate."
                 if any(m != "query" for m in methods) else "Bars: query-averaged scores. No generation."))


def main():
    parser = argparse.ArgumentParser(description="Plot saved retrieval results.")
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--label", default="")
    args = parser.parse_args()
    manifest, metrics = load_run(args.run)
    identity = manifest["comparison_identity"]
    count = len(identity["query_ids"])
    query_only = set(metrics) == {"query"}
    model = manifest["encoder" if query_only else "generation"]["model"].split("/")[-1]
    label = args.label or ("QUERY BASELINE" if query_only else
                           "SMOKE TEST" if count <= 10 else "SINGLE RUN")
    caption = {
        "context": (f"{label} | {identity['dataset']} / {identity['split']} | {count} queries | "
                    f"{identity['corpus_count']:,} documents" +
                    ("" if query_only else f" | seed {manifest['generation']['seed']}")),
        "source": f"Source: {args.run.as_posix()} | {model}",
    }
    output = args.output or args.run / "figures"
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                         "font.size": 10, "axes.titlesize": 14, "axes.titlepad": 20,
                         "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.spines.bottom": False,
                         "xtick.major.size": 0, "ytick.major.size": 0,
                         "xtick.major.pad": 8, "ytick.major.pad": 10,
                         "axes.labelpad": 12, "grid.color": GRID, "grid.linewidth": .7,
                         "axes.axisbelow": True, "svg.fonttype": "none"})
    plot_metrics(metrics, output, caption)
    print(f"Saved figures to {output}")


if __name__ == "__main__":
    main()
