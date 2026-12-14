import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator

INK, BLUE, CLAY = "#253742", "#257379", "#B45C34"


def panel(ax, labels, title):
    ax.set_ylim(-.5, 2.5)
    ax.set_yticks([2, 1, 0], labels)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=9))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:+.2f}" if x else "0"))
    ax.tick_params(axis="both", length=0, pad=8, labelsize=10)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color="#E5E9E9", lw=.8)
    ax.axvline(0, color="#6E7982", lw=1.1)
    ax.text(-.48, 1.12, title, transform=ax.transAxes, fontsize=12, weight="bold")


def interval(ax, y, result, color):
    delta = result["difference"]
    ax.plot(result["ci95"], [y, y], lw=2, color=color, solid_capstyle="round")
    ax.scatter(delta, y, s=52, color=color, zorder=4, edgecolor="white", linewidths=.8)
    ax.text(1.02, y, f"{delta:+.4f}", transform=ax.get_yaxis_transform(),
            color=color, va="center", fontsize=10, weight="bold")


def main():
    parser = argparse.ArgumentParser(description="Plot the SciFact generator comparison.")
    parser.add_argument("comparison", type=Path, help="JSON saved by compare.py")
    args = parser.parse_args()
    shared = json.loads(args.comparison.read_text())
    paths = [Path(shared[key]) for key in ("first", "second")]
    runs = [json.loads((p / "summary.json").read_text()) for p in paths]
    configs = [json.loads((p / "protocol.json").read_text())["config"]["run"] for p in paths]
    models = [c["generator"].split("/")[-1].split("-Instruct")[0] for c in configs]
    if any(c["dataset"] != "scifact" or not c["match_lengths"] or not c["include_neutral"]
           for c in configs):
        parser.error("Use two matched SciFact runs with neutral passages enabled.")

    plt.rcParams.update({"text.color": INK, "xtick.color": INK, "ytick.color": INK})
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10.5, 7.2), height_ratios=[1.5, 1])
    fig.subplots_adjust(left=.31, right=.87, top=.79, bottom=.16, hspace=.55)
    fig.text(.04, .933, "SciFact   /   Differences in nDCG@10", fontsize=19, weight="bold")
    fig.text(.04, .883, f"{shared['query_count']} queries    •    5,183 documents    •    "
             f"{len(shared['seeds'])} generation seeds    •    Contriever", fontsize=11)

    panel(top, ["Neutral − Expansion", "HyDE − Expansion", "HyDE − Neutral"],
          "Matched within each generator")
    keys = ["neutral_minus_expansion", "paired_comparisons", "hyde_minus_neutral"]
    for model, run, x, offset, color in zip(models, runs, [.51, .80], [.16, -.16], [BLUE, CLAY]):
        top.text(x, 1.12, f"●  {model}", transform=top.transAxes, color=color, fontsize=10)
        for i, key in enumerate(keys):
            interval(top, 2 - i + offset, run[key]["ndcg@10"], color)

    panel(bottom, ["Expansion", "Neutral", "HyDE"],
          f"{models[1]} − {models[0]} at the same length across all six inputs")
    for i, method in enumerate(["expansion", "neutral", "hyde"]):
        interval(bottom, 2 - i, shared["second_minus_first"][method]["ndcg@10"], INK)
    limits = [top.get_xlim(), bottom.get_xlim()]
    for ax in (top, bottom):
        ax.set_xlim(min(lo for lo, _ in limits), max(hi for _, hi in limits))

    fig.text(.04, .055, "Dots show mean differences. Lines show 95% paired query-bootstrap "
             "intervals after averaging seeds.", fontsize=10)
    fig.text(.04, .025, "Positive values favor the first method named. Intervals exclude seed "
             "uncertainty and are unadjusted for multiple comparisons.", fontsize=9)
    output = args.comparison.with_suffix(".png")
    fig.savefig(output, dpi=200)
    plt.close(fig)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
