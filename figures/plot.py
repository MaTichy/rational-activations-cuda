"""Training epoch time for PyTorch and CUDA.

Rebuild from the repository root in an isolated Python 3.11 environment:

    python -m pip install matplotlib==3.11.2 seaborn==0.13.2 pandas==2.3.3
    python -m figures.plot
"""

from io import StringIO
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/epoch-times.svg"
FIGURE_TITLE = "Training epoch time for PyTorch and CUDA"
INK, MUTED = "#182d41", "#44596a"
BLUE, RUST = "#135d86", "#af481c"


def style():
    """Consistent print scales and deterministic SVG identifiers."""
    sns.set_theme(
        context="paper",
        style="ticks",
        font="DejaVu Sans",
        rc={
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": "#92a2ad",
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.linewidth": 0.75,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "legend.fontsize": 10,
            "grid.color": "#dce4e9",
            "grid.linewidth": 0.65,
            "axes.axisbelow": True,
            "legend.frameon": False,
            "svg.fonttype": "path",
            "svg.hashsalt": "cuda-results",
            "savefig.facecolor": "white",
        },
    )


def heading(fig, note):
    fig.text(0.04, 0.94, FIGURE_TITLE, va="top", family="STIXGeneral", weight="bold", fontsize=18)
    fig.text(0.04, 0.94 - 0.35 / fig.get_figheight(), note, va="top", fontsize=10, color=MUTED)


def plot():
    profiles = pd.read_csv(ROOT / "benchmarks/data/fit-profiles.csv").set_index(
        ["implementation", "report"], verify_integrity=True
    )
    # The October comparison uses two individual profiles with matching work counts.
    pair = profiles.loc[[("RationalsModel", 7), ("hulk_boost_rationals", 5)]]
    if not (pair.training_batches.eq(282) & pair.optimizer_calls.eq(28)).all():
        raise ValueError("Unexpected workload in the October 2024 profiles")
    seconds = pair.training_epoch_s.to_numpy()
    fig, ax = plt.subplots(figsize=(9.5, 3.95))
    fig.subplots_adjust(left=0.174, right=0.972, top=0.685, bottom=0.20)
    heading(
        fig,
        "Rational activations   ·   One epoch per implementation   ·   282 batches and 28 optimizer calls each",
    )
    ax.barh([1, 0], seconds, height=0.48, color=[MUTED, BLUE])
    ax.set_yticks([1, 0], ["PyTorch", "CUDA"], fontsize=11, weight="bold")
    ax.set(
        xlim=(0, 28),
        ylim=(-0.55, 1.55),
        xticks=range(0, 26, 5),
        xlabel="Training time per epoch (s)",
    )
    ax.grid(axis="x")
    ax.tick_params(axis="x", length=3, pad=4)
    ax.tick_params(axis="y", length=0, pad=10)
    for y, t in zip([1, 0], seconds, strict=True):
        ax.annotate(
            f"{t:.3f} s",
            (t, y),
            xytext=(7, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=11,
            weight="bold",
        )
    return fig


def main():
    style()
    fig = plot()
    svg = StringIO()
    fig.savefig(
        svg,
        format="svg",
        metadata={"Date": None, "Title": FIGURE_TITLE, "Creator": "Matplotlib and Seaborn"},
    )
    plt.close(fig)
    # Matplotlib leaves spaces after SVG path segments. Keep the output diff-friendly.
    OUT.write_text(
        "".join(line.rstrip() + "\n" for line in svg.getvalue().splitlines()),
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    main()
