"""Recreate response-kernels.pdf in the current directory.

Run with Python 3, NumPy and Matplotlib. An optional argument sets the output path.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def kernel_and_cumulative(x, s):
    """Normalized density and its integral from 0 to x for a given surface lapse."""
    u = 1 - s**2
    z = np.sqrt(1 - u*x)
    norm = 2 * ((2*s)**3 - (3*s - 1)**3) / (3*u)
    weight = (3*s - z)**2 / (z*norm)
    integral = 2 * ((3*s - z)**3 - (3*s - 1)**3) / (3*u*norm)
    return weight, integral


def plot(output):
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["DejaVu Serif"],
        "font.size": 10, "mathtext.fontset": "cm",
        "axes.linewidth": .75, "axes.labelsize": 12,
        "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
        "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, (density, cumulative) = plt.subplots(1, 2, figsize=(6.45, 2.94))
    fig.subplots_adjust(left=.090, bottom=.20, top=.81, right=.974, wspace=.42)
    x = np.linspace(0, 1, 2001)
    curves = [
        (1/3, "Pressure pole", "#174E79", "-"),
        (1/2, "DEC", "#A44614", "--"),
    ]
    for s, label, color, style in curves:
        weight, integral = kernel_and_cumulative(x, s)
        for ax, y in [(density, weight), (cumulative, integral)]:
            ax.plot(x, y, color=color, ls=style, linewidth=2.0, label=label)

    ticks = [0, .25, .5, .75, 1]
    tick_labels = ["0", "0.25", "0.5", "0.75", "1"]
    for ax in (density, cumulative):
        ax.set_xlabel(r"$x=(r/R)^2$")
        ax.set_xlim(0, 1)
        ax.set_xticks(ticks, tick_labels)
        ax.grid(axis="y", color="#d8d8d8", linewidth=.45)
        ax.set_axisbelow(True)
        ax.tick_params(direction="out", length=3, width=.65)
    density.set_ylim(0, 6.25)
    density.set_ylabel(r"$k_s(x)$", labelpad=5)
    cumulative.set_ylim(0, 1.025)
    cumulative.set_yticks(ticks, tick_labels)
    cumulative.set_ylabel(r"$F_s(x)$", labelpad=4)
    handles, labels = density.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(.52, 1.0), fontsize=10, handlelength=2.5,
               handletextpad=.65, columnspacing=2.5)
    fig.savefig(output, metadata={
        "Title": "Radial response weights at the central pressure pole and dominant energy threshold",
        "Creator": "Matplotlib",
    })
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path,
                        default=Path("response-kernels.pdf"))
    plot(parser.parse_args().output)
