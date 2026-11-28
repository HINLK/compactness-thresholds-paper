"""Reproduce the finite-amplitude figure and convergence tests.

Run python3 finite_response.py in the source directory with Matplotlib, NumPy
and mpmath installed. Pass --out-dir DIR to change the output location.
"""
import argparse
from functools import lru_cache
from math import log2
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mpmath as mp
import numpy as np

from verify_response import critical_u as rk_root, integrate
from verify_series import critical_u as series_root


# The profile is Q(x)=1-c*x. The last two entries are (pole, DEC) slopes.
PROFILES = [
    (0, 1, r"1", 1 / 36, 14 / 81),
    (1, 1, r"1-x", 7 / 1440, 71 / 1215),
    (4, 3, r"1-4x/3", -1 / 360, 74 / 3645),
]
THRESHOLDS = [
    ("Pressure pole", 0., 8 / 9, "#174E79"),
    ("Dominant energy condition", .5, .75, "#A44614"),
]


def profile_fn(index):
    numerator, denominator = PROFILES[index][:2]
    c = numerator / denominator
    return lambda x: 1 - c * x


@lru_cache(maxsize=None)
def reference(index, target, eps):
    numerator, denominator = PROFILES[index][:2]
    kappa = mp.inf if target == 0 else mp.mpf(1)
    c = mp.mpf(numerator) / denominator
    amplitude = mp.mpf(str(eps))
    return float(series_root(kappa, c, amplitude, 60))


@lru_cache(maxsize=None)
def rk(index, target, eps, n):
    return rk_root(eps, profile_fn(index), n, target)


def convergence():
    print("Grid refinement: maximum errors across all profiles/thresholds/signs")
    print("N  max_root_error  order  max_centred_slope_error_at_same_h  order")
    h = .001
    grid_rows = []
    for n in (128, 256, 512):
        root_error, slope_error = 0., 0.
        for i in range(len(PROFILES)):
            for _, target, _, _ in THRESHOLDS:
                errors = []
                for e in (-h, h):
                    errors.append(rk(i, target, e, n) - reference(i, target, e))
                root_error = max(root_error, *map(abs, errors))
                slope_error = max(slope_error, abs((errors[1] - errors[0]) / (2*h)))
        root_order, slope_order = (None, None) if not grid_rows else (
            log2(grid_rows[-1][1] / root_error), log2(grid_rows[-1][3] / slope_error))
        grid_rows.append((n, root_error, root_order, slope_error, slope_order))
        print(*grid_rows[-1])
    assert root_order > 3.8 and slope_order > 3.8

    print("Amplitude refinement at N=1024: Q=1, DEC")
    print("h  u(-h)-u(0)  u(+h)-u(0)  Dminus  Dplus  Dcentre  centred_error  order")
    amplitude_rows = []
    target = .5
    n = 1024
    for h in (.004, .002, .001):
        base = rk(0, target, 0., n)
        lower = rk(0, target, -h, n) - base
        upper = rk(0, target, h, n) - base
        minus, plus = -lower / h, upper / h
        centred = (plus + minus) / 2
        error = abs(centred - PROFILES[0][4])
        order = log2(amplitude_rows[-1][6] / error) if amplitude_rows else None
        amplitude_rows.append((h, lower, upper, minus, plus, centred, error, order))
        print(*amplitude_rows[-1])
    assert 1.98 < order < 2.02
    return grid_rows, amplitude_rows


def check_pressure(index, target, eps, root):
    """Sample both pressures or test the absence of an earlier reciprocal-pressure zero."""
    n = 1024
    q = profile_fn(index)
    v, samples = integrate(root, eps, q, n, record=True)
    residual = abs(v - target)
    if target == 0:
        assert all(vx > 0 for x, vx in samples if x > 0)
    else:
        for x, vx in samples:
            assert vx > 0
            pr = 1 / vx - 1
            pt = pr + eps * x * q(x) / (3 * root)
            if x > 0:
                assert max(abs(pr), abs(pt)) < 1
            else:
                assert abs(pr - 1) < 1e-10 and pr == pt
    return residual


def plot_curves(output):
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["DejaVu Serif"],
        "mathtext.fontset": "cm", "font.size": 10,
        "axes.labelsize": 12, "axes.titlesize": 10.5, "axes.linewidth": .65,
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
        "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
    })
    fig, axes = plt.subplots(2, 2, figsize=(6.45, 4.5), sharex=True)
    fig.subplots_adjust(left=.135, bottom=.14, top=.92, right=.975, wspace=.33, hspace=.29)
    amplitudes = np.linspace(-.05, .05, 41)
    largest_residual = 0.
    max_root_error = 0.
    max_truncation = mp.mpf(0)
    print("Finite amplitude: profile threshold  u(-.05)  u(+.05)  remainder(-.05)  remainder(+.05)")
    for column, (title, target, base, color) in enumerate(THRESHOLDS):
        for index, (num, den, label, pole_slope, dec_slope) in enumerate(PROFILES):
            slope = pole_slope if column == 0 else dec_slope
            roots = np.array([reference(index, target, float(e)) for e in amplitudes])
            for e, root in zip(amplitudes, roots):
                err = check_pressure(index, target, float(e), root)
                largest_residual = max(largest_residual, err)
            for e in (-.05, .05):
                max_root_error = max(max_root_error, abs(rk(index, target, e, 1024) -
                                                         reference(index, target, e)))
                c = mp.mpf(num) / den
                kappa = mp.mpf(1) if target else mp.inf
                coarse = series_root(kappa, c, mp.mpf(str(e)), 40)
                fine = series_root(kappa, c, mp.mpf(str(e)), 60)
                max_truncation = max(max_truncation, abs(coarse - fine))
            shift = roots - base
            remainder = shift - amplitudes * slope
            print(label, title, *(f"{v:.13g}" for v in
                  (roots[0], roots[-1], remainder[0], remainder[-1])))
            style = ["-", "--", "-."][index]
            for axis, values in zip(axes[:, column], (1000 * shift, 100000 * remainder)):
                axis.plot(amplitudes, values, color=color, ls=style, lw=2,
                          label=rf"$Q={label}$")
        axes[0, column].set_title(title)
        axes[1, column].set_xlabel(r"Anisotropy amplitude $\epsilon$")
        for axis in axes[:, column]:
            axis.grid(axis="y", linewidth=.5, color="#dddddd")
            axis.set_xlim(-.05, .05)
            axis.set_xticks([-.05, -.025, 0., .025, .05], ["−0.05", "−0.025", "0", "0.025", "0.05"])
    axes[0, 0].set_ylabel(r"$10^3 [u(\epsilon)-u_*]$")
    axes[1, 0].set_ylabel(r"$10^5 [u(\epsilon)-u_*-\epsilon S]$")
    axes[0, 0].legend(loc="upper left", frameon=False, fontsize=9, handlelength=2.4)
    fig.savefig(output, metadata={"Title": "Finite-anisotropy compactness response and linearization error"})
    plt.close(fig)
    assert max_root_error < 1e-10 and largest_residual < 1e-10
    assert max_truncation < mp.mpf('1e-36')
    print("Maximum TOV central residual, all 246 sampled roots:", largest_residual)
    print("Maximum endpoint disagreement, N=1024 RK4 vs series:", max_root_error)
    print("Maximum endpoint change from Taylor order 40 to 60:", mp.nstr(max_truncation, 5))


def write_convergence_table(path, grid_rows, amplitude_rows):
    def scientific(value):
        mantissa, exponent = f"{value:.2e}".split("e")
        return rf"${mantissa}\times 10^{{{int(exponent)}}}$"

    rows = [
        r"\begin{table}[htbp]\centering\small",
        r"\caption{Independent refinements of the radial grid and amplitude step. "
        r"In the upper panel, $E_u$ is the maximum absolute root error across both signs "
        r"and all six profile--threshold pairs, and $E_D$ compares centred differences "
        r"to the series values at the same $h$. The lower panel gives the backward, "
        r"forward and centred slopes for $Q=1$ at DEC saturation. There "
        r"$E_c=|D_c-14/81|$. Orders are base-two logarithms of successive error ratios.}",
        r"\label{tab:convergence}",
        r"\begin{tabular}{rrrrr}\toprule",
        r"\multicolumn{5}{c}{Radial grid refinement, fixed $h=10^{-3}$}\\",
        r"$N$ & $E_u$ & Order & $E_D$ & Order \\ \midrule",
    ]
    def show_order(value):
        return "--" if value is None else f"{value:.2f}"
    for n, root_error, root_order, slope_error, slope_order in grid_rows:
        rows.append(" & ".join([str(n), scientific(root_error), show_order(root_order),
                                scientific(slope_error), show_order(slope_order)]) + r" \\")
    rows.extend([r"\bottomrule\end{tabular}\par\medskip",
                 r"\begin{tabular}{rrrrrr}\toprule",
                 r"\multicolumn{6}{c}{Amplitude refinement, fixed $N=1024$}\\",
                 r"$h$ & $D_-$ & $D_+$ & $D_c$ & $E_c$ & Order \\ \midrule"])
    for h, _, _, minus, plus, centred, error, order in amplitude_rows:
        rows.append(" & ".join([f"{h:.3f}", f"{minus:.8f}", f"{plus:.8f}", f"{centred:.8f}",
                                scientific(error), show_order(order)]) + r" \\")
    rows.extend([r"\bottomrule\end{tabular}", r"\end{table}"])
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("."))
    out = parser.parse_args().out_dir
    out.mkdir(parents=True, exist_ok=True)
    mp.mp.dps = 70
    grid, amplitude = convergence()
    write_convergence_table(out / "convergence-table.tex", grid, amplitude)
    plot_curves(out / "finite-response.pdf")


if __name__ == "__main__":
    main()
