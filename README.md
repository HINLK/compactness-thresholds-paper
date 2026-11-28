# Radial sensitivity of compactness thresholds in anisotropic uniform-density stars

Author: Jiangyi Gu (顾姜弋)  
Contact: gjy447793348@gmail.com

This repository contains the Python scripts and manuscript sources for the paper
"Radial sensitivity of compactness thresholds in anisotropic uniform-density stars".

## Contents

- `compactness-response.tex` — manuscript source
- `verify_response.py` — anisotropic TOV integration; reproduces Table 1
- `verify_series.py` — high-precision Taylor-series check; reproduces the series checks
- `plot_response.py` — reproduces Figure 1 (`response-kernels.pdf`)
- `finite_response.py` — reproduces Figure 2 (`finite-response.pdf`) and Table 2 (`convergence-table.tex`)
- `README.md` — this file
- `LICENSE` — code license (MIT) and documentation license (CC BY 4.0)
- `CITATION.cff` — citation metadata for this software archive

All scripts should be run from the repository root, in the same directory.

## Requirements

- Python 3.8 or later
- `verify_response.py`: standard library only
- `verify_series.py`: `mpmath`
- `plot_response.py`: `numpy`, `matplotlib`
- `finite_response.py`: `numpy`, `matplotlib`, `mpmath`

Install the third-party dependencies with:

```bash
python3 -m pip install mpmath numpy matplotlib
```

The manuscript requires XeLaTeX with Latin Modern Roman and Noto Serif CJK SC
installed. Run `xelatex compactness-response.tex` twice.

## Reproduction commands

Run from the repository root:

```bash
python3 verify_response.py     # TOV integration, Table 1
python3 verify_series.py       # high-precision series check
python3 plot_response.py       # Figure 1: response-kernels.pdf
python3 finite_response.py     # Figure 2 and Table 2
```

`finite_response.py` may take several minutes because it performs high-precision
series checks and finite-amplitude scans. By default, outputs are written to the
current directory. Use `--out-dir DIR` to write outputs elsewhere.

Expected outputs:

- `response-kernels.pdf` — Figure 1
- `finite-response.pdf` — Figure 2
- `convergence-table.tex` — Table 2

## License

The Python code in this repository is released under the MIT License.
The manuscript text and documentation are released under the Creative Commons
Attribution 4.0 International License (CC BY 4.0).
See the `LICENSE` file for details.

## Citation

If you use this code, please cite the archived software record:

Jiangyi Gu, *Radial sensitivity of compactness thresholds in anisotropic
uniform-density stars — Code and Scripts*, Zenodo,
https://doi.org/10.5281/zenodo.XXXXXXX (2026).

The DOI placeholder will be replaced by the Zenodo DOI after publication.
Citation metadata is also provided in `CITATION.cff`.

## Data and code availability

All numerical inputs are specified in the manuscript. The Python scripts in this
repository reproduce Tables 1–2, the high-precision series checks, and Figures
1–2.