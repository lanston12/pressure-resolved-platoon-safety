# Redistribution scope

This repository contains author-owned research code, simulated records and software measurements. Dependencies are installed separately from PyPI. Their respective terms apply to the installed packages. No vendor library, proprietary controller, vehicle software, article PDF, template or font is included.

| Direct dependency | Use | Upstream license |
|---|---|---|
| [NumPy](https://github.com/numpy/numpy) and [SciPy](https://github.com/scipy/scipy) | Array operations, linear algebra, distributions | BSD-3-Clause, see wheel notices for linked libraries |
| [Numba](https://github.com/numba/numba) and [llvmlite](https://github.com/numba/llvmlite) | Local compilation of simulation kernels | BSD, see wheel notices for LLVM |
| [OSQP](https://github.com/osqp/osqp-python) | Convex quadratic programming | Apache-2.0 |
| [Matplotlib](https://github.com/matplotlib/matplotlib) | Vector plots | Matplotlib license, including historical notices |

The performance controller forms its own condensed matrices in `src/performance.py`. The solver implementation is installed as a dependency. For solver details see Stellato et al., [Mathematical Programming Computation, 2020](https://doi.org/10.1007/s12532-020-00179-2). The independent plant uses an illustrative two-axle model. Published trucks provide physical context only. Codex assisted with derivations, implementation, analysis, figure scripts and documentation.
