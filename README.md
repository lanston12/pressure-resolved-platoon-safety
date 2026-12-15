# Pressure-resolved platoon safety

**Version 1.0.0** · Reproducibility files for *Pressure-Resolved Braking Recoverability and Executable Safety Contracts for Heterogeneous Vehicle Platoons Under Asynchronous Control*.

This study uses simulated vehicles and host-computer timings. It covers brake-pressure dynamics, displacement bounds, parameter consistency and asynchronous command entry. The software is a research model. Its assumptions do not establish safety on a road vehicle.

## Quick start

Use 64-bit CPython 3.12 from the repository root. The locked environment was tested on Windows. On Linux use `python3.12 -m venv .venv` and `source .venv/bin/activate` in place of the first two commands. Wheel availability and numerical libraries are platform dependent. Use a fresh clone without line-ending conversion. No MATLAB license is required.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --only-binary=:all: -r requirements-locked.txt
python -m pip check
python checks/quick_check.py
python examples/one_plan.py
python scripts/frozen.py
python scripts/replot.py --png
```

If activation is disabled, run `.\.venv\Scripts\python.exe` for each Python command. The first run includes compiler startup. The quick check screens all five links, checks clock boundaries and runs one physical stop. Expect 16 m/s, a remaining-travel budget of 4.647292 m and PASS. The example rechecks an installed plan (margin 1.442653 m), a short gap and a dispatch 5 ms too late. Both altered queries return UNKNOWN.

The frozen analysis checks SHA-256, recomputes numerical table summaries and the paired effects from 80 records. It also checks a measured calibration sequence. Replotting writes six vector PDFs under `outputs/figures`. The optional PNGs use 600 dpi. Plot fonts and byte streams can differ across machines. Retain full precision for calculations. The numerical comparisons use 1e-7 for saved state or plan checks and 1e-8 for paired statistics. See [the evidence map](docs/EVIDENCE.md).

## Fresh simulations

Choose new output directories each time. A default fleet run makes two 24 s attempts at 16 and 22 m/s. Add `--full` to execute all 106 attempts including the six fault tests. The physical test executes 24 pairs, with `--sample` restricting it to the first pair.

```sh
python scripts/physical.py --destination outputs/pairs
python scripts/run.py --workers 2 --destination outputs/smoke
python scripts/analyze.py outputs/smoke
python scripts/run.py --full --workers 4 --destination outputs/fleet
python scripts/analyze.py outputs/fleet
```

The physical run produces `physical.csv` and one NPZ per pair. The fleet run writes raw states, certifications, timing and event logs, plus a job ledger. Analysis produces `runs.csv` and `summary.csv` and, for the full run, `paired.csv`. Allow several minutes, extra startup time for JIT compilation, and at least 2 GB of free space for a full run. Use fewer workers on a small machine. Wall-clock observations will differ. The fresh fleet uses a fixed service sequence to keep the four methods paired. The historical serial timing studies are analyzed from measurements. See [the parameters and protocols](docs/MODEL.md).

## Availability and license

The frozen subset includes failed and out-of-domain trials. Complete historical raw logs and earlier implementations are omitted. For research access to additional records contact the authors through the corresponding author or open a request in [Issues](https://github.com/lanston12/pressure-resolved-platoon-safety/issues). Please give the record ID and desired signals. This repository makes no claim of reproducing all historical simulations from scratch.

Code and documentation use MIT. Configurations and numerical data use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [LICENSE](LICENSE), [citation metadata](CITATION.cff) and [dependency notices](THIRD_PARTY_NOTICES.md).
