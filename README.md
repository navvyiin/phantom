# PHANTOM

**Physics-Informed Dark Vessel Detection and Conversational Maritime Intelligence**

PHANTOM is a full-scope research and engineering project. It combines Sentinel-1 SAR physics, classical sea-clutter detection, oriented-box GeoAI, rigorous uncertainty, AIS data association, reproducible geospatial engineering, spatial statistics, a tool-grounded LLM analyst, evaluation, and deployment.

> **Important scientific boundary:** an SAR detection without a matching AIS report is an *unmatched detection*, not proof of a dark vessel or wrongdoing. PHANTOM must account for detection error, acquisition timing, moving-target displacement, orbit/geolocation uncertainty, AIS reception coverage, message gaps, and association ambiguity. Outputs must report evidence and limitations rather than infer intent.

## Scope guarantee

The complete requirement register is `docs/MASTER_SPEC.md`. The traceability table `docs/TRACEABILITY_MATRIX.md` maps **every requested feature** to a target file, derivation, test, quantitative result, and evidence artifact. A module is not complete merely because a directory exists. Its acceptance gate requires (1) analysis/derivation, (2) runnable implementation, and (3) quantitative validation. Do not mark a gate complete until its evidence is saved.

## Repository map

```text
src/phantom/
  physics/       radar equation, sigma0 calibration, SAR/orbit geometry, Kepler check,
                 moving-target offset, Doppler, PSF/dirty-beam/matched-filter/CLEAN
  statistics/    Gamma/K/Weibull MLE/AIC, QQ and ROC support, CFAR threshold analysis
  detection/     CA/OS/K-CFAR, OBB GWD loss, speckle-aware transforms, length head,
                 channel adapters, train/evaluate entry points
  uncertainty/   temperature scaling, ECE/reliability, ensemble decomposition,
                 split conformal intervals and FDR
  fusion/        constant-velocity and curvilinear motion, Kalman, Hungarian gating,
                 association probabilities, Poisson point process, injection simulation
  data/          STAC search, manifest/checksums, raster tiling, idempotent stages, alert outbox
  storage/       SQL schema, DuckDB/GeoParquet adapters
  analytics/     KDE, Getis-Ord Gi*, Moran's I, temporal change-point tests and KPIs
  agent/         typed query tools, RAG, claim provenance, two-agent evaluation, briefs
  api/           FastAPI service, GeoJSON detections and analyst endpoint
frontend/        chat/map starter interface
configs/         experiment and pipeline configurations
workflow/        Prefect orchestration
math appendix/   complete derivations and assumptions
```

## Environment and the terminal crash

Use **Python 3.12** as the reproducible baseline for the initial build. The supplied terminal log shows Python 3.13, NumPy/SciPy native-import `Windows fatal exception: access violation` messages, and then a pytest summary of `18 passed, 1 skipped`; the skipped test was the PyTorch GWD test because `torch` had not yet been installed at the time of that test run. This is not a clean pass. The exact root cause cannot be established from the log alone. This release caps the initial support range at Python 3.11–3.12 and pins conservative NumPy/SciPy ranges while Windows 3.13 is independently reproduced in CI.

In PowerShell, from a **fresh** checkout/folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e ".[dev]"
python -c "import numpy, scipy; print('NumPy', numpy.__version__, 'SciPy', scipy.__version__)"
python -m pytest -q
```

At the current revision, the test suite has **57 passing tests** in the project authoring environment. Run the same command in a fresh Python 3.12 environment on your machine and keep the resulting test log with the project evidence. A local pass is still separate from real-scene scientific validation.

Install extras only when beginning those modules:

```powershell
python -m pip install -e ".[geo]"
python -m pip install -e ".[ml]"
python -m pip install -e ".[api]"
python -m pip install -e ".[orchestration]"
python -m pip install -e ".[llm,report]"
```

For a clean GPU install, choose the PyTorch wheel from the official installer based on operating system and CUDA driver before installing the rest of `.[ml]`. Do not assume that the default pip command enables CUDA.

Run the no-data numerical smoke test:

```powershell
python examples/numerical_demo.py
```

The smoke test uses synthetic data. It is not a Sentinel-1 experiment and must not be cited as vessel-detection performance.

## Data and reproducibility rules

* Keep source scenes, annotations, AIS inputs, derived rasters, and experiment outputs outside Git. Store a versioned manifest with source URI/identifier, checksum, terms, acquisition time, processing parameters, software version and split membership.
* Split by source scene (and where feasible by region/date/orbit) before creating tiles. Never let overlapping tiles from one scene leak into multiple splits.
* Operational geolocation uses Sentinel-1 product annotations and precise orbit products. The two-body Kepler propagator is an explicit **validation comparison** against precise state vectors, not a replacement for them.
* Report both chip metrics and complete-scene metrics, plus false alarms per 100 km², uncertainty, latency and conditions.
* All calibration and threshold analyses operate on calibrated linear intensity/power, not display-scaled screenshots.
* BH is applied to valid null p-values calibrated against a null model, never directly to raw neural confidence scores.
* The standard conformal guarantee is marginal and assumes exchangeability. Report empirical coverage by scene/condition and do not imply guarantees under arbitrary distribution shift.

## Current scope versus completed science

The package now includes reference implementations for the workstreams that were missing from the initial numerical prototype, including Sentinel-1 SAFE annotation readers, line-time interpolation, a trainable length-regression head, and a RAG wrapper that actually injects retrieved source-tagged notes into the LLM tool loop. It also includes explicit module interfaces, derivations, data contracts, and validation requirements. Real-scene training metrics, operational AIS fusion, and measured end-to-end latency cannot be truthfully claimed until real data are downloaded and the experiments are run. `docs/TRACEABILITY_MATRIX.md` identifies those evidence gates individually. **No synthetic result is labelled as real-scene evidence.**

## Quality gates before calling PHANTOM complete

1. Every row in `docs/TRACEABILITY_MATRIX.md` has runnable code and a test/evidence artifact.
2. At least three real Sentinel-1 scenes with distinct conditions are processed end to end.
3. Chip and full-scene metrics are evaluated on scene-disjoint splits against CA-CFAR, OS-CFAR and K-CFAR baselines.
4. Required plots and all seven mathematical appendix derivations are in the report.
5. AIS injection results and real-scene association diagnostics are reported separately.
6. The 60+ question LLM test suite compares two agent designs with bootstrap confidence intervals and includes unanswerable questions.
7. Docker, CI, API, tool-call/latency logging, ONNX benchmarking, PDF brief, demo recording, and Substack write-up are complete.
