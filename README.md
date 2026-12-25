# PHANTOM
A reproducible framework for SAR maritime surveillance and probabilistic intelligence
 
## Status (December 2026)
In progress. 159 tests pass. A full-scene inference run on real xView3 Sentinel-1 data is complete.
Accuracy, false-alarm rate and AIS association performance are not yet reported.
 
## Verified full-scene run
| Item | Value |
|---|---|
| Scene | xView3 validation b1844cde847a3942v, VV |
| Raster | 28,676 x 24,512 px, 10 m, EPSG:32631 |
| Tiles | 896 at 1,024 px, 128 px overlap (227 empty, skipped) |
| Candidates / retained | 23,493 / 9,837 after cross-tile axis-aligned IoU deduplication |
| Runtime | 1,323.7 s (~22 min), CPU |
| Provenance | SHA-256 of raster and checkpoint, config hash, Git commit, software versions |
 
The detector was trained for one epoch on HRSID as a diagnostic. The run shows that the pipeline
executes reproducibly; it does not show how many predictions are vessels. The input is assumed to be
calibrated sigma0 in dB; this has not been verified from the TIFF metadata.
 
## Data integrity: HRSID
The validation and test splits contain identical images with conflicting annotations. The cases are
recorded in the evidence register and the official splits are preserved. Source scenes are split
before tiling in this pipeline.
 
## Environment and tests
Supported: Python 3.11 to 3.12 (3.12 is the baseline).
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e ".[dev]"
python -m pytest -q      # 159 passing at the current revision
 
Passing tests and synthetic smoke tests are not scientific validation.
 
## Scientific boundaries
- An SAR detection without an AIS match is an unmatched detection, not proof of a dark vessel or wrongdoing.
- Detector scores are not probabilities until calibrated on held-out data.
- Benjamini-Hochberg applies to valid null p-values, never to raw network scores.
- Split conformal coverage is marginal and assumes exchangeability.
 
## Remaining evidence gates
1. Annotation-based full-scene evaluation
2. At least three real scenes under distinct conditions, against CA, OS and K-CFAR
3. Held-out calibration and empirical conformal coverage
4. Real AIS association and coverage experiments
5. 60+ question grounded-LLM evaluation with bootstrap intervals
6. Docker, CI, latency benchmarks and end-to-end integration
