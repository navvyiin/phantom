# PHANTOM delivery roadmap — all ten modules are in scope

The project is not complete merely because a module has a folder or a numerical test. The master specification and traceability matrix are authoritative. The schedule below is a sequencing plan; none of the data-backed milestones is complete until its evidence is committed.

## Milestone 0 — environment and reproducibility

**Build:** environment lock, configuration, manifest conventions, CI, numeric foundations and evidence paths.

**Acceptance:** install in a fresh Python 3.12 environment; native NumPy/SciPy imports exit without fatal errors; all tests pass with optional ML dependency installed; Docker builds; a run records source hashes, config hash, commit, seed and library versions.

## Milestone 1 — SAR scene data and CFAR baselines

**Build:** STAC search, three scene manifests, calibration/geocoding, pixel-row timing, orbit-state checks, full-scene tiles, clutter fits, CA/OS/K-CFAR, ROC and QQ plots. Simulate and measure SAR PSF/matched filter/CLEAN and compare against an interferometer dirty beam.

**Acceptance:** complete source-to-output lineage; no scene leakage; full-scene GeoJSON/GeoParquet outputs; measured null false-alarm rates with confidence intervals; orbit/geolocation/Doppler residuals; astrophysics simulation figure and quantitative comparison.

## Milestone 2 — detector and model ablations

**Build:** train a YOLO-OBB or rotated detector, vessel-length head, custom PyTorch loss, VV/VH/angle/auxiliary channels, speckle-aware augmentation and sea-state ablations.

**Acceptance:** chip and full-scene precision/recall/F1/mAP at several IoU thresholds; false alarms per 100 km²; model/checkpoint/config/seed; compared against all three CFAR baselines.

## Milestone 3 — calibration, conformal and multiple testing

**Build:** temperature scaling, ECE/reliability, ensemble/dropout decomposition, length/detection conformal intervals, valid null p-values and BH.

**Acceptance:** held-out calibration, empirical coverage and interval width, reliability plots, null FDR simulations and real-scene evidence with exchangeability/dependence caveats.

## Milestone 4 — AIS fusion and spatial point process

**Build:** CV Kalman and curvilinear models, time alignment, motion displacement correction/explanation, Mahalanobis gates, Hungarian/association probabilities, coverage-aware posterior, synthetic AIS on/off injection and Poisson anomaly tests.

**Acceptance:** confusion matrix, precision/recall/F1/Brier/reliability across simulation settings; real-scene association diagnostics; local density anomaly significance with null calibration; explicitly no intent inference from absence alone.

## Milestone 5 — geospatial engineering and analytics

**Build:** STAC, COG/Zarr, GeoParquet/DuckDB (or PostGIS), idempotent Prefect flow, KDE, Gi*, Moran's I, temporal change-point analysis and operational KPIs.

**Acceptance:** repeat-run idempotency and checksum tests; schema/integration tests; synthetic hotspot/change recovery; per-scene KPI table and sensitivity analyses.

## Milestone 6 — LLM analyst and evaluation

**Build:** typed DB tools, Responses API function calling, RAG, evidence-number guard, automatic PDF brief, 60+ database-grounded question suite and two agent designs.

**Acceptance:** exact database gold answers, tool and number provenance, numeric hallucination audit, correct abstention on unanswerable prompts, paired bootstrap confidence intervals and tool-call/latency traces.

## Milestone 7 — deployment and research outputs

**Build:** FastAPI, GeoJSON, chat/map UI, logs, ONNX export/benchmark, Docker, CI, failure-case gallery, 12–20 page report, demo video and Substack write-up.

**Acceptance:** fresh clean deployment; API and demo use a saved real-scene run; per-scene total latency/cost; report metrics re-created from raw predictions and labels; all final deliverables present.

## Time estimate

A 16-week part-time plan is a plausible target, not a guarantee. Full-scene SAR IO and training may dominate the schedule. Continue all scientific and engineering modules, but parallelise literature/physics, data preparation and LLM tooling only where their outputs do not rely on unvalidated detections.
