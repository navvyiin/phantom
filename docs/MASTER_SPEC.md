# PHANTOM — complete project specification and acceptance contract

**Version:** 0.2.0  
**Status:** authoritative scope register; evidence gates are not to be marked complete until executed and saved.

## Mission

Build an auditable system that detects vessels in full Sentinel-1 SAR scenes, combines the evidence with time-aligned AIS under probabilistic inference, quantifies detection and association uncertainty, analyses spatial/temporal anomalies, and exposes the evidence via a tool-grounded LLM analyst and generated intelligence brief. Each module must have: (a) a derivation or analysis, (b) runnable implementation, and (c) quantitative validation.

## Non-negotiable scientific rules

1. A SAR target without a linked AIS message is an **unmatched detection**, not evidence by itself of a dark vessel, illicit conduct, or intent.
2. Keep SAR detection probability, AIS coverage/reception probability, association probability, and posterior dark-vessel probability as distinct variables.
3. Use precise Sentinel-1 orbit products and product geolocation metadata operationally. Propagate a Kepler orbit separately as a validation exercise against precise state vectors.
4. Fit and threshold linear calibrated power/intensity. Never fit clutter distributions to visualisations or dB values without explicitly modelling the transformation.
5. Split by source scene, and preferably region/date/orbit, before tiling. Overlapping chips from a source scene must not span train/calibration/test splits.
6. Do not feed raw neural confidence scores to Benjamini–Hochberg. FDR control needs valid null p-values and justified dependence conditions.
7. Conformal coverage statements must state the exchangeability assumption and be verified empirically on held-out data and by condition.
8. Every metric in an LLM response or PDF brief must trace to a typed tool result or a persisted database query. Unanswerable questions must cause explicit abstention.
9. Never fabricate a real-scene result. Synthetic tests establish code properties, not operational performance.
10. Keep data licences/terms, source ids, checksums, configuration hash, commit, library versions, random seeds, logs and predictions with each run.

# Module 1 — SAR physics, orbital geometry and astrophysics

## 1.1 Analysis and derivations
- Derive the monostatic radar equation and identify transmitted power, antenna gains, wavelength, target radar cross-section, range and losses.
- Explain the distinction between target RCS and distributed-target normalised radar cross-section, sigma-nought (σ⁰).
- Implement a Sentinel-1 calibration chain using product-specific calibration LUTs, thermal-noise information, incidence angle and radiometric convention. Track whether the input LUT represents a calibration amplitude factor or a direct coefficient; verify against product metadata instead of assuming units.
- Explain ocean Bragg scattering and roughness dependence, ship-hull/deck dihedral and multiple-bounce returns, shadow, wake, azimuth/range ambiguities, sidelobes, wind streaks, platforms, wind farms and ice as false-alarm sources.
- Derive range-Doppler geometry, slant/ground-range relationship, Doppler centroid, range resolution, stripmap azimuth resolution (approximately half the physical antenna length under the standard focused stripmap approximation) and the assumptions behind that result.
- Propagate orbital elements with Kepler's equation, solve the eccentric anomaly, derive inertial position/velocity, rotate into Earth-fixed coordinates with an explicitly stated Earth-rotation approximation and WGS84 geodesy, and compare against precise orbit state vectors. Kepler results are for validation, not operational geolocation.
- Compute acquisition time for each pixel row from product line timing metadata; linear interpolation is fallback-only and must be labelled approximate. Reproduce or independently check Doppler centroid from available annotations/state vectors and residual geometry.
- Quantify moving-target azimuth displacement with Δxₐ ≈ (R/V) vᵣ under an explicit sign convention, and compare predicted shift against synthetic moving-target experiments and any suitable real targets. Use that model to explain/correct SAR–AIS offsets with propagated uncertainty.
- Astrophysics/aperture synthesis: simulate a SAR point-spread function (PSF), sidelobes, matched filtering and iterative CLEAN-style deconvolution. Compute a radio-interferometer dirty beam from a sampled Fourier plane and quantitatively compare its response with the SAR PSF. Discuss analogy and differences, not equivalence.
- Connect large-scene ship detection with astronomical source extraction: predeclare null models, calibrate p-values, correct multiplicity, and measure false discoveries over the full searched scene.

## 1.2 Implementation targets
- `src/phantom/physics/radar.py`
- `src/phantom/physics/geometry.py`
- `src/phantom/physics/orbit.py`
- `src/phantom/physics/psf.py`
- `src/phantom/physics/false_alarm_sources.md`
- `docs/mathematical_appendix_working.md`

## 1.3 Quantitative acceptance
- Unit tests for unit conversion, calibration-LUT convention, thermal-noise subtraction, σ⁰/β⁰/γ⁰ conversion, range/azimuth resolution and moving-target displacement.
- Kepler state propagation compared with precise state vectors over each selected scene's orbit/time span; publish position residual distribution and limits of the two-body model.
- Pixel-row acquisition times compared with annotation timestamps; report error distribution. Doppler centroid residuals reported in Hz where metadata allows.
- PSF sidelobe level and matched-filter gain computed from a known synthetic point target; CLEAN residual norm and component recovery compared with ground truth.
- Include a figure comparing SAR PSF and simulated dirty beam, with caveats.

# Module 2 — statistical sea clutter and CFAR

## 2.1 Analysis and derivations
- Derive single-look intensity as exponential under circular complex Gaussian speckle and multilook intensity as Gamma under independent looks.
- Derive the compound-Gaussian K intensity likelihood and implement Gamma, K and Weibull maximum-likelihood fitting. Return parameter estimates, convergence diagnostics, log-likelihood and AIC. Compare using identical finite positive samples.
- Produce QQ plots and goodness-of-fit diagnostics by patch, incidence angle, polarization and sea state. Account for spatial dependence and target contamination.
- Derive CA-CFAR from Neyman–Pearson testing. Under independent exponential cells, use α = N(Pfa^(-1/N) − 1) for a threshold against the reference-cell mean.
- Implement OS-CFAR with order-statistic threshold calibrated to target Pfa, and a K-distribution CFAR threshold under fitted compound-Gaussian clutter. If a threshold is found numerically/Monte Carlo, save the seed, sample count and Monte Carlo uncertainty.
- Generate ROC and precision-recall curves for CA-CFAR, OS-CFAR, K-CFAR and the deep detector under common labels and evaluation regions.

## 2.2 Implementation targets
- `src/phantom/statistics/clutter.py`
- `src/phantom/statistics/diagnostics.py`
- `src/phantom/statistics/roc.py`
- `src/phantom/detection/cfar.py`
- `src/phantom/detection/cfar_models.py`

## 2.3 Quantitative acceptance
- Parameter-recovery simulation for all fitted distributions; report bias/convergence failures.
- QQ plots and AIC comparison for each selected real ocean patch and model family.
- For each CFAR detector, Monte Carlo Pfa with binomial confidence interval, plus empirical Pfa on held-out ocean-only regions.
- ROC curves across the three or more full scenes and comparable area-normalised false alarms.

# Module 3 — GeoAI vessel detection

## 3.1 Analysis and implementation
- Train an oriented-box detector using YOLO-OBB or Rotated Faster R-CNN on an explicitly versioned HRSID/SSDD-compatible dataset and evaluate transfer on xView3-SAR/full-scene examples. Record label conversions and angle conventions.
- Add a vessel-length regression head and document whether length labels are measured, provided, derived from oriented boxes, or estimated. Quantify label uncertainty and unit conversions.
- Implement at least one custom PyTorch component. The selected component is Gaussian Wasserstein distance for rotated boxes, supplemented where useful by speckle-aware augmentation or an attention block.
- Include incidence angle as a model input channel and a log-ratio/despeckled channel where the source product supports it.
- Run controlled ablations: VV versus VV+VH (only where both bands exist), incidence angle on/off, auxiliary channel on/off, sea-state covariates on/off, and custom versus baseline box loss.
- Use scene-disjoint splits. Validate on image chips and complete scenes, not just chips.

## 3.2 Implementation targets
- `src/phantom/detection/gwd_loss.py`
- `src/phantom/detection/speckle.py`
- `src/phantom/detection/multitask.py`
- `src/phantom/detection/train.py`
- `src/phantom/detection/evaluate.py`
- `configs/detector.yaml`

## 3.3 Quantitative acceptance
- Precision, recall, F1 and mAP at multiple IoU thresholds on chip and full-scene data.
- False alarms per 100 km², with area denominator and border/excluded regions documented.
- Confidence intervals via scene-level bootstrap, when enough independent scenes exist.
- Ablation table for VV/VH, incidence angle, auxiliary/log-ratio channel, sea-state inputs and loss choice.
- Comparison with CA-CFAR, OS-CFAR and K-CFAR at comparable operating points.

# Module 4 — uncertainty, calibration and FDR

## 4.1 Analysis and implementation
- Apply temperature scaling on a held-out calibration split. Report expected calibration error, reliability diagrams, Brier score and negative log-likelihood.
- Implement deep ensembles or MC dropout. Separate aleatoric uncertainty (conditional observation/label ambiguity) from epistemic uncertainty (variation due to model/data uncertainty) with a documented estimator.
- Implement split conformal prediction for vessel-length intervals and a stated detection/set prediction procedure where appropriate. Report nominal coverage, empirical coverage, interval width and condition/scene breakdown.
- Control full-scene false discoveries using Benjamini–Hochberg on valid null p-values produced by a calibrated null model or held-out null samples. Test sensitivity to spatial dependence and, where necessary, report more conservative alternatives.

## 4.2 Implementation targets
- `src/phantom/uncertainty/calibration.py`
- `src/phantom/uncertainty/ensemble.py`
- `src/phantom/uncertainty/conformal.py`
- `src/phantom/analytics/fdr.py`

## 4.3 Quantitative acceptance
- Calibration curve/ECE before and after temperature scaling on held-out scenes.
- Aleatoric and epistemic uncertainty diagnostic versus empirical errors.
- Conformal coverage and average interval width on untouched data, including the exchangeability caveat.
- BH simulation under null and mixed null/alternative settings with empirical FDR, power and dependence limitations.

# Module 5 — probabilistic AIS fusion

## 5.1 Analysis and implementation
- Predict each AIS track to each SAR acquisition time using a constant-velocity Kalman filter; include covariance and correct coordinate reference system.
- Implement a curvilinear/constant-turn-rate model for manoeuvring tracks and compare it against constant velocity on simulated turns or real tracks with ground truth.
- Apply Mahalanobis-distance gating and Hungarian assignment. Compute pairwise likelihoods, unmatched probabilities and association probabilities. Distinguish a global one-to-one assignment from exact joint JPDA marginals unless a full joint algorithm is implemented.
- Explicitly model AIS reception/coverage reliability, time alignment, AIS gaps, SAR false-positive probability, geolocation uncertainty, motion displacement, false matches and prior dark-vessel probability. Estimate/calibrate parameters from evidence or sensitivity sweeps.
- Model vessel arrivals/unmatched detections as a spatial Poisson point process; test whether local unmatched counts are anomalous against an estimated background intensity. Correct multiplicity and test sensitivity to inhomogeneous traffic/coverage.
- Validate by injecting synthetic vessels with known AIS on/off status, controlled reporting gaps and error, and score the dark-vessel flag.

## 5.2 Implementation targets
- `src/phantom/fusion/kalman.py`
- `src/phantom/fusion/motion.py`
- `src/phantom/fusion/association.py`
- `src/phantom/fusion/poisson.py`
- `src/phantom/fusion/simulation.py`

## 5.3 Quantitative acceptance
- Injection simulator: precision, recall, F1, Brier score, reliability diagram and confusion matrix for AIS-on/off cases across coverage/error scenarios.
- Real-scene match rate, matched/unmatched counts, acquisition-time deltas, distance residuals and sensitivity to gate size.
- Calibration and sensitivity ranges for the posterior; no assertion of intent from an unmatched contact.

# Module 6 — data engineering and reproducible orchestration

## 6.1 Analysis and implementation
- Discover scene assets via STAC (configurable STAC API, including ASF/Copernicus where access and terms allow).
- Ingest calibrated rasters as COG or Zarr; persist detections/tracks as GeoParquet with DuckDB or PostGIS query support.
- Build stages: discover/ingest → validate metadata → calibrate/geocode → tile → detect → uncertainty/FDR → AIS predict/associate → spatial analytics → store → alert/brief.
- Orchestrate with Prefect or Airflow. Make each stage idempotent using deterministic stage keys, source checksums, configuration hash and model version. Use atomic output writes and do not overwrite immutable inputs.
- Version data/configs, type all interfaces, add unit/integration tests, Docker and CI. Track source ID, checksum, software versions, commit, random seed, warnings and outputs.

## 6.2 Implementation targets
- `src/phantom/data/stac.py`
- `src/phantom/data/manifest.py`
- `src/phantom/data/tiling.py`
- `src/phantom/data/pipeline.py`
- `src/phantom/storage/schema.sql`
- `src/phantom/storage/duckdb_store.py`
- `workflow/prefect_flow.py`
- `src/phantom/data/alerts.py` (idempotent alert outbox and notifier hook)
- `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml`

## 6.3 Quantitative acceptance
- Re-running the same stage with identical inputs/config produces the same stage key and does not duplicate/overwrite outputs.
- Integration tests from STAC item fixture through tile manifest and stored detections.
- Schema, checksum and lineage checks; fresh-environment Docker/CI pass.

# Module 7 — spatial analytics and maritime KPIs

## 7.1 Analysis and implementation
- Kernel density estimation (KDE) for vessel density surfaces with projected CRS, bandwidth sensitivity and edge correction where applicable.
- Getis–Ord Gi* hotspot analysis and Moran's I global spatial autocorrelation under a declared spatial weights matrix; use permutation tests and multiple-test correction where applicable.
- Temporal comparison over repeated passes; include a change-point test for zone vessel counts or unmatched detections and distinguish changes in traffic from sensor/coverage variation.
- KPIs: dark-vessel ratio (with denominator definition), false alarms per 100 km² and detection latency. Also report scene/area count, match rate, calibration and uptime as supporting metrics.

## 7.2 Implementation targets
- `src/phantom/analytics/spatial.py`
- `src/phantom/analytics/temporal.py`
- `src/phantom/analytics/kpis.py`

## 7.3 Quantitative acceptance
- Synthetic hotspot recovery, Moran's I/Gi* null/permutation tests, bandwidth/weight sensitivity.
- Change-point detection on simulated data with injected rate shifts and false-positive testing under no shift.
- KPI definitions, unit tests and per-scene table in the report.

# Module 8 — tool-grounded LLM maritime analyst and RAG

## 8.1 Analysis and implementation
- Expose typed tool calls for detections by region/size/time, AIS tracks, density calculations, pass comparisons, evidence bundle retrieval and dark-vessel posterior calculation.
- LLM plans tool use and narrates. It is not authoritative for calculation. All factual numerics must derive from tool outputs; use structured response schema with claim-to-source records and a post-hoc provenance validator.
- Build local retrieval over author-written knowledge notes for Sentinel-1 product/calibration conventions, PHANTOM method documentation, statistical assumptions and known false-alarm sources (platforms, wind farms, ice, wind-driven clutter, sidelobes and wakes). Preserve source location/version in retrieved chunks.
- Create an automatic intelligence brief for each scene with counts, ranked candidate contacts with calibrated probabilities, anomalies versus previous pass, provenance, caveats and a mandatory limitations section. Export to PDF.

## 8.2 Implementation targets
- `src/phantom/agent/tools.py`
- `src/phantom/agent/rag.py`
- `src/phantom/agent/grounding.py`
- `src/phantom/agent/briefs.py`
- `src/phantom/api/main.py`

## 8.3 Quantitative acceptance
- Tool contract/schema tests, numeric provenance tests and adversarial test cases with unsupported figures.
- Every brief includes source scene, acquisition time, model/data version, ranked evidence, previous-pass comparison if available and limitations.
- PDF extraction/contents smoke test.

# Module 9 — LLM evaluation

## 9.1 Analysis and implementation
- Create at least 60 questions whose gold answers are computed directly from the database; include selection, region, size, time, track, anomaly, comparison and unanswerable classes.
- Compare at least two agent designs (for example, single-pass tool selection versus plan-then-execute or constrained versus standard prompt) on the identical held-out question set.
- Measure answer accuracy, tool-selection accuracy, numeric faithfulness/hallucinated-number rate, abstention/refusal on unanswerable questions and latency.
- Use paired bootstrap confidence intervals for score differences and report sampling methodology/seeds. Avoid prompt/test leakage.

## 9.2 Implementation targets
- `src/phantom/agent/evaluation.py`
- `tests/fixtures/llm_eval_cases.jsonl`

## 9.3 Quantitative acceptance
- At least 60 populated ground-truth cases; count and coverage are programmatically asserted.
- Two agents evaluated on same cases; accuracy metrics, hallucinated-number rate, refusal performance and latency with bootstrap CIs saved as JSON/CSV.

# Module 10 — API, UI and deployment

## 10.1 Analysis and implementation
- FastAPI service with health, detections-as-GeoJSON, track evidence, pass comparison, brief export and analyst endpoints.
- Chat-first interface with a minimal map/layer display for detection verification.
- Log every agent run: question/request ID, tool call names/arguments (redacting credentials), result IDs, latency, model/prompt version, errors and cost where known.
- Export detector to ONNX when supported and benchmark latency/throughput/memory on chip and full-scene workloads with hardware and batch details.
- Docker reproducible setup, CI, unit/integration/type checks and documented configuration.

## 10.2 Implementation targets
- `src/phantom/api/main.py`
- `frontend/index.html`
- `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml`
- `src/phantom/detection/benchmark.py`

## 10.3 Quantitative acceptance
- API schema and integration tests; valid GeoJSON and response provenance.
- Agent-run trace contains every tool call and per-run latency.
- ONNX versus native inference parity tolerances, throughput/latency and peak memory.
- Cost and latency per scene computed from saved runs, not extrapolated silently from chip-only timing.

# Required deliverables

1. Modular repository with README, Docker, CI, type hints and tests.
2. Technical report 12–20 pages, including all mathematical appendix derivations, methods, results, limitations and references.
3. At least three real Sentinel-1 scenes across different regions/sea conditions, with source manifests and scene-disjoint splits.
4. Detection/uncertainty/CFAR comparison metrics, ROC and QQ plots, reliability and conformal coverage plots, AIS injection and real-match results, and a physically explained failure-case gallery.
5. Working chat/map interface and tool-grounded LLM analyst with at least one generated PDF brief.
6. A demo video showing actual tools and real or clearly labelled synthetic test data.
7. A blog-style Substack write-up explaining the problem, methods, measured results, limitations and astrophysics connection.

# Required mathematical appendix

1. Monostatic radar equation, RCS/σ⁰ and calibration chain.
2. Azimuth resolution, range/Doppler geometry, Doppler centroid and moving-target azimuth displacement.
3. Exponential/Gamma/K/Weibull likelihoods and CFAR threshold derivations (CA, OS and fitted K-CFAR).
4. Gaussian Wasserstein oriented-box loss, or a fully derived and documented replacement.
5. Kalman predict/update, curvilinear propagation and Mahalanobis gate.
6. Split-conformal finite-sample coverage guarantee and its assumptions.
7. Benjamini–Hochberg procedure, valid null p-values and dependency caveats.
8. SAR PSF/dirty beam/matched filtering/CLEAN equations and numerical comparison.
9. Spatial Poisson point-process likelihood and anomaly test.

## Definition of project completion

PHANTOM is complete only when all traceability rows have code and saved evidence, all ten modules pass acceptance, all required deliverables exist, and conclusions are supported by reproducible runs on real scenes. Documentation alone does not complete a module. A stub does not complete a module. A passing unit-test suite does not substitute for real-scene validation.
