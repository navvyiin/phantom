# Requirement-to-code traceability matrix

This matrix is the project completeness checklist. `Reference implementation` means useful runnable code exists; `Data/experiment gate` means the required evidence still needs actual data/compute. Update the Evidence column with run IDs/paths only after executing the experiment.

| ID | Required item | Code / documentation target | Mandatory validation / evidence | State at package creation |
|---|---|---|---|---|
| M1.1 | Monostatic radar equation derivation | `physics/radar.py`; appendix A | Unit test and dimensional check | Runnable equation + test |
| M1.2 | σ⁰ calibration chain, noise/LUT conventions | `physics/radar.py`, `physics/sentinel1_safe.py`; appendix A | LUT convention test and product-level calibration comparison | XML LUT reader and synthetic unit tests; real product check pending |
| M1.3 | Bragg sea scattering vs ship dihedral/double-bounce/corner response | `physics/false_alarm_sources.md`; report | Evidence-backed interpretation in report/gallery | Documentation target |
| M1.4 | Range-Doppler geometry | `physics/geometry.py`; appendix B | Synthetic geometry residual | Runnable basics + test |
| M1.5 | Azimuth resolution ~ antenna length/2 | `physics/radar.py`; appendix B | Formula test and assumptions | Runnable + test |
| M1.6 | Kepler propagation and WGS84/Earth-fixed conversion | `physics/orbit.py`, `physics/sentinel1_safe.py` | Compare Kepler propagated states with precise orbit state vectors | Runnable reference and precise-vector XML parser; real orbit comparison pending |
| M1.7 | Per-row acquisition time | `physics/orbit.py`, `physics/sentinel1_safe.py` | Compare line-time metadata; error plot | Timestamp interpolation and annotation reader; product timing integration pending |
| M1.8 | Doppler centroid reproduction | `physics/orbit.py` | Hz residual against annotation | Formula helper; scene experiment pending |
| M1.9 | Moving-ship azimuth shift Δx≈(R/V)vr | `physics/radar.py`; appendix B | Synthetic sweep and offset residual plot | Runnable + test |
| M1.10 | SAR PSF and dirty-beam comparison | `physics/psf.py` | PSF/dirty-beam plot, sidelobes and error/residual metrics | Runnable simulation + test |
| M1.11 | Matched filter and CLEAN-style deconvolution | `physics/psf.py` | Point-source recovery, SNR gain, residual norm | Runnable + test |
| M1.12 | Astro source extraction and large-area null control | `analytics/fdr.py`; appendix H | Simulated null FDR and real-scene p-value calibration | BH primitive exists; null calibration experiment pending |
| M2.1 | Exponential single-look and Gamma multilook derivation | appendix C | Parameter recovery simulation | Derivation + tests required |
| M2.2 | Gamma MLE | `statistics/clutter.py` | Bias/convergence, AIC, QQ | Existing runnable fit |
| M2.3 | K MLE and likelihood | `statistics/clutter.py` | Parameter recovery, finite likelihood | Existing runnable fit; verify on real patch pending |
| M2.4 | Weibull MLE | `statistics/clutter.py` | Parameter recovery, AIC, QQ | Existing runnable fit |
| M2.5 | AIC and QQ plots | `statistics/diagnostics.py` | Saved per-patch plots/table | Code target; real patch plots pending |
| M2.6 | Neyman–Pearson CA-CFAR derivation | `detection/cfar.py`; appendix D | Monte Carlo Pfa CI | Existing CA-CFAR; rerun on clean environment |
| M2.7 | OS-CFAR threshold | `detection/cfar_models.py` | Analytical/modeled Pfa and ROC | Added implementation/test |
| M2.8 | K-CFAR from fitted clutter | `detection/cfar_models.py` | Monte Carlo threshold, saved seed and Pfa CI | Added implementation/test |
| M2.9 | CA/OS/K ROC curves | `statistics/roc.py` | Same labels and area; saved plot/CSV | Added utility; real scenes pending |
| M3.1 | YOLO-OBB/rotated detector train/eval | `detection/train.py`, `evaluate.py`; config | Saved model, training log, scene-disjoint metrics | Adapter added; training pending |
| M3.2 | Vessel-length regression head | `detection/multitask.py`, `detection/length_training.py` | Length MAE/RMSE and interval coverage | Trainable heteroscedastic head with checkpoint/metrics output; label-backed detector-ROI training pending |
| M3.3 | Custom PyTorch GWD loss | `detection/gwd_loss.py` | Forward/gradient tests; comparison ablation | Existing implementation/test |
| M3.4 | Incidence-angle input | `detection/speckle.py`, config | Ablation on/off | Channel composer and config; experiment pending |
| M3.5 | Log-ratio/despeckled channel | `detection/speckle.py` | Numerical sanity + ablation | Added implementation/test |
| M3.6 | VV vs VV+VH ablation | `detection/train.py`; config | Controlled metrics for available dual-pol scenes | Experiment pending; VH availability gated |
| M3.7 | Sea-state ablation | `detection/train.py`; config | Metrics stratified by sea-state group | Experiment pending |
| M3.8 | Chip/full-scene P/R/F1/mAP and false alarms/100 km² | `detection/evaluate.py` | Saved JSON/CSV and bootstrap CIs | Evaluation utility/config; data experiment pending |
| M4.1 | Temperature scaling | `uncertainty/calibration.py` | Before/after NLL, ECE and reliability plot | Added implementation/test |
| M4.2 | ECE and reliability diagrams | `uncertainty/calibration.py` | Saved bin table/plot | Added implementation; scene plot pending |
| M4.3 | Ensembles or MC dropout | `uncertainty/ensemble.py` | Variation/error relation | Utility target; trained ensemble pending |
| M4.4 | Aleatoric/epistemic separation | `uncertainty/ensemble.py` | Synthetic decomposition test; held-out analysis | Added estimator/test; model experiment pending |
| M4.5 | Detection/length conformal prediction | `uncertainty/conformal.py` | Coverage, width, per-scene analysis | Scalar interval primitive exists; held-out coverage pending |
| M4.6 | BH false discoveries full scene | `analytics/fdr.py` | Null p-value audit and empirical FDR | Primitive exists; full-scene calibration pending |
| M5.1 | Constant-velocity Kalman AIS predictor | `fusion/kalman.py` | Simulated trajectory error/covariance | Existing runnable predictor/tests |
| M5.2 | Curvilinear motion | `fusion/motion.py` | Turn trajectory prediction error | Added implementation/test |
| M5.3 | Mahalanobis gate and Hungarian assignment | `fusion/association.py` | Gate and one-to-one assignment tests | Existing implementation/tests |
| M5.4 | Association probabilities incl. unmatched | `fusion/association.py` | Probability sums and calibration | Local probabilities only; global-JPDA distinction documented |
| M5.5 | Dark posterior coverage/timing/false match factors | `fusion/association.py` | Sensitivity and calibration | Baseline posterior exists; empirical calibration pending |
| M5.6 | Spatial Poisson point process anomaly | `fusion/poisson.py` | Null calibration, injected hotspots | Added implementation/test |
| M5.7 | AIS-on/off injection simulation | `fusion/simulation.py` | Precision/recall/F1/Brier/reliability by scenario | Added simulation/tests; real AIS remains separate |
| M6.1 | STAC discovery/ingestion | `data/stac.py` | STAC fixture, source IDs, errors | Added adapter; live provider auth/data pending |
| M6.2 | COG/Zarr raster handling | `data/tiling.py`; geo extra | Read/write, transforms and tile reconstruction | Geo optional implementation target; real scene pending |
| M6.3 | GeoParquet + DuckDB/PostGIS | `storage/duckdb_store.py`, `schema.sql` | Schema/round-trip query test | DuckDB option target; PostGIS deployment optional |
| M6.4 | Prefect/Airflow pipeline orchestration including alert trigger | `workflow/prefect_flow.py`; `data/pipeline.py`; `data/alerts.py` | Idempotent repeated-run and alert-outbox integration tests | Prefect flow now requires `trigger_alert`; alert outbox implementation added; live flow run pending |
| M6.5 | Idempotency, checksums, versioned config/data | `data/manifest.py`, `data/pipeline.py` | No duplicate outputs; stable stage key | Added implementation/tests |
| M6.6 | Unit/integration tests, type hints, CI, Docker | root files/workflow | Fresh Windows/Linux CI and container build | Config updated; clean CI build pending |
| M7.1 | KDE density surfaces | `analytics/spatial.py` | Synthetic kernel recovery/bandwidth sensitivity | Added implementation/test |
| M7.2 | Getis-Ord Gi* | `analytics/spatial.py` | Permutation/null test | Added implementation/test |
| M7.3 | Moran's I | `analytics/spatial.py` | Permutation/null test | Added implementation/test |
| M7.4 | Temporal pass comparison/change point | `analytics/temporal.py` | Injected change and no-change false-positive tests | Added implementation/test |
| M7.5 | Dark ratio, FA/100 km², latency KPI | `analytics/kpis.py` | Unit/denominator tests and per-scene table | Added implementation/test |
| M8.1 | Typed region/size/time detection query | `agent/tools.py` | Schema/input/result unit tests | Added interface; DB integration pending |
| M8.2 | AIS track, density, pass comparison, posterior tools | `agent/tools.py` | Tool contract tests | Typed tool handlers added; live DB integration pending |
| M8.3 | Numerical grounding and post-hoc source checking | `agent/grounding.py` | Unsupported number must fail/abstain | Added implementation/test |
| M8.4 | RAG over product/method/false-alarm notes | `agent/rag.py`, `agent/runner.py`, knowledge base | Retrieval relevance/source-lineage tests and retrieved-context audit | Deterministic lexical retrieval is wired into the tool agent; corpus review pending |
| M8.5 | Automatic brief and PDF with limitations | `agent/briefs.py` | PDF generation and required-content smoke test | Added template/generator; scene-backed brief pending |
| M9.1 | 60+ database-grounded questions | `agent/evaluation.py`, fixtures | Test asserts ≥60 cases and gold source IDs | Generator/format added; real DB gold set pending |
| M9.2 | Compare two agent/prompt designs | `agent/evaluation.py` | Same test cases, paired report | Evaluation harness added; live runs pending |
| M9.3 | Accuracy/tool selection/numeric faithfulness/refusal | `agent/evaluation.py` | Saved metrics by test category | Metric harness added; live runs pending |
| M9.4 | Bootstrap confidence intervals | `agent/evaluation.py` | Deterministic bootstrap tests/report | Added implementation/test |
| M10.1 | FastAPI, detections as GeoJSON | `api/main.py` | API schema/GeoJSON tests | Added minimal app target; service wiring pending |
| M10.2 | Chat-first interface/map verification | `frontend/index.html` | Manual/demo checklist | Starter interface added; live backend wiring pending |
| M10.3 | Agent tool-call/latency logging | `agent/tools.py`, `api/main.py` | Run trace contains tools and timings | Logging schema added; end-to-end integration pending |
| M10.4 | ONNX inference benchmark | `detection/benchmark.py` | Parity, latency, memory CSV | Harness target; trained model pending |
| M10.5 | Cost/latency per full scene | benchmark/output schema | Saved timing and price provenance | Measurement pending |
| D1 | 12–20 page report | `docs/technical_report_outline.md` | Final rendered PDF and section/page audit | Outline only until results exist |
| D2 | Three real scenes | data manifest | Checksums and scene metadata for 3 distinct conditions | Pending acquisition |
| DATA-HRSID | HRSID provisional grouped split and annotation audit | `docs/data_plan.md`; `artifacts/validation/hrsid_provisional_grouped_split_seed2026.json` | Reproducible manifest, source hashes, split integrity, annotation discrepancy review | Manifest validated; source-scene provenance and annotation discrepancy unresolved; detector training pending |
| D3 | Failure gallery with physical reasons | report assets/docs | Sidelobes, ambiguity, wind clutter and false alarms labelled | Pending real-scene results |
| D4 | Demo video | project root/release assets | Playback and provenance review | Pending |
| D5 | Substack write-up | `docs/substack_outline.md` | Claims trace to report results | Outline target; final write-up pending |
