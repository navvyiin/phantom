# Implementation and validation matrix

| Module | Primary implementation | Validation evidence | Main failure mode to guard against |
|---|---|---|---|
| 1. SAR physics / geometry | Product-aware sigma0 calibration, incidence angle, range-Doppler geometry, orbit state-vector/annotation checks, moving-target derivation | Calibration consistency checks; geolocation residuals; row/acquisition timing checks; Doppler comparison where data support it | Treating a two-body Kepler orbit as a precision orbit solution; confusing pixel display levels with calibrated power |
| 2. Sea clutter | Gamma, Weibull and K MLE; QQ plots; AIC; CA/OS/K-CFAR | Parameter recovery on simulated data; achieved Pfa on Monte Carlo and homogeneous held-out patches; ROC curves | IID assumptions violated by correlated/multilook/heterogeneous clutter |
| 3. GeoAI | OBB model, length regression, optional incidence and auxiliary channels, custom GWD loss | Chip and full-scene P/R/F1/mAP; false alarms per 100 km²; controlled ablations; matched CFAR baseline | Random tile leakage; inconsistent box-angle conventions; domain shift from chips to scenes |
| 4. Uncertainty | Temperature scaling, ensemble/dropout, conformal regression/detection scores, valid null p-values | ECE/reliability; empirical coverage and interval width; uncertainty/error correlation; FDR checks | Calibration on the test set; treating confidence scores as p-values; coverage claims under shift |
| 5. AIS fusion | CV Kalman filter, covariance gates, assignment, pair likelihoods, calibrated dark posterior | Synthetic injection confusion matrices; Brier/log score; reliability; sensitivity to AIS coverage and false matches | Equating missing AIS with a dark vessel; ignoring timing, projected coordinate system or covariance |
| 6. Engineering | STAC ingestion, COG/Zarr, GeoParquet/DuckDB, orchestration, config/version records, CI | Idempotent rerun; checksums; integration tests; schema validation; lineage completeness | Silent data overwrite; unrecorded preprocessing; large files committed to Git |
| 7. Spatial analytics | KDE, Gi-star/Moran's I, change-point test, operational KPIs | Synthetic hotspot recovery; permutation/null tests; effect sizes and corrected p-values; repeat-pass robustness | Arbitrary spatial weights; multiple testing; confounding by coverage/conditions |
| 8. LLM analyst | Strict typed tools, query functions, evidence-grounded narration, RAG, PDF report | Number provenance audit; tool-call traces; hallucinated-number rate; question-answer cases | Letting the LLM calculate facts from memory or infer unsupported wrongdoing |
| 9. LLM evaluation | 60+ DB-ground-truth questions; baseline and alternative agent design; bootstrap intervals | Accuracy, tool selection, numeric faithfulness, abstention/refusal; paired bootstrap CIs | Evaluating with answers written from the same model output or leaking test answers into prompts |
| 10. Interface / deployment | FastAPI, GeoJSON, chat-first UI, logs, Docker, ONNX inference | Integration tests; per-scene latency and cost; API schema tests; repeatable demo | Reporting chip throughput as full-scene latency; API numbers not tied to stored database results |

## Standard output packet per experiment

1. `config.yaml` and immutable config hash.
2. Source data manifest and scene split manifest.
3. Environment lock/export and commit SHA.
4. Raw predictions and ground-truth references in machine-readable form.
5. Metrics as JSON/CSV plus plots.
6. Log file, runtime, warnings, failed cases and memory/GPU information.
7. A short interpretation note distinguishing measured findings from hypotheses.
