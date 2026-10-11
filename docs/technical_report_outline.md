# Technical report outline (12–20 pages plus references/appendix as permitted)

1. Abstract, question and contributions
2. System architecture and reproducibility contract
3. Data sources, scene selection, annotation review, licensing and scene-disjoint splits
4. SAR physics, radiometric calibration, range-Doppler geometry, orbit/row timing and moving-target correction
5. Astrophysics analogy: SAR PSF, radio-interferometer dirty beam, matched filter, CLEAN and false discoveries
6. Clutter distributions: likelihoods, MLE, AIC, QQ plots and goodness-of-fit
7. CFAR methodology: CA, OS and K; Neyman–Pearson threshold; calibration/ROC results
8. GeoAI detector and custom loss, vessel-length head and channel/sea-state ablations
9. Calibration, ensembles, aleatoric/epistemic uncertainty, conformal coverage and BH
10. AIS tracking, curvilinear motion, probabilistic association and Poisson anomaly tests
11. Data engineering, storage schema, idempotent orchestration and provenance
12. Spatial/temporal analytics and KPIs
13. LLM tool calling, RAG, numeric grounding and automatic briefs
14. LLM evaluation: 60+ gold questions, two designs, bootstrap confidence intervals and refusals
15. Interface, ONNX/runtime/cost measurements and deployment
16. Results, physically explained failure-case gallery, limitations, conclusion
17. Mathematical appendix with all required derivations

Include enough method detail to reproduce every result. All tables and plots must point to run IDs and versioned artefacts.
