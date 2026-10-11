# PHANTOM method assumptions and limits

## Detection

SAR vessel candidates are evidence-bearing detections with a model score, not identities. CA-CFAR's closed-form false-alarm threshold assumes independent single-look exponential intensity. Multilook Gamma clutter, heavy-tailed K clutter, sea-state transitions, correlated pixels and target-contaminated reference windows require empirical checks or model-specific thresholds.

## Uncertainty

Temperature scaling calibrates probabilities only for a related distribution and does not make a poorly ranked detector accurate. Split conformal intervals have marginal finite-sample coverage under exchangeability of calibration and test examples. Scene, region, season, orbit or sea-state distribution shift can violate that assumption. Report per-condition coverage and interval width.

BH FDR correction needs valid null p-values. Raw neural objectness/confidence scores are not p-values. Calibrate null score tails on representative held-out no-target sea patches, then test empirical FDR and spatial dependence.

## AIS interpretation

AIS messages may be missing because of reception coverage, transmission intervals, equipment, processing, timestamp mismatch or data access limits. A spatial mismatch can also be due to SAR image displacement, uncertain orbit/geolocation, target radial velocity or assignment ambiguity. Keep separate: raw SAR score, calibrated vessel probability, AIS coverage reliability, track association probability, unmatched probability and posterior dark probability.

An unmatched SAR detection is not proof of identity, intentional AIS disabling, or illegal activity. All briefs must state this limitation.
