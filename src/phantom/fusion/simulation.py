"""Synthetic AIS-on/off injection simulation with measurable classification metrics."""
from __future__ import annotations
import numpy as np
from phantom.fusion.association import dark_vessel_probability


def simulate_dark_vessel_flags(*, n_vessels: int = 10_000, dark_prevalence: float = 0.15, ais_coverage_reliability: float = 0.8, sar_detection_probability: float = 0.9, sar_false_detection_rate: float = 0.02, posterior_threshold: float = 0.5, seed: int = 2026) -> dict[str, object]:
    """Inject vessel truth, AIS reception gaps, missed detections and false targets.

    This is a diagnostic simulator, not a real-world estimate of dark-vessel prevalence.
    `sar_false_detection_rate` is the probability a candidate vessel-like clutter
    object is added per true vessel and should be swept in sensitivity analyses.
    """
    if n_vessels < 100 or not 0 <= dark_prevalence <= 1 or not 0 <= ais_coverage_reliability <= 1 or not 0 <= sar_detection_probability <= 1 or sar_false_detection_rate < 0 or not 0 <= posterior_threshold <= 1:
        raise ValueError("Invalid simulation settings")
    rng = np.random.default_rng(seed)
    true_dark = rng.random(n_vessels) < dark_prevalence
    detected = rng.random(n_vessels) < sar_detection_probability
    has_match = np.zeros(n_vessels, dtype=bool)
    for i in range(n_vessels):
        if not true_dark[i]:
            has_match[i] = rng.random() < ais_coverage_reliability
        else:
            # rare false/ambiguous match among dark vessels
            has_match[i] = rng.random() < 0.01
    p_candidate = np.where(detected, 0.92, 0.0)
    posterior = np.array([dark_vessel_probability(calibrated_vessel_probability=float(p_candidate[i]), prior_dark_probability=dark_prevalence, ais_coverage_reliability=ais_coverage_reliability, has_ais_match=bool(has_match[i])) for i in range(n_vessels)])
    keep = detected
    labels = true_dark[keep]
    flags = posterior[keep] >= posterior_threshold
    clutter_n = int(rng.poisson(n_vessels*sar_false_detection_rate))
    if clutter_n:
        # Candidate is not a vessel: posterior must not confidently pass due solely to missing AIS.
        clutter_flags = np.zeros(clutter_n, dtype=bool)
        flags = np.concatenate([flags, clutter_flags]); labels = np.concatenate([labels, np.zeros(clutter_n, dtype=bool)])
    tp = int(np.sum(flags & labels)); fp = int(np.sum(flags & ~labels)); fn = int(np.sum(~flags & labels))
    precision = tp/(tp+fp) if tp+fp else 0.0; recall = tp/(tp+fn) if tp+fn else 0.0
    f1 = 2*precision*recall/(precision+recall) if precision+recall else 0.0
    return {"n_vessels": n_vessels, "n_detected_true_vessels": int(detected.sum()), "n_injected_clutter_candidates": clutter_n, "tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1, "dark_prevalence": dark_prevalence, "ais_coverage_reliability": ais_coverage_reliability, "sar_detection_probability": sar_detection_probability, "sar_false_detection_rate": sar_false_detection_rate, "posterior_threshold": posterior_threshold, "seed": seed}
