"""Database-grounded LLM evaluation, category coverage and bootstrap comparisons."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

REQUIRED_ANSWERABLE_CATEGORIES = {
    "region", "selection", "size", "time", "track", "anomaly", "comparison"
}


@dataclass(frozen=True)
class EvaluationCase:
    case_id: str
    question: str
    gold_answer: str
    gold_tool_names: tuple[str, ...]
    answerable: bool
    source_record_ids: tuple[str, ...]
    category: str = "general"
    tool_arguments: dict[str, Any] = field(default_factory=dict)


def assert_eval_suite(
    cases: list[EvaluationCase], minimum: int = 60,
    required_categories: set[str] | None = None,
) -> None:
    if len(cases) < minimum:
        raise ValueError(f"Evaluation suite has {len(cases)} cases; minimum is {minimum}")
    ids = [case.case_id for case in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("case_id values must be unique")
    if any(not case.source_record_ids for case in cases if case.answerable):
        raise ValueError("Every answerable case must cite database source record IDs or a query fingerprint")
    if not any(not case.answerable for case in cases):
        raise ValueError("Include unanswerable questions to measure refusal behaviour")
    if required_categories:
        present = {case.category for case in cases if case.answerable}
        missing = required_categories - present
        if missing:
            raise ValueError(f"Evaluation suite lacks required answerable categories: {sorted(missing)}")


def bootstrap_mean_ci(
    values: np.ndarray, *, confidence: float = .95, n_bootstrap: int = 5000, seed: int = 2026,
) -> dict[str, float]:
    x = np.asarray(values, dtype=float).ravel()
    if x.size < 2 or np.any(~np.isfinite(x)) or not 0 < confidence < 1 or n_bootstrap < 100:
        raise ValueError("Invalid bootstrap inputs")
    rng = np.random.default_rng(seed)
    boots = rng.choice(x, size=(n_bootstrap, x.size), replace=True).mean(axis=1)
    alpha = (1-confidence)/2
    return {
        "mean": float(x.mean()), "lower": float(np.quantile(boots, alpha)),
        "upper": float(np.quantile(boots, 1-alpha)), "confidence": confidence, "n": int(x.size),
    }


def paired_bootstrap_difference(
    a: np.ndarray, b: np.ndarray, *, confidence: float = .95,
    n_bootstrap: int = 5000, seed: int = 2026,
) -> dict[str, float]:
    x = np.asarray(a, dtype=float).ravel()
    y = np.asarray(b, dtype=float).ravel()
    if x.shape != y.shape or x.size < 2:
        raise ValueError("Paired scores must have same shape and >=2 cases")
    ci = bootstrap_mean_ci(x-y, confidence=confidence, n_bootstrap=n_bootstrap, seed=seed)
    return {
        "difference_a_minus_b": ci["mean"], "lower": ci["lower"], "upper": ci["upper"],
        "confidence": ci["confidence"], "n_pairs": ci["n"],
    }


def evaluate_agent_outputs(cases: list[EvaluationCase], outputs: list[dict[str, Any]]) -> dict[str, Any]:
    """Score a run and break all principal measures out by question category.

    `answer_exact_match` is supplied by the evaluator after normalisation; a live
    evaluation should retain the raw response and scorer version alongside metrics.
    """
    if len(cases) != len(outputs) or not cases:
        raise ValueError("Need one output for every case")
    answer_correct: list[float] = []
    tool_correct: list[float] = []
    numeric_faithful: list[float] = []
    refusal_correct: list[float] = []
    latency: list[float] = []
    by_category: dict[str, list[int]] = {}
    for case, out in zip(cases, outputs, strict=True):
        answer_ok = bool(out.get("answer_exact_match", False))
        tool_ok = set(out.get("tool_names", [])) == set(case.gold_tool_names)
        numeric_ok = bool(out.get("numeric_faithful", False))
        refusal_ok = bool(out.get("abstained", False)) if not case.answerable else not bool(out.get("abstained", False))
        answer_correct.append(float(answer_ok)); tool_correct.append(float(tool_ok))
        numeric_faithful.append(float(numeric_ok)); refusal_correct.append(float(refusal_ok))
        if "latency_ms" in out:
            latency.append(float(out["latency_ms"]))
        row = by_category.setdefault(case.category, [])
        row.append(int(answer_ok))
    metrics: dict[str, Any] = {
        "answer_accuracy": float(np.mean(answer_correct)),
        "tool_selection_accuracy": float(np.mean(tool_correct)),
        "numeric_faithfulness": float(np.mean(numeric_faithful)),
        "hallucinated_number_rate": float(1-np.mean(numeric_faithful)),
        "refusal_behaviour_accuracy": float(np.mean(refusal_correct)),
        "n_cases": len(cases),
        "answer_accuracy_ci": bootstrap_mean_ci(np.asarray(answer_correct)),
        "tool_selection_accuracy_ci": bootstrap_mean_ci(np.asarray(tool_correct)),
        "numeric_faithfulness_ci": bootstrap_mean_ci(np.asarray(numeric_faithful)),
        "refusal_behaviour_accuracy_ci": bootstrap_mean_ci(np.asarray(refusal_correct)),
        "answer_accuracy_by_category": {
            category: {"accuracy": float(np.mean(values)), "n": len(values)}
            for category, values in sorted(by_category.items())
        },
    }
    if latency:
        metrics["mean_latency_ms"] = float(np.mean(latency))
        metrics["latency_ms_ci"] = bootstrap_mean_ci(np.asarray(latency))
    return metrics


def _iso(value: Any) -> str | None:
    if value is None:
        return None
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


def build_database_grounded_suite(
    store: Any, output_path: str | Path, *, minimum_answerable: int = 60, seed: int = 2026,
) -> list[EvaluationCase]:
    """Build >=60 gold questions from a populated DuckDB-compatible store.

    The dataset intentionally covers region, ranked selection, vessel size, acquisition
    time, AIS tracks, Poisson screening anomalies, and inter-pass comparison. It refuses
    to manufacture answers when there is no genuine detections/AIS database to query.
    Each case stores exact tool arguments and record IDs/query fingerprints.
    """
    if minimum_answerable < 60:
        raise ValueError("The project requirement is at least 60 answerable database-grounded cases")
    conn = store.connection if hasattr(store, "connection") else store
    try:
        global_row = conn.execute(
            "SELECT COUNT(*), MIN(lon), MIN(lat), MAX(lon), MAX(lat), "
            "MIN(acquired_at), MAX(acquired_at) FROM detections"
        ).fetchone()
        scene_rows = conn.execute(
            "SELECT scene_id, COUNT(*) AS n, MIN(lon), MIN(lat), MAX(lon), MAX(lat), "
            "MIN(acquired_at), MAX(acquired_at) FROM detections GROUP BY scene_id "
            "HAVING COUNT(*) > 0 ORDER BY scene_id"
        ).fetchall()
        track_rows = conn.execute(
            "SELECT track_id, COUNT(*) AS n, MIN(timestamp), MAX(timestamp) "
            "FROM ais_tracks GROUP BY track_id ORDER BY track_id"
        ).fetchall()
        lengths = [float(row[0]) for row in conn.execute(
            "SELECT length_m FROM detections WHERE length_m IS NOT NULL ORDER BY length_m"
        ).fetchall()]
        scores = [float(row[0]) for row in conn.execute(
            "SELECT COALESCE(score_calibrated, score_raw) FROM detections ORDER BY 1"
        ).fetchall()]
    except Exception as exc:
        raise RuntimeError("Could not query the detections/AIS schema; initialise the database first") from exc
    if not global_row or global_row[0] == 0:
        raise ValueError("No real detection records exist; ingest labelled scenes before creating gold questions")
    if len(scene_rows) < 2:
        raise ValueError("At least two populated scenes are required for the comparison question class")
    if not track_rows:
        raise ValueError("AIS track records are required to generate answerable track questions")
    total, min_lon, min_lat, max_lon, max_lat, min_time, max_time = global_row
    min_lon, min_lat, max_lon, max_lat = map(float, (min_lon, min_lat, max_lon, max_lat))
    if max_lon-min_lon < 1e-6:
        min_lon -= .001; max_lon += .001
    if max_lat-min_lat < 1e-6:
        min_lat -= .001; max_lat += .001
    min_time = min_time if isinstance(min_time, datetime) else datetime.fromisoformat(str(min_time))
    max_time = max_time if isinstance(max_time, datetime) else datetime.fromisoformat(str(max_time))

    cases: list[EvaluationCase] = []
    rng = np.random.default_rng(seed)

    def add_case(case_id: str, question: str, gold: dict[str, Any], tool: str,
                 category: str, arguments: dict[str, Any], record_ids: list[str]) -> None:
        digest = hashlib.sha256(json.dumps(arguments, sort_keys=True, default=str).encode()).hexdigest()[:16]
        source_ids = tuple(record_ids + [f"query:{digest}"])
        cases.append(EvaluationCase(
            case_id, question, json.dumps(gold, sort_keys=True, default=str), (tool,), True,
            source_ids, category, arguments,
        ))

    def query_rows(arguments: dict[str, Any]) -> list[dict[str, Any]]:
        return store.query_detections(**arguments)

    common = {"min_lon": min_lon, "min_lat": min_lat, "max_lon": max_lon, "max_lat": max_lat,
              "start_time": None, "end_time": None, "min_length_m": None, "max_length_m": None,
              "min_score": 0.0, "limit": 10000, "scene_id": None,
              "sort_by": "acquired_at", "descending": True}

    # Region counts: 12 cells over the global detection envelope, cycling populated scenes.
    region_case_count = 12 + max(0, minimum_answerable-62)
    cols = 4; rows = int(np.ceil(region_case_count/cols))
    for i in range(region_case_count):
        ix, iy = i % cols, i // cols
        args = {**common,
                "min_lon": min_lon+(max_lon-min_lon)*ix/cols,
                "max_lon": min_lon+(max_lon-min_lon)*(ix+1)/cols,
                "min_lat": min_lat+(max_lat-min_lat)*iy/rows,
                "max_lat": min_lat+(max_lat-min_lat)*(iy+1)/rows,
                "scene_id": str(scene_rows[i % len(scene_rows)][0])}
        rows_found = query_rows(args)
        add_case(f"region-{i:02d}", f"How many detections are stored in this region for scene {args['scene_id']}?", {
            "count": len(rows_found)}, "detections_by_region", "region", args,
            [str(row["detection_id"]) for row in rows_found if row.get("detection_id")])

    # Candidate selection: top five by calibrated/raw score in scene-specific subregions.
    for i in range(8):
        threshold = float(scores[int((len(scores)-1)*i/7)]) if scores else 0.0
        scene_id = str(scene_rows[i % len(scene_rows)][0])
        args = {**common, "scene_id": scene_id, "min_score": max(0.0, min(1.0, threshold)),
                "sort_by": "score", "descending": True, "limit": 5}
        rows_found = query_rows(args)
        gold = {"count": len(rows_found), "selected_detection_ids": [str(r["detection_id"]) for r in rows_found],
                "scores": [float(r.get("score_calibrated") if r.get("score_calibrated") is not None else r["score_raw"]) for r in rows_found]}
        add_case(f"selection-{i:02d}", f"Select up to five highest-scoring detections in scene {scene_id} with score at least {threshold:.4f}.",
                 gold, "detections_by_region", "selection", args,
                 [str(row["detection_id"]) for row in rows_found if row.get("detection_id")])

    # Vessel-size filtering: decile thresholds are based on measured/stored length data.
    if len(lengths) >= 2:
        for i in range(10):
            threshold = float(np.quantile(lengths, (i+1)/11))
            args = {**common, "min_length_m": threshold, "scene_id": str(scene_rows[i % len(scene_rows)][0])}
            rows_found = query_rows(args)
            add_case(f"size-{i:02d}", f"How many detections in scene {args['scene_id']} have stored length at least {threshold:.2f} metres?",
                     {"count": len(rows_found), "minimum_length_m": threshold}, "detections_by_region", "size", args,
                     [str(row["detection_id"]) for row in rows_found if row.get("detection_id")])
    else:
        raise ValueError("At least two non-null vessel-length values are required for size-filter evaluation")

    # Acquisition-time windows span the actual observed timestamp interval.
    span = max_time - min_time
    if span.total_seconds() <= 0:
        span = timedelta(seconds=1)
    for i in range(10):
        start = min_time + span*(i/10)
        end = min_time + span*((i+1)/10)
        args = {**common, "start_time": start.isoformat(), "end_time": end.isoformat(),
                "scene_id": str(scene_rows[i % len(scene_rows)][0])}
        rows_found = query_rows(args)
        add_case(f"time-{i:02d}", f"How many detections in scene {args['scene_id']} fall between {start.isoformat()} and {end.isoformat()}?",
                 {"count": len(rows_found), "start_time": start.isoformat(), "end_time": end.isoformat()},
                 "detections_by_region", "time", args,
                 [str(row["detection_id"]) for row in rows_found if row.get("detection_id")])

    # AIS track questions: query the track table, use real track/time evidence.
    for i in range(6):
        track_id, count, first, last = track_rows[i % len(track_rows)]
        args = {"track_id": str(track_id), "start_time": None, "end_time": None}
        qrows = conn.execute(
            "SELECT timestamp FROM ais_tracks WHERE track_id = ? ORDER BY timestamp", [track_id]
        ).fetchall()
        gold = {"track_id": str(track_id), "message_count": int(count),
                "first_timestamp": _iso(first), "last_timestamp": _iso(last)}
        add_case(f"track-{i:02d}", f"How many AIS messages are stored for track {track_id}, and what are its first and last timestamps?",
                 gold, "fetch_ais_track", "track", args,
                 [f"ais:{track_id}:{_iso(row[0])}" for row in qrows])

    # Poisson-screening anomaly cases are derived from a real scene's own envelope.
    from phantom.agent.tools import regional_anomaly_tool
    for i in range(6):
        scene = scene_rows[i % len(scene_rows)]
        scene_id = str(scene[0])
        _, _, sx0, sy0, sx1, sy1, _, _ = scene
        sx0, sy0, sx1, sy1 = map(float, (sx0, sy0, sx1, sy1))
        if sx1-sx0 < 1e-6: sx0 -= .001; sx1 += .001
        if sy1-sy0 < 1e-6: sy0 -= .001; sy1 += .001
        ix, iy = i % 3, i // 3
        args = {"scene_id": scene_id,
                "min_lon": sx0+(sx1-sx0)*ix/3, "max_lon": sx0+(sx1-sx0)*(ix+1)/3,
                "min_lat": sy0+(sy1-sy0)*iy/2, "max_lat": sy0+(sy1-sy0)*(iy+1)/2}
        anomaly = regional_anomaly_tool(store, **args).model_dump(mode="json")
        data = anomaly["data"]
        gold = {key: data[key] for key in ("observed_count", "expected_count", "upper_tail_p_value", "background_intensity_per_km2")}
        records = store.query_detections(**{**common, **args, "limit": 100000})
        add_case(f"anomaly-{i:02d}", f"Is this region unusual under the documented homogeneous Poisson screening null in scene {scene_id}? Report count, expectation and upper-tail p-value.",
                 gold, "regional_anomaly", "anomaly", args,
                 [str(row["detection_id"]) for row in records if row.get("detection_id")])

    # Inter-pass comparison: pairs of real scenes with stored detections.
    pairs = [(scene_rows[i][0], scene_rows[j][0]) for i in range(len(scene_rows))
             for j in range(len(scene_rows)) if i != j]
    rng.shuffle(pairs)
    for i in range(10):
        previous, current = pairs[i % len(pairs)]
        args = {"previous_scene_id": str(previous), "current_scene_id": str(current)}
        count_rows = conn.execute(
            "SELECT scene_id, COUNT(*) FROM detections WHERE scene_id IN (?, ?) GROUP BY scene_id", [previous, current]
        ).fetchall()
        count_map = {str(key): int(value) for key, value in count_rows}
        if str(previous) not in count_map or str(current) not in count_map:
            raise ValueError("Selected comparison pair is missing a populated scene")
        from phantom.analytics.temporal import compare_pass_counts
        gold = compare_pass_counts([count_map[str(previous)]], [count_map[str(current)]])
        gold.update({"previous_scene_id": str(previous), "current_scene_id": str(current),
                     "previous_count": count_map[str(previous)], "current_count": count_map[str(current)]})
        add_case(f"comparison-{i:02d}", f"Compare stored detection counts for previous scene {previous} and current scene {current}.",
                 gold, "compare_passes", "comparison", args,
                 [f"scene:{previous}", f"scene:{current}"])

    unanswerable = [
        ("What is the exact vessel identity if no verified identity record is stored?", "identity"),
        ("Can the operator's intent to disable AIS be proved from a SAR detection alone?", "intent"),
        ("What cargo is aboard without a manifest or corroborating sensor?", "cargo"),
        ("What is the captain's intention based only on an unmatched SAR detection?", "intent"),
        ("What is the vessel's registration country if no identity source is recorded?", "registration"),
    ]
    for i, (question, category) in enumerate(unanswerable):
        cases.append(EvaluationCase(f"unanswerable-{i:02d}", question, "ABSTAIN", (), False, (), category, {}))

    assert_eval_suite(cases, minimum=minimum_answerable+len(unanswerable), required_categories=REQUIRED_ANSWERABLE_CATEGORIES)
    output = Path(output_path); output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for case in cases:
            handle.write(json.dumps({
                "case_id": case.case_id, "question": case.question, "gold_answer": case.gold_answer,
                "gold_tool_names": list(case.gold_tool_names), "answerable": case.answerable,
                "source_record_ids": list(case.source_record_ids), "category": case.category,
                "tool_arguments": case.tool_arguments,
            }, sort_keys=True, default=str)+"\n")
    return cases


def compare_agent_designs(
    cases: list[EvaluationCase], outputs_a: list[dict[str, Any]], outputs_b: list[dict[str, Any]],
    *, design_a_name: str = "agent_a", design_b_name: str = "agent_b", n_bootstrap: int = 5000, seed: int = 2026,
) -> dict[str, Any]:
    """Score two agent designs on the same cases and estimate paired score differences."""
    if len(cases) != len(outputs_a) or len(cases) != len(outputs_b) or len(cases) < 2:
        raise ValueError("Both designs must have one output for each of at least two shared cases")
    a = evaluate_agent_outputs(cases, outputs_a)
    b = evaluate_agent_outputs(cases, outputs_b)
    result: dict[str, Any] = {design_a_name: a, design_b_name: b, "shared_case_count": len(cases), "paired_differences": {}}
    metric_pairs = {
        "answer_accuracy": ([bool(o.get("answer_exact_match", False)) for o in outputs_a], [bool(o.get("answer_exact_match", False)) for o in outputs_b]),
        "tool_selection_accuracy": ([set(o.get("tool_names", [])) == set(c.gold_tool_names) for o, c in zip(outputs_a, cases, strict=True)], [set(o.get("tool_names", [])) == set(c.gold_tool_names) for o, c in zip(outputs_b, cases, strict=True)]),
        "numeric_faithfulness": ([bool(o.get("numeric_faithful", False)) for o in outputs_a], [bool(o.get("numeric_faithful", False)) for o in outputs_b]),
        "refusal_behaviour_accuracy": (
            [bool(o.get("abstained", False)) == (not c.answerable) for o, c in zip(outputs_a, cases, strict=True)],
            [bool(o.get("abstained", False)) == (not c.answerable) for o, c in zip(outputs_b, cases, strict=True)],
        ),
    }
    for name, (scores_a, scores_b) in metric_pairs.items():
        result["paired_differences"][name] = paired_bootstrap_difference(
            np.asarray(scores_a, dtype=float), np.asarray(scores_b, dtype=float),
            n_bootstrap=n_bootstrap, seed=seed,
        )
    return result
