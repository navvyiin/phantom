from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VALIDATION = ROOT / "artifacts/validation"
PROCESSED = ROOT / "data/processed/hrsid_yolo_aabb_seed2026"

CONFLICT_DIR = VALIDATION / "hrsid_annotation_conflict_register_20261018T141019Z"
GLOBAL_DIR = VALIDATION / "hrsid_global_matching_audit_20261018T142808Z"
VISUAL_DIR = VALIDATION / "hrsid_duplicate_visual_review_20261018T134606Z"
UNRESOLVED_DIR = VALIDATION / "hrsid_unresolved_box_review_20261018T142203Z"

THRESHOLDS = ("0.3", "0.5", "0.7")

PAIR_NAMES = {
    "pair_1": {
        "validation": "P0105_0_800_8400_9200.jpg",
        "test": "P0106_0_800_8400_9200.jpg",
    },
    "pair_2": {
        "validation": "P0115_4200_5000_9000_9800.jpg",
        "test": "P0116_4200_5000_9000_9800.jpg",
    },
}

UNRESOLVED_PAIR2 = {
    ("validation_named", 11),
    ("validation_named", 14),
    ("validation_named", 18),
    ("validation_named", 22),
    ("validation_named", 24),
    ("test_named", 1),
    ("test_named", 3),
    ("test_named", 17),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Required JSON artifact missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_csv(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Required CSV artifact missing: {path}")
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def relative(path: Path) -> str:
    return str(path.relative_to(ROOT))


def main() -> None:
    conflict_json = CONFLICT_DIR / "conflict_register.json"
    conflict_csv = CONFLICT_DIR / "box_level_comparison.csv"
    global_json = GLOBAL_DIR / "global_matching_summary.json"
    global_csv = GLOBAL_DIR / "global_matching_box_level.csv"
    visual_json = VISUAL_DIR / "visual_review_manifest.json"
    unresolved_json = UNRESOLVED_DIR / "review_manifest.json"
    unresolved_csv = UNRESOLVED_DIR / "unresolved_annotations_review.csv"

    conflict_report = load_json(conflict_json)
    global_report = load_json(global_json)
    visual_report = load_json(visual_json)
    unresolved_report = load_json(unresolved_json)

    # Validate source artifact relationships before building the final package.
    if global_report.get("thresholds") != [0.3, 0.5, 0.7]:
        raise ValueError("Unexpected global matching thresholds.")
    if len(global_report.get("pairs", [])) != 2:
        raise ValueError("Expected exactly two duplicate-image pairs.")

    global_rows = load_csv(global_csv)
    conflict_rows = load_csv(conflict_csv)
    unresolved_rows = load_csv(unresolved_csv)

    # Key the threshold-specific assignment output by annotation identity.
    by_annotation: dict[tuple[str, str, int], dict] = {}
    for row in global_rows:
        key = (
            row["pair_id"],
            row["side"],
            int(row["annotation_number"]),
        )
        item = by_annotation.setdefault(key, {
            "pair_id": row["pair_id"],
            "side": row["side"],
            "annotation_number": int(row["annotation_number"]),
            "filename": row["filename"],
            "annotation_id": row.get("annotation_id", ""),
            "category_id": row.get("category_id", ""),
            "bbox_xywh": row["bbox_xywh"],
            "exact_match_status": row["exact_match_status"],
            "threshold_results": {},
        })

        threshold = row["iou_threshold"]
        item["threshold_results"][threshold] = {
            "counterpart_annotation_number":
                row["counterpart_annotation_number"],
            "assigned_iou": row["assigned_iou"],
            "assignment_status": row["assignment_status"],
        }

    # Preserve prior greedy-comparison status as provenance, not as ground truth.
    prior_status = {}
    for row in conflict_rows:
        key = (
            row["pair_id"],
            row["side"],
            int(row["annotation_number"]),
        )
        prior_status[key] = {
            "prior_greedy_review_status": row["review_status"],
            "prior_greedy_counterpart":
                row["candidate_counterpart_annotation_number"],
            "prior_greedy_iou": row["candidate_iou"],
        }

    visual_files = {
        pair["pair_id"]: {
            "side_by_side": pair["side_by_side_image"],
            "overlay": pair["combined_overlay_image"],
        }
        for pair in visual_report["pairs"]
    }

    unresolved_files = {}
    for row in unresolved_rows:
        key = (row["side"], int(row["annotation_number"]))
        unresolved_files[key] = row["review_image"]

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = VALIDATION / f"hrsid_final_conflict_register_{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=False)

    final_rows = []
    for key in sorted(
        by_annotation,
        key=lambda k: (
            k[0],
            0 if k[1] == "validation_named" else 1,
            k[2],
        ),
    ):
        item = by_annotation[key]
        pair_id, side, number = key

        threshold_results = item["threshold_results"]
        if set(threshold_results) != set(THRESHOLDS):
            raise ValueError(
                f"Missing threshold results for {pair_id}, {side}, #{number}"
            )

        prior = prior_status.get(key, {})
        unresolved = pair_id == "pair_2" and (side, number) in UNRESOLVED_PAIR2

        exact = item["exact_match_status"] == "exact_box_match"
        if exact:
            review_status = "exact_geometry_match_manual_target_review_not_implied"
        elif unresolved:
            review_status = "pending_manual_review_unassigned_at_all_thresholds"
        else:
            review_status = "pending_manual_review_non_exact_correspondence"

        pair_file = (
            PROCESSED / "images/val" / item["filename"]
            if side == "validation_named"
            else PROCESSED / "images/test" / item["filename"]
        )
        if not pair_file.is_file():
            raise FileNotFoundError(pair_file)

        card_name = (
            unresolved_files.get((side, number), "")
            if pair_id == "pair_2" else ""
        )

        row = {
            "pair_id": pair_id,
            "side": side,
            "filename": item["filename"],
            "image_sha256": sha256_file(pair_file),
            "annotation_number": number,
            "annotation_id": item["annotation_id"],
            "category_id": item["category_id"],
            "bbox_xywh": item["bbox_xywh"],
            "exact_match_status": item["exact_match_status"],
            "prior_greedy_status": prior.get("prior_greedy_review_status", ""),
            "prior_greedy_counterpart":
                prior.get("prior_greedy_counterpart", ""),
            "prior_greedy_iou": prior.get("prior_greedy_iou", ""),
        }

        for threshold in THRESHOLDS:
            result = threshold_results[threshold]
            suffix = threshold.replace(".", "_")
            row[f"counterpart_at_iou_{suffix}"] = (
                result["counterpart_annotation_number"]
            )
            row[f"assigned_iou_{suffix}"] = result["assigned_iou"]
            row[f"assignment_status_at_iou_{suffix}"] = (
                result["assignment_status"]
            )

        row.update({
            "visual_pair_side_by_side": visual_files[pair_id]["side_by_side"],
            "visual_pair_overlay": visual_files[pair_id]["overlay"],
            "focused_review_card": card_name,
            "manual_review_status": review_status,
            "manual_decision": "",
            "reviewer_rationale": "",
            "evidence_reference": "",
            "reviewer": "",
            "review_date_utc": "",
            "training_or_evaluation_disposition": "pending",
            "notes": (
                "Geometric correspondence is not proof of target identity "
                "or annotation correctness."
            ),
        })
        final_rows.append(row)

    csv_path = out_dir / "final_annotation_register.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(final_rows[0].keys()))
        writer.writeheader()
        writer.writerows(final_rows)

    source_paths = [
        CONFLICT_DIR / "conflict_register.json",
        CONFLICT_DIR / "box_level_comparison.csv",
        GLOBAL_DIR / "global_matching_summary.json",
        GLOBAL_DIR / "global_matching_box_level.csv",
        VISUAL_DIR / "visual_review_manifest.json",
        UNRESOLVED_DIR / "review_manifest.json",
        UNRESOLVED_DIR / "unresolved_annotations_review.csv",
        PROCESSED / "dataset_manifest.json",
    ]
    source_hashes = {
        relative(path): sha256_file(path)
        for path in source_paths
    }

    pair_summary = []
    for pair in global_report["pairs"]:
        thresholds = {}
        for result in pair["threshold_results"]:
            thresholds[str(result["iou_threshold"])] = {
                "global_match_count": result["global_match_count"],
                "validation_unassigned": result["validation_unassigned"],
                "test_unassigned": result["test_unassigned"],
                "exact_matches": result["exact_matches"],
                "non_exact_geometric_matches":
                    result["non_exact_geometric_matches"],
            }
        pair_summary.append({
            "pair_id": pair["pair_id"],
            "validation_filename": pair["validation_filename"],
            "test_filename": pair["test_filename"],
            "validation_annotation_count": pair["validation_annotation_count"],
            "test_annotation_count": pair["test_annotation_count"],
            "image_sha256": pair["image_sha256"],
            "image_bytes_identical": pair["image_bytes_identical"],
            "exact_box_match_count": pair["exact_box_match_count"],
            "threshold_results": thresholds,
        })

    report = {
        "register_type": "final_evidence_register_manual_adjudication_pending",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Two verified duplicate-image pairs in HRSID processed validation/test splits",
        "source_artifact_sha256": source_hashes,
        "annotation_record_count": len(final_rows),
        "pair_summaries": pair_summary,
        "priority_unresolved_pair2_annotations": [
            {"side": side, "annotation_number": number}
            for side, number in sorted(UNRESOLVED_PAIR2)
        ],
        "decision_vocabulary": {
            "same_target_box_disagreement":
                "Reviewer judges boxes to refer to the same target but differ geometrically.",
            "possible_missing_annotation":
                "Reviewer suspects a target is annotated in one set but omitted in the other; source verification still required.",
            "distinct_target":
                "Reviewer judges the annotations to refer to different targets.",
            "unresolved":
                "Available evidence does not support a defensible decision.",
        },
        "review_policy": [
            "Do not infer annotation correctness from IoU alone.",
            "Do not infer vessel identity from a bright radar return alone.",
            "Do not auto-merge or delete annotations.",
            "Leave manual decision and rationale fields blank until a human review is recorded.",
            "Any proposed label change must retain a separate before/after audit trail.",
        ],
        "limitations": [
            "The eight priority annotations remain unassigned at IoU 0.3, 0.5, and 0.7.",
            "Global maximum-IoU assignment optimizes geometric overlap, not semantic target identity.",
            "Source-scene identity and annotation authority have not been independently verified.",
            "The grouped split remains provisional and is not an approved benchmark.",
        ],
        "source_images_annotations_and_manifest_modified": False,
        "training_authorized": False,
        "outputs": {
            "final_annotation_register_csv": relative(csv_path),
        },
    }

    json_path = out_dir / "final_conflict_register.json"
    json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("FINAL HRSID CONFLICT REGISTER GENERATED")
    print(f"Output directory: {out_dir}")
    print(f"Final JSON: {json_path}")
    print(f"Final CSV:  {csv_path}")
    print(f"Annotation rows: {len(final_rows)}")
    print("Pair 1: 2 annotation records")
    print("Pair 2: 50 annotation records")
    print("Priority unresolved Pair 2 annotations: 8")
    print("Manual adjudication complete: NO")
    print("Source images, annotations, and manifest modified: NO")
    print("Training authorized: NO")


if __name__ == "__main__":
    main()
