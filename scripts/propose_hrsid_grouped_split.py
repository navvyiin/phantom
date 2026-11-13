from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "processed" / "hrsid_yolo_aabb_seed2026" / "dataset_manifest.json"
OUTPUT_ROOT = ROOT / "artifacts" / "validation"
SEED = 2026
SPLITS = ("train", "val", "test")
TARGETS = {"train": 0.70, "val": 0.15, "test": 0.15}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def union_find_components(records: list[dict]) -> list[list[int]]:
    """Connect records sharing a candidate parent prefix or exact image hash."""
    parent = list(range(len(records)))
    rank = [0] * len(records)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        if rank[ra] < rank[rb]:
            ra, rb = rb, ra
        parent[rb] = ra
        if rank[ra] == rank[rb]:
            rank[ra] += 1

    first_by_prefix: dict[str, int] = {}
    first_by_hash: dict[str, int] = {}

    for index, record in enumerate(records):
        filename = str(record.get("file_name", ""))
        prefix = filename.split("_", 1)[0]
        image_hash = str(record.get("image_sha256", "")).lower()

        if prefix:
            if prefix in first_by_prefix:
                union(index, first_by_prefix[prefix])
            else:
                first_by_prefix[prefix] = index

        if image_hash:
            if image_hash in first_by_hash:
                union(index, first_by_hash[image_hash])
            else:
                first_by_hash[image_hash] = index

    components: dict[int, list[int]] = defaultdict(list)
    for index in range(len(records)):
        components[find(index)].append(index)

    return list(components.values())


def main() -> None:
    if not MANIFEST.is_file():
        raise FileNotFoundError(f"Dataset manifest not found: {MANIFEST}")

    manifest_hash = sha256_file(MANIFEST)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    records = manifest.get("images")

    if not isinstance(records, list) or not records:
        raise ValueError("Manifest must contain a non-empty 'images' list.")

    required = ("split", "file_name", "image_sha256", "label_sha256")
    for index, record in enumerate(records):
        missing = [key for key in required if key not in record]
        if missing:
            raise ValueError(f"Manifest image record {index} lacks fields: {missing}")

    components = union_find_components(records)
    rng = random.Random(SEED)
    rng.shuffle(components)
    components.sort(key=len, reverse=True)

    total_records = len(records)
    total_components = len(components)
    target_group_counts = {
        split: TARGETS[split] * total_components for split in SPLITS
    }
    target_tile_counts = {
        split: TARGETS[split] * total_records for split in SPLITS
    }

    assigned_groups = {split: 0 for split in SPLITS}
    assigned_tiles = {split: 0 for split in SPLITS}
    component_split: dict[int, str] = {}

    def assignment_cost(
        split: str, component_size: int
    ) -> float:
        cost = 0.0
        for candidate in SPLITS:
            group_count = assigned_groups[candidate] + (
                1 if candidate == split else 0
            )
            tile_count = assigned_tiles[candidate] + (
                component_size if candidate == split else 0
            )
            group_target = target_group_counts[candidate]
            tile_target = target_tile_counts[candidate]

            # Normalize each term so group and tile balance both contribute.
            group_scale = max(group_target, 1.0)
            tile_scale = max(tile_target, 1.0)
            cost += ((group_count - group_target) / group_scale) ** 2
            cost += ((tile_count - tile_target) / tile_scale) ** 2
        return cost

    for component_id, component in enumerate(components):
        chosen = min(
            SPLITS,
            key=lambda split: (
                assignment_cost(split, len(component)),
                SPLITS.index(split),
            ),
        )
        component_split[component_id] = chosen
        assigned_groups[chosen] += 1
        assigned_tiles[chosen] += len(component)

    assignments: dict[int, str] = {}
    for component_id, component in enumerate(components):
        for record_index in component:
            assignments[record_index] = component_split[component_id]

    proposed_rows = []
    for index, record in enumerate(records):
        filename = str(record["file_name"])
        proposed_rows.append({
            "file_name": filename,
            "original_split": str(record.get("split", "")),
            "proposed_split": assignments[index],
            "image_sha256": str(record["image_sha256"]).lower(),
            "label_sha256": str(record["label_sha256"]).lower(),
            "candidate_prefix": filename.split("_", 1)[0],
        })

    # Validate the actual proposed rows against the manifest rows.
    source_by_name = {str(row["file_name"]): row for row in records}
    proposal_by_name = {row["file_name"]: row for row in proposed_rows}
    source_names = set(source_by_name)
    proposal_names = set(proposal_by_name)

    names_preserved = source_names == proposal_names
    hashes_preserved = names_preserved and all(
        proposal_by_name[name]["image_sha256"]
        == str(source_by_name[name]["image_sha256"]).lower()
        and proposal_by_name[name]["label_sha256"]
        == str(source_by_name[name]["label_sha256"]).lower()
        for name in source_names
    )

    split_counts = Counter(row["proposed_split"] for row in proposed_rows)
    prefix_splits: dict[str, set[str]] = defaultdict(set)
    hash_splits: dict[str, set[str]] = defaultdict(set)

    for row in proposed_rows:
        prefix_splits[row["candidate_prefix"]].add(row["proposed_split"])
        if row["image_sha256"]:
            hash_splits[row["image_sha256"]].add(row["proposed_split"])

    prefixes_crossing_splits = [
        prefix for prefix, splits in prefix_splits.items() if len(splits) > 1
    ]
    image_hashes_crossing_splits = [
        image_hash for image_hash, splits in hash_splits.items()
        if len(splits) > 1
    ]

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = OUTPUT_ROOT / f"hrsid_grouped_split_proposal_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=False)

    assignments_path = output_dir / "proposed_assignments.csv"
    with assignments_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "file_name",
                "original_split",
                "proposed_split",
                "image_sha256",
                "label_sha256",
                "candidate_prefix",
            ],
        )
        writer.writeheader()
        writer.writerows(proposed_rows)

    summary = {
        "status": "PROPOSAL_ONLY_NOT_TRAINING_AUTHORIZED",
        "seed": SEED,
        "manifest_path": str(MANIFEST.relative_to(ROOT)),
        "manifest_sha256": manifest_hash,
        "source_record_count": total_records,
        "proposed_record_count": len(proposed_rows),
        "candidate_prefix_count": len(prefix_splits),
        "connected_component_count": total_components,
        "component_size_min": min(map(len, components)),
        "component_size_max": max(map(len, components)),
        "target_fractions": TARGETS,
        "proposed_split_counts": {
            split: split_counts.get(split, 0) for split in SPLITS
        },
        "proposed_group_counts": {
            split: assigned_groups[split] for split in SPLITS
        },
        "source_filenames_preserved": names_preserved,
        "source_image_and_label_hashes_preserved": hashes_preserved,
        "candidate_prefixes_crossing_proposed_splits": prefixes_crossing_splits,
        "exact_image_hashes_crossing_proposed_splits": image_hashes_crossing_splits,
        "source_scene_identity_verified": False,
        "annotation_conflicts_resolved": False,
        "official_test_benchmark_preserved": False,
        "data_files_modified": False,
        "limitations": [
            "Filename prefixes are candidate parent-image groups; source identity is not verified.",
            "Exact image hashes are grouped to prevent identical image bytes crossing splits.",
            "This is a deterministic greedy proposal, not an optimized split guarantee.",
            "Annotation conflicts for identical image bytes remain unresolved.",
            "Do not train or report benchmark metrics from this proposal until provenance and labels are reviewed.",
            "The original dataset and manifest are not modified.",
        ],
        "assignments_csv": str(assignments_path.relative_to(ROOT)),
    }

    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("HRSID GROUPED SPLIT PROPOSAL COMPLETE")
    print(f"Output directory: {output_dir}")
    print(f"Source manifest SHA256: {manifest_hash}")
    print(f"Source records: {total_records}")
    print(f"Connected components: {total_components}")
    print(f"Proposed split counts: {dict(split_counts)}")
    print(f"Filenames preserved: {names_preserved}")
    print(f"Image/label hashes preserved: {hashes_preserved}")
    print(f"Prefixes crossing splits: {len(prefixes_crossing_splits)}")
    print(f"Exact image hashes crossing splits: {len(image_hashes_crossing_splits)}")
    print("Training authorized: NO")


if __name__ == "__main__":
    main()
