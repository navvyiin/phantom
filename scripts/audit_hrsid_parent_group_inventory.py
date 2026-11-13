import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import re

root = Path.cwd()
manifest_path = root / "data/processed/hrsid_yolo_aabb_seed2026/dataset_manifest.json"
output_root = root / "artifacts/validation"
prefix_re = re.compile(r"^(P\d+)_", re.IGNORECASE)

manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
groups = defaultdict(list)
unparsed = []

for item in manifest["images"]:
    filename = item["file_name"]
    match = prefix_re.match(filename)
    if not match:
        unparsed.append(item)
        continue
    groups[match.group(1).upper()].append(item)

stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
out = output_root / f"hrsid_parent_group_inventory_{stamp}"
out.mkdir(parents=True, exist_ok=False)

rows = []
for prefix, items in sorted(groups.items()):
    counts = Counter(item["split"] for item in items)
    rows.append({
        "parent_prefix_candidate": prefix,
        "total_tiles": len(items),
        "train_tiles": counts.get("train", 0),
        "val_tiles": counts.get("val", 0),
        "test_tiles": counts.get("test", 0),
        "splits_present": ";".join(sorted(counts)),
        "crosses_splits": len(counts) > 1,
        "source_identity_verified": False,
        "filenames": ";".join(sorted(item["file_name"] for item in items)),
    })

split_combinations = Counter(row["splits_present"] for row in rows)
crossing = [row for row in rows if row["crosses_splits"]]

summary = {
    "schema_version": "1.0",
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "manifest_path": str(manifest_path),
    "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
    "manifest_image_records": len(manifest["images"]),
    "parsed_parent_prefix_groups": len(groups),
    "records_without_recognized_prefix": len(unparsed),
    "groups_crossing_multiple_splits": len(crossing),
    "groups_in_one_split_only": len(rows) - len(crossing),
    "split_combinations": dict(split_combinations),
    "tile_counts_by_split": dict(Counter(item["split"] for item in manifest["images"])),
    "source_identity_verified": False,
    "interpretation": (
        "Pxxxx is treated as a candidate parent-image key based on filename "
        "pattern and comparison with HRSID documentation; verify mapping before "
        "claiming source-image independence."
    ),
    "existing_acceptance_flags": manifest.get("acceptance"),
}

with (out / "parent_group_inventory.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [
        "parent_prefix_candidate", "total_tiles", "train_tiles", "val_tiles",
        "test_tiles", "splits_present", "crosses_splits",
        "source_identity_verified", "filenames"
    ])
    writer.writeheader()
    writer.writerows(rows)

(out / "summary.json").write_text(
    json.dumps(summary, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)

print("HRSID PARENT-GROUP INVENTORY COMPLETE")
print("Output:", out)
print(json.dumps(summary, indent=2))
print("\nLargest groups:")
for row in sorted(rows, key=lambda r: r["total_tiles"], reverse=True)[:15]:
    print(
        row["parent_prefix_candidate"],
        "tiles=", row["total_tiles"],
        "train=", row["train_tiles"],
        "val=", row["val_tiles"],
        "test=", row["test_tiles"],
        "splits=", row["splits_present"],
    )
print("\nNo dataset files or manifests were modified.")
