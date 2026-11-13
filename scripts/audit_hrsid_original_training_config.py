import hashlib
import json
from pathlib import Path

ROOT = Path(r"D:\phantom_v2")
SOURCES = [
    ROOT / "artifacts" / "validation" / "hrsid_smoke_experiment_record.json",
    ROOT / "runs" / "phantom-detection" / "hrsid-smoke-1epoch" / "args.yaml",
    ROOT / "runs" / "phantom-detection" / "hrsid-smoke-1epoch" / "results.csv",
    ROOT / "runs" / "phantom-detection" / "hrsid-smoke-1epoch" / "weights" / "best.pt",
]
OUT_DIR = ROOT / "artifacts" / "validation" / "hrsid_original_training_config_audit_20261016"
OUT_FILE = OUT_DIR / "original_training_config_sources.json"

KEYS = [
    "model", "pretrained", "task", "epochs", "imgsz", "batch", "seed",
    "deterministic", "device", "workers", "hsv_h", "hsv_s", "hsv_v",
    "degrees", "translate", "scale", "shear", "perspective", "flipud",
    "fliplr", "mosaic", "mixup", "cutmix", "copy_paste", "auto_augment",
    "erasing", "bgr", "rect", "close_mosaic", "multi_scale", "augment",
]


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_relevant(obj, path="$"):
    found = {}
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key.lower() in KEYS:
                found[f"{path}.{key}"] = value
            found.update(extract_relevant(value, f"{path}.{key}"))
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            found.update(extract_relevant(value, f"{path}[{i}]"))
    return found


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = []

    for path in SOURCES:
        item = {
            "path": str(path),
            "exists": path.is_file(),
        }
        if not path.is_file():
            files.append(item)
            continue

        item["size_bytes"] = path.stat().st_size
        item["sha256"] = sha256(path)

        if path.suffix.lower() == ".json":
            try:
                data = json.loads(path.read_text(encoding="utf-8-sig"))
                item["format"] = "json"
                item["relevant_configuration_values"] = extract_relevant(data)
                item["top_level_keys"] = list(data) if isinstance(data, dict) else None
            except Exception as exc:
                item["parse_error"] = f"{type(exc).__name__}: {exc}"
        elif path.suffix.lower() == ".yaml":
            # Preserve exact source text without requiring another YAML dependency.
            item["format"] = "yaml_text"
            item["text"] = path.read_text(encoding="utf-8-sig", errors="replace")
        elif path.suffix.lower() == ".csv":
            item["format"] = "csv_text"
            item["text"] = path.read_text(encoding="utf-8-sig", errors="replace")[:20000]
        else:
            item["format"] = "binary"
        files.append(item)

    report = {
        "purpose": "Recover original HRSID smoke-training configuration from persisted records",
        "files": files,
        "limits": [
            "A missing file does not imply that the corresponding configuration was absent.",
            "Checkpoint overrides may not retain all training arguments.",
            "Configuration values describe settings, not the realized frequency of stochastic augmentations.",
        ],
    }
    OUT_FILE.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    print("CONFIG SOURCE AUDIT COMPLETE")
    print(f"Report: {OUT_FILE}")
    print(f"Report SHA256: {sha256(OUT_FILE)}")

    for item in files:
        print(f"\n{item['path']}")
        print(f"  exists: {item['exists']}")
        if not item["exists"]:
            continue
        print(f"  SHA256: {item['sha256']}")
        if "relevant_configuration_values" in item:
            values = item["relevant_configuration_values"]
            print("  relevant configuration values:")
            if not values:
                print("    <none found by key name>")
            for key, value in values.items():
                print(f"    {key}: {value}")
            print(f"  top-level keys: {item.get('top_level_keys')}")
        elif "text" in item:
            print("  content:")
            print(item["text"])


if __name__ == "__main__":
    main()
