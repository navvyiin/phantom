
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(r"D:\phantom_v2")
RUN = ROOT / "runs" / "phantom-detection" / "hrsid-smoke-1epoch"
VALIDATION = ROOT / "artifacts" / "validation"
AUDIT_DIR = VALIDATION / "hrsid_pipeline_audit_20261016"
OUTPUT = VALIDATION / "hrsid_provenance_consistency_20261016.json"

EXPECTED = {
    "best_checkpoint": "30ef28270114e03b7c5ded8724621c51acb1cc32eaab79926ec828188457aa69",
    "last_checkpoint": "f3e4ae133849b192533da80bf0a2506601da651475748be8c09401166edc8d2f",
    "args_yaml": "36de17d0a9a6ca7d81ae03b956f5b13f051a27237156bb09385aa1d8ed520b76",
    "original_experiment_record": "c31330249ac9e2974302630276a82b02253a0dff462dbdf9d835e7ddfdc71e69",
    "derivative_experiment_record": "566e2f46f70c35ef4119f6a966d433f9456b41ae2bf23ee9ec7c95af84bd46b1",
    "runtime_pipeline_report": "3c3a41899e04ba3b873c91a51185d22026de70687209a5cee114799e4707b4c7",
    "transform_rebuild_report": "b406e854e05d753586cbdcae90b4a15b70a7f904b099ad63fffaf78439e8f215",
    "processed_dataset_manifest": "13010b1e4f813646c58eceb2aa50fd7d2bb79014e5155b6ba4bb911d6fbd716c",
    "provisional_split_manifest": "88de42f07082cecca0b893f392e69949eef7fe5382d4c093219874f750e082a9",
    "training_commit": "86bd410206225aeb698c1063c7087cfea4712032",
}

FILES = {
    "best_checkpoint": RUN / "weights" / "best.pt",
    "last_checkpoint": RUN / "weights" / "last.pt",
    "args_yaml": RUN / "args.yaml",
    "original_experiment_record": VALIDATION / "hrsid_smoke_experiment_record.json",
    "derivative_experiment_record": AUDIT_DIR / "hrsid_smoke_experiment_record_pipeline_audited.json",
    "runtime_pipeline_report": AUDIT_DIR / "hrsid_runtime_pipeline_audit.json",
    "transform_rebuild_report": AUDIT_DIR / "transform_rebuild_runtime_test.json",
    "processed_dataset_manifest": ROOT / "data" / "processed" / "hrsid_yolo_aabb_seed2026" / "dataset_manifest.json",
    "provisional_split_manifest": VALIDATION / "hrsid_provisional_grouped_split_seed2026.json",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_command(*args: str) -> dict:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        return {
            "returncode": result.returncode,
            "stdout": result.stdout.strip(),
            "stderr": result.stderr.strip(),
        }
    except Exception as exc:
        return {"returncode": -1, "stdout": "", "stderr": str(exc)}


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def find_related_values(obj, path="$"):
    matches = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            child_path = f"{path}.{key}"
            if any(token in key.lower() for token in (
                "checkpoint", "weight", "sha256", "commit",
                "dataset_manifest", "args_yaml", "training_pipeline_audit",
            )):
                if isinstance(value, (str, int, float, bool)) or value is None:
                    matches.append({"path": child_path, "value": value})
            matches.extend(find_related_values(value, child_path))
    elif isinstance(obj, list):
        for index, value in enumerate(obj):
            matches.extend(find_related_values(value, f"{path}[{index}]"))
    return matches


def main() -> None:
    checks = []
    file_results = {}

    for name, path in FILES.items():
        item = {"path": str(path), "exists": path.is_file()}
        if path.is_file():
            item["size_bytes"] = path.stat().st_size
            item["sha256"] = sha256_file(path)
            item["expected_sha256"] = EXPECTED[name]
            item["hash_matches_expected"] = (
                item["sha256"].lower() == EXPECTED[name].lower()
            )
            checks.append({
                "name": f"{name}_hash_matches_expected",
                "pass": item["hash_matches_expected"],
            })
        else:
            item.update({
                "sha256": None,
                "expected_sha256": EXPECTED[name],
                "hash_matches_expected": False,
            })
            checks.append({"name": f"{name}_exists", "pass": False})
        file_results[name] = item

    records = {}
    for name in (
        "original_experiment_record",
        "derivative_experiment_record",
        "runtime_pipeline_report",
        "transform_rebuild_report",
        "processed_dataset_manifest",
        "provisional_split_manifest",
    ):
        path = FILES[name]
        if not path.is_file():
            continue
        try:
            records[name] = {
                "parsed": True,
                "related_values": find_related_values(load_json(path)),
            }
        except Exception as exc:
            records[name] = {
                "parsed": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
            checks.append({"name": f"{name}_json_parse", "pass": False})

    def add_check(name: str, passed: bool):
        checks.append({"name": name, "pass": bool(passed)})

    original_hash = file_results["original_experiment_record"]["sha256"]
    args_hash = file_results["args_yaml"]["sha256"]
    runtime_hash = file_results["runtime_pipeline_report"]["sha256"]

    derivative_path = FILES["derivative_experiment_record"]
    if derivative_path.is_file():
        derivative = load_json(derivative_path)
        audit_ref = derivative.get("training_pipeline_audit", {})
        add_check(
            "derivative_references_current_original_record_hash",
            audit_ref.get("original_record_sha256") == original_hash,
        )
        add_check(
            "derivative_references_current_runtime_report_hash",
            audit_ref.get("report_sha256") == runtime_hash,
        )

    runtime_path = FILES["runtime_pipeline_report"]
    if runtime_path.is_file():
        runtime = load_json(runtime_path)
        inputs = runtime.get("inputs", {})
        add_check(
            "runtime_report_references_current_args_hash",
            inputs.get("args_yaml_sha256") == args_hash,
        )
        add_check(
            "runtime_report_references_current_original_record_hash",
            inputs.get("original_experiment_record_sha256") == original_hash,
        )

    transform_path = FILES["transform_rebuild_report"]
    if transform_path.is_file():
        transform = load_json(transform_path)
        add_check(
            "transform_report_references_current_args_hash",
            transform.get("args_yaml_sha256") == args_hash,
        )

    original_path = FILES["original_experiment_record"]
    if original_path.is_file():
        add_check(
            "original_record_preserved",
            file_results["original_experiment_record"]["sha256"].lower()
            == EXPECTED["original_experiment_record"].lower(),
        )

        original = load_json(original_path)
        dataset_info = original.get("dataset", {})
        add_check(
            "experiment_record_references_processed_manifest_hash",
            dataset_info.get("dataset_manifest_sha256")
            == file_results["processed_dataset_manifest"]["sha256"],
        )

    git_head = git_command("rev-parse", "HEAD")
    git_status = git_command("status", "--short")
    git_branch = git_command("branch", "--show-current")
    head_sha = git_head["stdout"] if git_head["returncode"] == 0 else None

    git_state = {
        "head": git_head,
        "branch": git_branch,
        "status_short": git_status,
        "working_tree_clean": (
            git_status["returncode"] == 0 and not git_status["stdout"]
        ),
        "recorded_training_commit": EXPECTED["training_commit"],
        "current_head_equals_training_commit": (
            head_sha == EXPECTED["training_commit"] if head_sha else None
        ),
        "note": (
            "A dirty working tree is reported for review; no files are staged "
            "or committed. The current HEAD may differ from the historical "
            "training commit."
        ),
    }

    failures = [check for check in checks if not check["pass"]]
    report = {
        "audit_type": "read_only_hrsid_provenance_consistency_audit",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(ROOT),
        "python_version": sys.version,
        "expected_hashes": EXPECTED,
        "files": file_results,
        "recorded_provenance_fields": records,
        "git_state": git_state,
        "checks": checks,
        "checks_passed": len(checks) - len(failures),
        "checks_failed": len(failures),
        "overall_result": "PASS" if not failures else "REVIEW_REQUIRED",
        "interpretation": [
            "The processed dataset manifest and provisional split manifest are separate artifacts.",
            "Each manifest is compared only with its own recorded expected hash.",
            "Hash agreement proves byte identity, not scientific validity.",
            "A dirty working tree is reported but does not alone invalidate historical artifacts.",
            "This audit does not modify existing records, checkpoints, source files, or Git state.",
        ],
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print("HRSID PROVENANCE CONSISTENCY AUDIT COMPLETE")
    print(f"Overall result: {report['overall_result']}")
    print(f"Checks passed: {report['checks_passed']}")
    print(f"Checks failed: {report['checks_failed']}")
    for check in failures:
        print(f"  FAIL: {check['name']}")

    print("\nFiles:")
    for name, item in file_results.items():
        print(f"  {name}: {'PRESENT' if item['exists'] else 'MISSING'}")
        if item.get("sha256"):
            print(f"    SHA256: {item['sha256']}")

    print(f"\nGit branch: {git_branch['stdout']}")
    print(f"Git HEAD: {head_sha}")
    print(f"Git working tree clean: {git_state['working_tree_clean']}")
    print(f"\nReport: {OUTPUT}")
    print(f"Report SHA256: {sha256_file(OUTPUT)}")
    print("No existing artifacts or Git state were modified.")


if __name__ == "__main__":
    main()
