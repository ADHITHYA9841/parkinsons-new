"""Verify saved manifests without running model evaluation."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from src.data.dataset import file_sha256
from src.data.split import build_splits, load_split_csv
from src.utils.config import load_config, resolve_path


def verify(config: dict, report_path: str | Path, split_dir: str | Path) -> dict:
    report = json.loads(resolve_path(report_path).read_text(encoding="utf-8"))
    directory = resolve_path(split_dir)
    summary = json.loads((directory / "split_report.json").read_text(encoding="utf-8"))
    expected = {record["path"]: record for record in report["records"]}
    seen: dict[str, str] = {}
    errors = []
    counts = {}
    for name in ("train", "validation", "test"):
        rows = load_split_csv(directory / f"{name}.csv")
        counts[name] = dict(Counter(row["class_name"] for row in rows))
        if set(counts[name]) != set(config["dataset"]["class_dirs"]):
            errors.append(f"{name}: missing class")
        for row in rows:
            path = row["path"]
            if path in seen:
                errors.append(f"Repeated manifest path: {path}")
            seen[path] = name
            if path not in expected:
                errors.append(f"Unexpected path: {path}")
                continue
            record = expected[path]
            if row["label"] != str(record["label"]) or row["class_name"] != record["class_name"]:
                errors.append(f"Label mismatch: {path}")
            if row["sha256"] != record["sha256"] or file_sha256(Path(path)) != record["sha256"]:
                errors.append(f"Hash mismatch: {path}")
    if set(seen) != set(expected):
        errors.append("Manifest coverage differs from the dataset report.")
    for link in report.get("similarity_links", []):
        if seen.get(link["left"]) != seen.get(link["right"]):
            errors.append(f"Linked candidates cross splits: {link['left']} / {link['right']}")
    if not report.get("subject_level_available"):
        for series, paths in report.get("series_groups", {}).items():
            if len({seen.get(path) for path in paths}) > 1:
                errors.append(f"Filename series crosses splits: {series}")
    rebuilt_splits, rebuilt = build_splits(config, report)
    if rebuilt["split_id"] != summary["split_id"]:
        errors.append("Rebuilt split identifier differs.")
    for name in ("train", "validation", "test"):
        if {path for path, split in seen.items() if split == name} != {
            record.path for record in rebuilt_splits[name]
        }:
            errors.append(f"{name}: rebuilt membership differs.")
    return {"status": "FAIL" if errors else "PASS", "split_id": summary["split_id"],
            "class_counts": counts, "images": len(seen), "errors": errors}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--report", default="reports/evaluation/phase1/dataset_report.json")
    parser.add_argument("--splits", default="data/splits")
    parser.add_argument("--output", default="reports/evaluation/phase1/split_verification.json")
    args = parser.parse_args()
    result = verify(load_config(args.config), args.report, args.splits)
    resolve_path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
