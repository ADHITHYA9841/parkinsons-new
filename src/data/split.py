"""Reproducible image-level and subject-level dataset splitting."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence, TypeVar

from src.constants import SUBJECT_LEVEL_WARNING
from src.data.dataset import ImageRecord, analyze_dataset
from src.utils.config import load_config, resolve_path
from src.utils.logging import get_logger

LOGGER = get_logger(__name__)
T = TypeVar("T")


def _ratio_tuple(config: dict[str, Any]) -> tuple[float, float, float]:
    split_config = config["split"]
    train = float(split_config.get("train", 0.70))
    validation = float(split_config.get("validation", 0.15))
    test = float(split_config.get("test", 0.15))
    total = train + validation + test
    if abs(total - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0.")
    return train, validation, test


def _split_counts(n_items: int, train_ratio: float, validation_ratio: float) -> tuple[int, int, int]:
    if n_items == 0:
        return 0, 0, 0
    train_count = int(round(n_items * train_ratio))
    validation_count = int(round(n_items * validation_ratio))
    if train_count + validation_count > n_items:
        validation_count = max(0, n_items - train_count)
    test_count = n_items - train_count - validation_count
    if n_items >= 3:
        counts = [train_count, validation_count, test_count]
        for idx, count in enumerate(counts):
            if count == 0:
                largest = max(range(3), key=lambda index: counts[index])
                if counts[largest] > 1:
                    counts[largest] -= 1
                    counts[idx] += 1
        train_count, validation_count, test_count = counts
    return train_count, validation_count, test_count


def stratified_split(
    items: Sequence[T],
    label_fn: Callable[[T], int],
    ratios: tuple[float, float, float],
    seed: int,
) -> dict[str, list[T]]:
    """Split items by label while preserving distribution where practical."""
    train_ratio, validation_ratio, _ = ratios
    randomizer = random.Random(seed)
    by_label: dict[int, list[T]] = defaultdict(list)
    for item in items:
        by_label[label_fn(item)].append(item)

    splits: dict[str, list[T]] = {"train": [], "validation": [], "test": []}
    for label, label_items in by_label.items():
        shuffled = list(label_items)
        randomizer.shuffle(shuffled)
        train_count, validation_count, _ = _split_counts(
            len(shuffled), train_ratio, validation_ratio
        )
        splits["train"].extend(shuffled[:train_count])
        splits["validation"].extend(shuffled[train_count : train_count + validation_count])
        splits["test"].extend(shuffled[train_count + validation_count :])
        LOGGER.debug("Split label %s into %s/%s/%s", label, train_count, validation_count, len(splits["test"]))

    for split_items in splits.values():
        randomizer.shuffle(split_items)
    return splits


def _records_from_report(report: dict[str, Any]) -> list[ImageRecord]:
    return [ImageRecord(**record) for record in report.get("records", [])]


def _subject_groups(records: Iterable[ImageRecord]) -> list[dict[str, Any]]:
    grouped: dict[str, list[ImageRecord]] = defaultdict(list)
    for record in records:
        if record.subject_id is None:
            continue
        grouped[record.subject_id].append(record)

    groups = []
    for subject_id, subject_records in grouped.items():
        labels = Counter(record.label for record in subject_records)
        groups.append(
            {
                "subject_id": subject_id,
                "records": subject_records,
                "label": labels.most_common(1)[0][0],
                "label_conflict": len(labels) > 1,
            }
        )
    return groups


def _linked_groups(
    records: list[ImageRecord], include_subjects: bool, similarity_links: list[dict] | None = None,
    series_groups: dict[str, list[str]] | None = None,
) -> list[dict[str, Any]]:
    """Keep exact duplicates, linked candidates and available subjects together."""
    parents = list(range(len(records)))

    def root(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    seen: dict[tuple[str, str], int] = {}
    for index, record in enumerate(records):
        keys = [("hash", record.sha256 or record.md5)]
        if include_subjects and record.subject_id:
            keys.append(("subject", record.subject_id))
        for key in keys:
            previous = seen.setdefault(key, index)
            parents[root(index)] = root(previous)
    path_to_index = {record.path: index for index, record in enumerate(records)}
    for link in similarity_links or []:
        left, right = path_to_index[link["left"]], path_to_index[link["right"]]
        parents[root(left)] = root(right)
    for paths in (series_groups or {}).values():
        for path in paths[1:]:
            parents[root(path_to_index[path])] = root(path_to_index[paths[0]])
    grouped: dict[int, list[ImageRecord]] = defaultdict(list)
    for index, record in enumerate(records):
        grouped[root(index)].append(record)
    groups = []
    for members in grouped.values():
        labels = {record.label for record in members}
        if len(labels) != 1:
            raise ValueError("Linked images have conflicting labels. Review duplicates and subject IDs before splitting.")
        groups.append({"records": members, "label": next(iter(labels))})
    return groups


def _balanced_group_split(groups: list[dict], ratios: tuple[float, float, float], seed: int) -> dict[str, list]:
    """Assign whole groups while approximately balancing image counts by class."""
    names = ("train", "validation", "test")
    result = {name: [] for name in names}
    randomizer = random.Random(seed)
    by_label: dict[int, list] = defaultdict(list)
    for group in groups:
        by_label[group["label"]].append(group)
    for label in sorted(by_label):
        members = by_label[label]
        randomizer.shuffle(members)
        members.sort(key=lambda group: len(group["records"]), reverse=True)
        total = sum(len(group["records"]) for group in members)
        targets = [total * ratio for ratio in ratios]
        counts = [0, 0, 0]
        for group in members:
            size = len(group["records"])
            eligible = [index for index, target in enumerate(targets) if target > 0]
            index = min(eligible, key=lambda i: (2 * (counts[i] - targets[i]) * size + size * size) / targets[i])
            result[names[index]].append(group)
            counts[index] += size
    return result


def build_splits(config: dict[str, Any], report: dict[str, Any] | None = None) -> tuple[dict[str, list[ImageRecord]], dict[str, Any]]:
    """Build reproducible splits and return records plus a split report."""
    dataset_report = report if report is not None else analyze_dataset(config)
    records = sorted(_records_from_report(dataset_report), key=lambda record: record.path)
    if not records:
        raise ValueError("No validated images are available for splitting.")
    ratios = _ratio_tuple(config)
    seed = int(config["split"].get("random_seed", 42))
    requested_subject_level = str(config["split"].get("subject_level", "auto")).lower()
    subject_level_available = bool(dataset_report.get("subject_level_available"))
    use_subject_level = subject_level_available and requested_subject_level in {"auto", "true", "yes", "1"}

    warnings: list[str] = []
    if not use_subject_level:
        warnings.append(SUBJECT_LEVEL_WARNING)

    links = dataset_report.get("similarity_links", [])
    series_groups = {} if use_subject_level else dataset_report.get("series_groups", {})
    if not use_subject_level and dataset_report.get("unmatched_series_files"):
        raise ValueError("Some filenames do not match the configured series pattern. Review before splitting.")
    groups = _linked_groups(records, include_subjects=use_subject_level, similarity_links=links,
                            series_groups=series_groups)
    group_splits = _balanced_group_split(groups, ratios, seed)
    splits = {
        name: [record for group in groups_for_split for record in group["records"]]
        for name, groups_for_split in group_splits.items()
    }
    validation_scope = "SUBJECT-LEVEL VALIDATION" if use_subject_level else "IMAGE-LEVEL VALIDATION"
    if links:
        warnings.append("High-similarity candidates are grouped using a heuristic. These groups do not establish subject identity.")
    if series_groups:
        warnings.append("Filename series are grouped heuristically. A series is not a verified patient identifier.")

    leakage = detect_split_leakage(splits, int(config["dataset"].get("near_duplicate_hamming_threshold", 6)))
    if leakage["exact_duplicate_overlap"]:
        raise ValueError("Exact duplicates cross subject groups. Review the labels and subject IDs before splitting.")
    if leakage["near_duplicate_overlap"]:
        warnings.append("Perceptual candidates cross splits. Review similarity and subject provenance before interpreting results.")
    digest = hashlib.sha256()
    for name, members in sorted(splits.items()):
        for record in sorted(members, key=lambda item: (item.sha256 or item.md5, item.path)):
            digest.update(f"{name}:{record.sha256 or record.md5}:{record.label}\n".encode())
    split_report = {
        "split_id": digest.hexdigest(),
        "random_seed": seed,
        "ratios": dict(zip(("train", "validation", "test"), ratios)),
        "similarity_group_threshold": dataset_report.get("similarity_group_threshold"),
        "similarity_link_count": len(links),
        "linked_group_count": len(groups),
        "filename_series_group_count": len(series_groups),
        "validation_scope": validation_scope,
        "warnings": warnings,
        "split_counts": {name: len(items) for name, items in splits.items()},
        "class_counts": {
            name: dict(Counter(record.class_name for record in items))
            for name, items in splits.items()
        },
        "leakage_checks": leakage,
    }
    return splits, split_report


def detect_split_leakage(splits: dict[str, list[ImageRecord]], near_duplicate_threshold: int = 6) -> dict[str, Any]:
    """Check for duplicate or subject overlap across splits."""
    subject_to_splits: dict[str, set[str]] = defaultdict(set)
    md5_to_splits: dict[str, set[str]] = defaultdict(set)
    hash_items: list[tuple[str, ImageRecord]] = []

    for split_name, records in splits.items():
        for record in records:
            if record.subject_id:
                subject_to_splits[record.subject_id].add(split_name)
            md5_to_splits[record.sha256 or record.md5].add(split_name)
            hash_items.append((split_name, record))

    subject_overlap = {
        subject: sorted(names)
        for subject, names in subject_to_splits.items()
        if len(names) > 1
    }
    exact_duplicate_overlap = {
        md5: sorted(names)
        for md5, names in md5_to_splits.items()
        if len(names) > 1
    }

    near_duplicate_overlap: list[dict[str, Any]] = []
    near_duplicate_count = 0
    hashes = [int(record.average_hash, 2) for _, record in hash_items]
    for index, (left_split, left) in enumerate(hash_items):
        for right_index in range(index + 1, len(hash_items)):
            right_split, right = hash_items[right_index]
            if left_split == right_split:
                continue
            if (left.sha256 or left.md5) == (right.sha256 or right.md5):
                continue
            distance = (hashes[index] ^ hashes[right_index]).bit_count()
            if distance <= near_duplicate_threshold:
                near_duplicate_count += 1
                if len(near_duplicate_overlap) < 100:
                    near_duplicate_overlap.append(
                    {
                        "left": left.path,
                        "right": right.path,
                        "left_split": left_split,
                        "right_split": right_split,
                        "hamming_distance": distance,
                    }
                    )

    return {
        "subject_overlap": subject_overlap,
        "exact_duplicate_overlap": exact_duplicate_overlap,
        "near_duplicate_overlap": near_duplicate_overlap,
        "near_duplicate_overlap_count": near_duplicate_count,
    }


def save_splits(
    splits: dict[str, list[ImageRecord]],
    split_report: dict[str, Any],
    output_dir: str | Path = "data/splits",
) -> dict[str, Path]:
    """Save split manifests and report."""
    directory = resolve_path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Path] = {}

    for split_name, records in splits.items():
        output_path = directory / f"{split_name}.csv"
        with output_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "path",
                    "class_name",
                    "label",
                    "subject_id",
                    "width",
                    "height",
                    "md5",
                    "sha256",
                    "average_hash",
                    "split",
                ],
            )
            writer.writeheader()
            for record in records:
                writer.writerow(
                    {
                        "path": record.path,
                        "class_name": record.class_name,
                        "label": record.label,
                        "subject_id": record.subject_id or "",
                        "width": record.width,
                        "height": record.height,
                        "md5": record.md5,
                        "sha256": record.sha256,
                        "average_hash": record.average_hash,
                        "split": split_name,
                    }
                )
        outputs[split_name] = output_path

    report_path = directory / "split_report.json"
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(split_report, handle, indent=2)
    outputs["report"] = report_path
    return outputs


def load_split_csv(path: str | Path) -> list[dict[str, str]]:
    """Load a split manifest without requiring pandas."""
    split_path = resolve_path(path)
    with split_path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def validate_split_source(config: dict[str, Any], splits: dict[str, list[dict[str, str]]]) -> None:
    """Prevent reuse of manifests belonging to a different dataset."""
    root = resolve_path(config["dataset"].get("path", "data/raw")).resolve()
    for name, rows in splits.items():
        for row in rows:
            path = resolve_path(row["path"]).resolve()
            if not path.is_relative_to(root):
                raise ValueError(f"{name} manifest contains a path outside the configured dataset: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare train/validation/test splits.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--output-dir", default="data/splits")
    args = parser.parse_args()

    config = load_config(args.config)
    report = analyze_dataset(config)
    splits, split_report = build_splits(config, report)
    outputs = save_splits(splits, split_report, args.output_dir)
    print(json.dumps(split_report, indent=2))
    print("Saved split files:")
    for name, path in outputs.items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
