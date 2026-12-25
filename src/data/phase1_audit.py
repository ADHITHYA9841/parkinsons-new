"""Export dataset quality, similarity and distribution evidence for review."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from src.data.dataset import ImageRecord, analyze_dataset, iter_near_duplicates, save_dataset_report
from src.data.similarity import correlation as _correlation, thumbnail as _thumbnail
from src.utils.config import load_config, resolve_path


def export_audit(config: dict, output_dir: str | Path) -> dict:
    """Write complete candidate pairs for review without excluding images."""
    directory = resolve_path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    report = analyze_dataset(config)
    if report["missing_dataset_path"] or report["missing_class_dirs"] or not report["total_images"]:
        raise ValueError("Dataset or required class directories are missing.")
    records = [ImageRecord(**record) for record in report["records"]]
    thumbnails = {record.path: _thumbnail(record.path) for record in records}
    threshold = int(config["dataset"].get("near_duplicate_hamming_threshold", 6))
    distances = Counter()
    class_pairs = Counter()
    candidate_path = directory / "near_duplicate_candidates.csv"
    with candidate_path.open("w", newline="", encoding="utf-8") as handle:
        fields = ["left", "right", "left_class", "right_class", "hamming_distance",
                  "thumbnail_correlation", "thumbnail_mae", "proposed_action"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for candidate in iter_near_duplicates(records, threshold):
            left, right = thumbnails[candidate["left"]], thumbnails[candidate["right"]]
            correlation = _correlation(left, right)
            distances[candidate["hamming_distance"]] += 1
            class_pairs[" / ".join(sorted((candidate["left_class"], candidate["right_class"])))] += 1
            writer.writerow({
                **candidate,
                "thumbnail_correlation": "" if correlation is None else round(correlation, 6),
                "thumbnail_mae": round(float(np.abs(left - right).mean()), 4),
                "proposed_action": "Review; no automatic exclusion",
            })
    summary = {
        "candidate_count": sum(distances.values()),
        "hamming_distance_counts": dict(sorted(distances.items())),
        "class_pair_counts": dict(sorted(class_pairs.items())),
        "similarity_method": "Pearson correlation and mean absolute error of unaligned 32x32 grayscale thumbnails",
        "interpretation": "Screening only. Similarity does not establish patient identity or duplicate status.",
    }
    report["similarity_summary"] = summary
    save_dataset_report(report, directory / "dataset_report.json")
    (directory / "similarity_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _distribution_plot(report, directory / "dataset_distribution.png")
    return report


def _distribution_plot(report: dict, output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    counts = report["class_counts"]
    axes[0].bar(list(counts), list(counts.values()))
    axes[0].set_title("Images by class")
    axes[0].set_ylabel("Image count")
    dimensions = report["dimensions"]["unique_dimensions"]
    axes[1].barh(list(dimensions), list(dimensions.values()))
    axes[1].set_title("Image dimensions")
    axes[1].set_xlabel("Image count")
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--output-dir", default="reports/evaluation/phase1")
    args = parser.parse_args()
    report = export_audit(load_config(args.config), args.output_dir)
    print(json.dumps({"images": report["total_images"], "class_counts": report["class_counts"],
                      "exact_duplicate_groups": len(report["duplicate_files"]),
                      "near_duplicate_candidates": report["near_duplicate_candidate_count"]}, indent=2))


if __name__ == "__main__":
    main()
