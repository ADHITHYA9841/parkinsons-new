"""Summarize candidate overlap and render examples for human review."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw

from src.data.split import load_split_csv
from src.utils.config import resolve_path


def review(audit_dir: str | Path, split_dir: str | Path) -> dict:
    directory = resolve_path(audit_dir)
    splits = {}
    for name in ("train", "validation", "test"):
        for row in load_split_csv(resolve_path(split_dir) / f"{name}.csv"):
            splits[row["path"]] = name
    thresholds = (0.90, 0.95, 0.99)
    totals, cross = Counter(), Counter()
    candidates = []
    with (directory / "near_duplicate_candidates.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if not row["thumbnail_correlation"]:
                continue
            score = float(row["thumbnail_correlation"])
            crosses = splits[row["left"]] != splits[row["right"]]
            for threshold in thresholds:
                if score >= threshold:
                    totals[str(threshold)] += 1
                    if crosses:
                        cross[str(threshold)] += 1
            if crosses:
                candidates.append(row)
    candidates.sort(key=lambda row: float(row["thumbnail_correlation"]), reverse=True)
    chosen, used = [], set()
    for row in candidates:
        if row["left"] in used or row["right"] in used:
            continue
        chosen.append(row)
        used.update((row["left"], row["right"]))
        if len(chosen) == 12:
            break
    if chosen:
        sheet = Image.new("RGB", (800, len(chosen) * 190), "white")
        draw = ImageDraw.Draw(sheet)
        for index, row in enumerate(chosen):
            y = index * 190
            for column, key in enumerate(("left", "right")):
                with Image.open(row[key]) as image:
                    image = image.convert("RGB")
                    image.thumbnail((190, 160))
                    sheet.paste(image, (column * 400, y))
                draw.text((column * 400, y + 160), Path(row[key]).name[:52], fill="black")
            draw.text((200, y + 20), f"{row['thumbnail_correlation']} {splits[row['left']]} / {splits[row['right']]}", fill="black")
        sheet.save(directory / "similarity_review.png")
    summary = {"candidate_counts_at_or_above_correlation": dict(totals),
               "cross_split_counts_at_or_above_correlation": dict(cross),
               "interpretation": "Thresholds are heuristic screening values. Review images and provenance."}
    (directory / "split_similarity_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", default="reports/evaluation/phase1")
    parser.add_argument("--splits", default="data/splits")
    args = parser.parse_args()
    print(json.dumps(review(args.audit_dir, args.splits), indent=2))


if __name__ == "__main__":
    main()
