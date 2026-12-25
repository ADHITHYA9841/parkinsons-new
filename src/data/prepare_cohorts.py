"""Prepare fixed subject-level splits from the downloaded research cohorts."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image

from src.data.dataset import file_sha256
from src.utils.config import resolve_path

ROOT = "data/external/research_cohorts"


def normalize_slice(array: np.ndarray, size: int = 128) -> np.ndarray:
    array = np.asarray(array, dtype=np.float32)
    if array.ndim != 2 or not np.isfinite(array).all():
        raise ValueError("Expected a finite 2D image.")
    nonzero = array[array > 0]
    if not len(nonzero):
        raise ValueError("Empty MRI slice.")
    low, high = np.percentile(nonzero, [1, 99])
    if high <= low:
        raise ValueError("Constant MRI slice.")
    mask = array > max(0, low * 0.1)
    y, x = np.where(mask)
    array = array[y.min():y.max() + 1, x.min():x.max() + 1]
    pixels = (np.clip((array - low) / (high - low), 0, 1) * 255).astype(np.uint8)
    return np.asarray(Image.fromarray(pixels).resize((size, size), Image.Resampling.BILINEAR))


def subject_slices(subject: dict) -> np.ndarray:
    if subject["source"] == "nyu":
        volume = np.asarray(nib.as_closest_canonical(nib.load(subject["files"][0])).dataobj, dtype=np.float32)
        volume = np.squeeze(volume)
        if volume.ndim != 3 or not np.isfinite(volume).all():
            raise ValueError("Expected a finite 3D T1 volume.")
        positive = volume[volume > 0]
        threshold = float(np.percentile(positive, 15))
        coverage = np.count_nonzero(volume > threshold, axis=(0, 1))
        valid = np.flatnonzero(coverage >= coverage.max() * 0.35)
        indices = [int(round(valid[0] + fraction * (valid[-1] - valid[0])))
                   for fraction in (0.35, 0.425, 0.5, 0.575, 0.65)]
        arrays = [np.rot90(volume[:, :, index]) for index in indices]
    else:
        arrays = []
        for path in subject["files"]:
            with Image.open(path) as image:
                arrays.append(np.asarray(image.convert("L")))
    return np.stack([normalize_slice(array) for array in arrays])


def assign_splits(subjects: list[dict], seed: int = 42) -> dict[str, str]:
    groups = defaultdict(list)
    for subject in subjects:
        groups[(subject["source"], subject["label"])].append(subject["subject"])
    rng = random.Random(seed)
    assignments = {}
    for (source, _), ids in sorted(groups.items()):
        ids = sorted(ids)
        rng.shuffle(ids)
        n = len(ids)
        if n < 5:
            raise ValueError("Each source and class requires at least five subjects.")
        n_val, n_test = max(1, round(n * 0.2)), max(1, round(n * 0.2))
        for index, subject in enumerate(ids):
            key = f"{source}:{subject}"
            if key in assignments:
                raise ValueError(f"Duplicate subject: {key}")
            assignments[key] = "validation" if index < n_val else "test" if index < n_val + n_test else "train"
    return assignments


def prepare():
    root = resolve_path(ROOT)
    manifest = json.loads((root / "download_manifest.json").read_text(encoding="utf-8"))
    output = root / "processed"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    hashes = {entry["path"]: entry["sha256"] for entry in manifest["files"]}
    subjects = manifest["subjects"]
    splits = assign_splits(subjects)
    output.mkdir(parents=True)
    records = []
    for subject in subjects:
        for path in subject["files"]:
            if file_sha256(Path(path)) != hashes[path]:
                raise ValueError(f"Source file changed: {path}")
        key = f"{subject['source']}:{subject['subject']}"
        destination = output / f"{subject['source']}_{subject['subject']}.npz"
        np.savez_compressed(destination, images=subject_slices(subject))
        records.append({"source": subject["source"], "subject": subject["subject"], "label": subject["label"],
                        "split": splits[key], "path": str(destination), "sha256": file_sha256(destination)})
    (output / "split_manifest.json").write_text(json.dumps({"seed": 42, "subjects": records}, indent=2), encoding="utf-8")
    print(f"Prepared {len(records)} subjects in {output}", flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    prepare()
