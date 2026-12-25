"""Download subject-labelled research cohorts for a separate experiment."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import requests

from src.utils.config import resolve_path

NYU = "https://s3.amazonaws.com/openneuro.org/ds005892"
NTUA = "https://api.github.com/repos/ails-lab/ntua-parkinson-dataset"


def _get(url, **kwargs):
    response = requests.get(url, timeout=90, **kwargs)
    response.raise_for_status()
    return response


def _ntua_series(tree):
    subjects = {}
    for entry in tree:
        match = re.fullmatch(r"(Non PD Patients|PD Patients)/(Subject\d+)/1.MRI/(.+)_(\d+)\.png", entry["path"])
        if not match:
            continue
        group, subject, series, number = match.groups()
        lower = series.lower()
        axial = re.search(r"t1.*(?:tra|ax)|(?:ax|tra).*t1|ax_fspgr", lower)
        excluded = re.search(r"\+|gd|clear|iv|scout|lumbar|sub|dark|_np|^et1", lower)
        if axial and not excluded:
            subjects.setdefault((group, subject), {}).setdefault(series, []).append((int(number), entry))
    result = []
    for (group, subject), series in sorted(subjects.items()):
        # Prefer 3D/MPR acquisitions, then the largest available series.
        chosen = min(series, key=lambda key: (not bool(re.search(r"mpr|3d|fspgr", key, re.I)),
                                               -len(series[key]), key))
        slices = sorted(series[chosen], key=lambda item: item[0])
        if len(slices) < 5:
            continue
        indices = sorted({round((len(slices) - 1) * fraction) for fraction in (0.35, 0.425, 0.5, 0.575, 0.65)})
        result.append({"subject": subject, "label": int(group == "PD Patients"), "series": chosen,
                       "slices": [slices[index][1] for index in indices]})
    return result


def _download(task):
    url, path, size, git_sha = task
    path = Path(path)
    if path.exists():
        content = path.read_bytes()
    else:
        content = _get(url).content
    if len(content) != size:
        raise ValueError(f"Size mismatch: {path}")
    if git_sha:
        digest = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
        if digest != git_sha:
            raise ValueError(f"Git blob hash mismatch: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_bytes(content)
    return {"path": str(path), "sha256": hashlib.sha256(content).hexdigest(), "url": url}


def download():
    root = resolve_path("data/external/research_cohorts/raw")
    participants = _get(f"{NYU}/participants.tsv").text
    description = _get(f"{NYU}/dataset_description.json").json()
    if description.get("License") != "CC0":
        raise ValueError("Review the NYU dataset license before downloading.")
    rows = list(csv.DictReader(io.StringIO(participants), delimiter="\t"))
    listing = _get("https://s3.amazonaws.com/openneuro.org",
                   params={"list-type": 2, "prefix": "ds005892/sub-", "max-keys": 1000})
    xml = ET.fromstring(listing.content)
    ns = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
    sizes = {item.find("s:Key", ns).text: int(item.find("s:Size", ns).text)
             for item in xml.findall("s:Contents", ns)}
    tasks, subjects = [], []
    for row in rows:
        subject, group = row["participant_id"], row["group"]
        if group not in {"Control", "PD-NC", "PD-MCI"}:
            raise ValueError(f"Unknown group: {group}")
        url = f"{NYU}/{subject}/anat/{subject}_T1w.nii.gz"
        key = f"ds005892/{subject}/anat/{subject}_T1w.nii.gz"
        path = root / "nyu" / f"{subject}_T1w.nii.gz"
        tasks.append((url, path, sizes[key], None))
        subjects.append({"source": "nyu", "subject": subject, "label": int(group != "Control"),
                         "group": group, "files": [str(path)]})

    snapshot = json.loads((root.parent / "ntua_selected.json").read_text(encoding="utf-8"))
    for subject in snapshot["subjects"]:
        paths = []
        for entry in subject["slices"]:
            url = f"https://raw.githubusercontent.com/ails-lab/ntua-parkinson-dataset/master/{quote(entry['path'], safe='/')}"
            path = root / "ntua" / subject["subject"] / Path(entry["path"]).name
            tasks.append((url, path, entry["size"], entry["sha"]))
            paths.append(str(path))
        subjects.append({"source": "ntua", "subject": subject["subject"], "label": subject["label"],
                         "series": subject["series"], "files": paths})
    with ThreadPoolExecutor(max_workers=6) as pool:
        files = list(pool.map(_download, tasks))
    manifest = {"nyu_source": NYU, "nyu_license": "CC0", "ntua_tree_sha": snapshot["tree_sha"],
                "ntua_source": "https://github.com/ails-lab/ntua-parkinson-dataset",
                "ntua_usage": "Repository describes data as available for academic use",
                "selection": "One non-contrast axial T1 series per NTUA subject, five central slices",
                "subjects": subjects, "files": files}
    destination = root.parent / "download_manifest.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Downloaded {len(files)} files for {len(subjects)} subjects to {root}", flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    download()
