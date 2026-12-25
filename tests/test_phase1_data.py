from dataclasses import asdict, replace

import pytest

from src.data.dataset import ImageRecord, file_sha256, iter_near_duplicates
from src.data.phase1_audit import _correlation
from src.data.split import build_splits, detect_split_leakage, save_splits, validate_split_source


def record(index, label=0, digest=None, bits=None):
    return ImageRecord(
        path=f"image_{index}.png", class_name="Normal" if label == 0 else "Parkinson",
        label=label, extension=".png", width=128, height=128,
        md5=f"md5-{index}", sha256=digest or f"sha-{index}",
        average_hash=bits or f"{index:064b}",
    )


def test_sha256_and_candidate_screening(tmp_path):
    path = tmp_path / "data"
    path.write_bytes(b"abc")
    assert file_sha256(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    items = [record(1), record(2, bits=f"{1:064b}"), record(3, digest="sha-1")]
    pairs = list(iter_near_duplicates(items, 0))
    assert len(pairs) == 1
    assert pairs[0]["hamming_distance"] == 0


def test_split_groups_exact_duplicates_and_is_reproducible(base_config, tmp_path):
    items = [record(i, i % 2) for i in range(20)]
    items.append(replace(items[0], path="copy.png", md5="copy"))
    report = {"records": [asdict(item) for item in reversed(items)], "subject_level_available": False}
    splits, summary = build_splits(base_config, report)
    again, repeated = build_splits(base_config, report)
    assert splits == again
    assert summary["split_id"] == repeated["split_id"]
    assert not summary["leakage_checks"]["exact_duplicate_overlap"]
    locations = {item.path: name for name, members in splits.items() for item in members}
    assert locations["copy.png"] == locations["image_0.png"]
    outputs = save_splits(splits, summary, tmp_path / "splits")
    assert all(path.exists() for path in outputs.values())


def test_conflicting_exact_labels_block_split(base_config):
    items = [record(0), record(1, 1, digest="sha-0")]
    with pytest.raises(ValueError, match="conflicting labels"):
        build_splits(base_config, {"records": [asdict(item) for item in items]})


def test_overlap_detected_without_subject_ids():
    a = record(0)
    b = replace(a, path="copy.png")
    result = detect_split_leakage({"train": [a], "test": [b]})
    assert result["exact_duplicate_overlap"] == {"sha-0": ["test", "train"]}


def test_similarity_links_are_transitive_and_preserved(base_config):
    items = [record(i, i % 2) for i in range(20)]
    links = [
        {"left": "image_0.png", "right": "image_2.png"},
        {"left": "image_2.png", "right": "image_4.png"},
    ]
    report = {"records": [asdict(item) for item in items], "similarity_links": links}
    splits, summary = build_splits(base_config, report)
    locations = {item.path: name for name, members in splits.items() for item in members}
    assert locations["image_0.png"] == locations["image_2.png"] == locations["image_4.png"]
    assert summary["similarity_link_count"] == 2


def test_conflicting_similarity_link_blocks_split(base_config):
    items = [record(0), record(1, 1)]
    report = {"records": [asdict(item) for item in items],
              "similarity_links": [{"left": "image_0.png", "right": "image_1.png"}]}
    with pytest.raises(ValueError, match="conflicting labels"):
        build_splits(base_config, report)


def test_filename_series_stays_in_one_split(base_config):
    items = [record(i, i % 2) for i in range(20)]
    report = {"records": [asdict(item) for item in items],
              "series_groups": {"series_a": ["image_0.png", "image_2.png", "image_4.png"]}}
    splits, summary = build_splits(base_config, report)
    locations = {item.path: name for name, members in splits.items() for item in members}
    assert len({locations[f"image_{i}.png"] for i in (0, 2, 4)}) == 1
    assert summary["filename_series_group_count"] == 1


def test_split_source_rejects_different_dataset(base_config, tmp_path):
    base_config["dataset"]["path"] = str(tmp_path / "dataset")
    validate_split_source(base_config, {"train": [{"path": str(tmp_path / "dataset" / "a.png")}]})
    with pytest.raises(ValueError, match="outside the configured dataset"):
        validate_split_source(base_config, {"train": [{"path": str(tmp_path / "other" / "a.png")}]})


def test_thumbnail_correlation_handles_constant_images():
    import numpy as np
    assert _correlation(np.ones((2, 2)), np.ones((2, 2))) is None
    a = np.arange(4, dtype=np.float32).reshape(2, 2)
    assert _correlation(a, a) == pytest.approx(1.0)
