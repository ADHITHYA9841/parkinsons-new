"""Freeze validation selections, then evaluate each selected transfer model once."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from src.data.dataset import file_sha256
from src.data.split import load_split_csv
from src.evaluation.metrics import classification_metrics
from src.evaluation.plots import save_confusion_matrix, save_roc_curve
from src.models.cnn import build_model
from src.training.transfer import _batches, _load_images
from src.utils.config import resolve_path

NAMES = ("resnet18", "efficientnet_b0")
RUNS = ("models/phase2_recorded", "models/phase2_lower_lr_recorded")
OUTPUT = "reports/evaluation/phase2"


def record_evaluation(metrics_path: Path) -> None:
    """Attach measured held-out metrics to the selected experiment record."""
    result = json.loads(metrics_path.read_text(encoding="utf-8"))
    experiment_path = Path(result["selection"]["checkpoint"]).parent / "experiment.json"
    experiment = json.loads(experiment_path.read_text(encoding="utf-8"))
    if experiment["experiment_id"] != result["selection"]["experiment_id"]:
        raise ValueError("Evaluation does not match the experiment record.")
    experiment["test_metrics"] = result["metrics"]
    experiment["test_evaluation"] = str(metrics_path)
    experiment_path.write_text(json.dumps(experiment, indent=2), encoding="utf-8")


def freeze_selection() -> dict:
    directory = resolve_path(OUTPUT)
    directory.mkdir(parents=True, exist_ok=True)
    selection_path = directory / "selection.json"
    if selection_path.exists():
        raise FileExistsError("Selection is already frozen.")
    selection = {"policy": "Lowest unweighted validation cross-entropy across recorded runs", "models": {}}
    split_ids = set()
    for name in NAMES:
        candidates = []
        for root in RUNS:
            experiment = json.loads((resolve_path(root) / name / "experiment.json").read_text(encoding="utf-8"))
            split_ids.add(experiment["split_id"])
            chosen = experiment["selected"]
            candidates.append({"experiment_id": experiment["experiment_id"], "stage": chosen["stage"],
                               "epoch": chosen["epoch"], "validation_loss": chosen["validation_loss"],
                               "validation_metrics": chosen["validation_metrics"], "checkpoint": chosen["checkpoint"]})
        best = min(candidates, key=lambda item: item["validation_loss"])
        selection["models"][name] = {"selected": best, "candidates": candidates,
                                     "checkpoint_sha256": file_sha256(Path(best["checkpoint"]))}
    if len(split_ids) != 1:
        raise ValueError("Experiments used different splits.")
    selection["split_id"] = split_ids.pop()
    with selection_path.open("x", encoding="utf-8") as handle:
        json.dump(selection, handle, indent=2)
    return selection


def evaluate_frozen() -> None:
    directory = resolve_path(OUTPUT)
    selection = json.loads((directory / "selection.json").read_text(encoding="utf-8"))
    split_summary = json.loads(resolve_path("data/splits/split_report.json").read_text(encoding="utf-8"))
    if split_summary["split_id"] != selection["split_id"]:
        raise ValueError("The split changed after model selection.")
    for name in NAMES:
        entry = selection["models"][name]
        if file_sha256(Path(entry["selected"]["checkpoint"])) != entry["checkpoint_sha256"]:
            raise ValueError(f"Selected checkpoint changed: {name}")
        if (directory / name).exists():
            raise FileExistsError(f"Held-out evaluation already exists for {name}.")
    rows = load_split_csv("data/splits/test.csv")
    torch.set_num_threads(2)
    for name in NAMES:
        entry = selection["models"][name]
        checkpoint = torch.load(entry["selected"]["checkpoint"], map_location="cpu", weights_only=False)
        model = build_model(checkpoint["config"], initialize_pretrained=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        images, labels = _load_images(rows, checkpoint["config"])
        scores = []
        start = time.perf_counter()
        with torch.no_grad():
            for indices in _batches(len(labels), 16):
                scores.extend(torch.softmax(model(images[indices]), dim=1)[:, 1].tolist())
        elapsed = time.perf_counter() - start
        scores = np.asarray(scores)
        truth = labels.numpy()
        metrics = classification_metrics(truth, scores, threshold=0.5)
        output = directory / name
        output.mkdir()
        with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["path", "label", "parkinson_probability", "prediction"])
            writer.writeheader()
            for row, score in zip(rows, scores):
                writer.writerow({"path": row["path"], "label": row["label"],
                                 "parkinson_probability": float(score), "prediction": int(score >= 0.5)})
        result = {"model": name, "split_id": selection["split_id"], "selection": entry["selected"],
                  "checkpoint_sha256": entry["checkpoint_sha256"], "metrics": metrics,
                  "positive_class": "Parkinson", "images": len(rows),
                  "inference_seconds": elapsed, "milliseconds_per_image": elapsed * 1000 / len(rows),
                  "parameter_count": sum(p.numel() for p in model.parameters()),
                  "limitation": "Image-level evaluation with unverified patient independence."}
        (output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        record_evaluation(output / "metrics.json")
        save_confusion_matrix(metrics, output / "confusion_matrix.png")
        save_roc_curve(truth, scores, metrics["roc_auc"], output / "roc_curve.png")
        print(name, json.dumps(metrics), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze", action="store_true")
    group.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        print(json.dumps(freeze_selection(), indent=2))
    else:
        evaluate_frozen()


if __name__ == "__main__":
    main()
