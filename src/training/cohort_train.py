"""Train and evaluate a separate subject-level, two-cohort experiment."""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml

from src.data.dataset import file_sha256
from src.data.prepare_cohorts import ROOT
from src.evaluation.metrics import classification_metrics
from src.models.cnn import build_model
from src.training.transfer import _features, _head
from src.training.transfer_refine import augment_batch
from src.utils.config import resolve_path

OUTPUT = "models/external_cohorts"
REPORT = "reports/evaluation/external_cohorts"


def load_partition(manifest, split):
    rows = [row for row in manifest["subjects"] if row["split"] == split]
    arrays = []
    for row in rows:
        path = Path(row["path"])
        if file_sha256(path) != row["sha256"]:
            raise ValueError(f"Prepared subject changed: {path}")
        with np.load(path) as data:
            arrays.append(data["images"])
    images = torch.from_numpy(np.stack(arrays)).float() / 255.0
    images = images.unsqueeze(2).expand(-1, -1, 3, -1, -1)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)
    images = (images - mean) / std
    labels = torch.tensor([row["label"] for row in rows], dtype=torch.long)
    return images, labels, rows


def model_config(name, weights):
    return {"model": {"name": name, "input_channels": 3, "num_classes": 2,
                      "transfer_learning": {"pretrained": True, "weights": weights, "freeze_backbone": True}},
            "preprocessing": {"image_size": [128, 128], "grayscale": False, "normalize": "imagenet"}}


def _batches(length, size, generator=None):
    ids = torch.randperm(length, generator=generator) if generator else torch.arange(length)
    return ids.split(size)


def _predict(model, images, name, batch_size, cached=False):
    model.eval()
    logits = []
    with torch.no_grad():
        for idx in _batches(len(images), batch_size):
            x = images[idx]
            if cached:
                out = _head(model, name)(x.flatten(0, 1))
            else:
                out = model(x.flatten(0, 1))
            logits.append(out.reshape(len(idx), -1, 2).mean(1))
    return torch.cat(logits)


def _metrics(logits, labels):
    loss = float(torch.nn.functional.cross_entropy(logits, labels))
    metrics = classification_metrics(labels.numpy(), logits.softmax(1)[:, 1].numpy())
    return loss, metrics


def _score(loss, metrics):
    return ((metrics["sensitivity"] + metrics["specificity"]) / 2, metrics["roc_auc"] or 0, -loss)


def train_one(name, settings, train, validation, split_sha, output):
    seed = settings["random_seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    rng = random.Random(seed)
    config = model_config(name, settings["weights"])
    model = build_model(config)
    train_x, train_y, _ = train
    val_x, val_y, _ = validation
    batch = settings["subject_batch_size"]
    counts = torch.bincount(train_y, minlength=2).float()
    criterion = torch.nn.CrossEntropyLoss(weight=(len(train_y) / (2 * counts)).sqrt())
    output.mkdir(parents=True, exist_ok=False)
    history, best_score, selected = [], None, None
    start = time.perf_counter()
    for stage, epoch_key, lr_key in (
        ("head", "head_epochs", "head_learning_rate"),
        ("fine_tune", "fine_tune_epochs", "backbone_learning_rate"),
    ):
        for p in model.parameters():
            p.requires_grad = False
        for p in _head(model, name).parameters():
            p.requires_grad = True
        cached = stage == "head"
        blocks = ([model.layer4] if name == "resnet18" else list(model.features.children())[-2:])
        if cached:
            model.eval()
            with torch.no_grad():
                def extract(images):
                    chunks = []
                    for idx in _batches(len(images), batch):
                        x = images[idx]
                        chunks.append(_features(model, name, x.flatten(0, 1)).reshape(len(idx), x.shape[1], -1))
                    return torch.cat(chunks)
                stage_x, stage_v = extract(train_x), extract(val_x)
        else:
            stage_x, stage_v = train_x, val_x
            for block in blocks:
                for p in block.parameters():
                    p.requires_grad = True
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                       lr=settings[lr_key], weight_decay=settings["weight_decay"])
        stale, stage_best = 0, None
        stage_path = output / f"{stage}_best.pt"
        for epoch in range(1, settings[epoch_key] + 1):
            model.eval()
            _head(model, name).train()
            if not cached:
                for block in blocks:
                    block.train()
            total = 0
            for idx in _batches(len(train_y), batch, generator):
                x = stage_x[idx]
                optimizer.zero_grad()
                if not cached:
                    x = augment_batch(x.flatten(0, 1), rng, settings["rotation_degrees"],
                                      settings["translation_fraction"]).reshape_as(x)
                flat = x.flatten(0, 1)
                logits = (_head(model, name)(flat) if cached else model(flat)).reshape(len(idx), -1, 2).mean(1)
                loss = criterion(logits, train_y[idx])
                loss.backward()
                optimizer.step()
                total += float(loss.detach()) * len(idx)
            val_logits = _predict(model, stage_v, name, batch, cached)
            val_loss, metrics = _metrics(val_logits, val_y)
            score = _score(val_loss, metrics)
            entry = {"stage": stage, "epoch": epoch, "train_loss": total / len(train_y),
                     "validation_loss": val_loss, "validation_metrics": metrics, "balanced_accuracy": score[0]}
            history.append(entry)
            print(name, stage, epoch, "val_balanced_accuracy", round(score[0], 4), flush=True)
            if stage_best is None or score > stage_best:
                stage_best, stale = score, 0
                torch.save({"model_state_dict": model.state_dict(), "config": config, "metadata": entry}, stage_path)
                if best_score is None or score > best_score:
                    best_score = score
                    selected = {"checkpoint": str(stage_path), "stage": stage, "epoch": epoch,
                                "validation_metrics": metrics, "validation_loss": val_loss}
            else:
                stale += 1
                if stale >= settings["patience"]:
                    break
        if cached:
            model.load_state_dict(torch.load(stage_path, map_location="cpu", weights_only=False)["model_state_dict"])
        (output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    result = {"model": name, "settings": settings, "split_sha256": split_sha, "selected": selected,
              "duration_seconds": time.perf_counter() - start, "test_metrics": None}
    (output / "experiment.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def train():
    settings = yaml.safe_load(resolve_path("configs/external_cohorts.yaml").read_text(encoding="utf-8"))
    manifest_path = resolve_path(ROOT) / "processed" / "split_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    output = resolve_path(OUTPUT)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    torch.set_num_threads(settings["threads"])
    training = load_partition(manifest, "train")
    validation = load_partition(manifest, "validation")
    split_sha = file_sha256(manifest_path)
    selections = {}
    for name in settings["models"]:
        result = train_one(name, settings, training, validation, split_sha, output / name)
        selected = result["selected"]
        selections[name] = {**selected, "sha256": file_sha256(Path(selected["checkpoint"]))}
    report = resolve_path(REPORT)
    report.mkdir(parents=True, exist_ok=True)
    with (report / "selection.json").open("x", encoding="utf-8") as handle:
        json.dump({"split_sha256": split_sha, "models": selections,
                   "selection": "Validation balanced accuracy, then ROC-AUC and loss"}, handle, indent=2)


def evaluate():
    report = resolve_path(REPORT)
    selection = json.loads((report / "selection.json").read_text(encoding="utf-8"))
    if (report / "held_out.json").exists():
        raise FileExistsError("Held-out results already exist.")
    manifest_path = resolve_path(ROOT) / "processed" / "split_manifest.json"
    if file_sha256(manifest_path) != selection["split_sha256"]:
        raise ValueError("Split manifest changed after selection.")
    for item in selection["models"].values():
        if file_sha256(Path(item["checkpoint"])) != item["sha256"]:
            raise ValueError("Selected checkpoint changed.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    images, labels, rows = load_partition(manifest, "test")
    torch.set_num_threads(2)
    results = {}
    for name, item in selection["models"].items():
        ckpt = torch.load(item["checkpoint"], map_location="cpu", weights_only=False)
        model = build_model(ckpt["config"], initialize_pretrained=False)
        model.load_state_dict(ckpt["model_state_dict"])
        logits = _predict(model, images, name, 4)
        loss, metrics = _metrics(logits, labels)
        scores = logits.softmax(1)[:, 1].numpy()
        by_source = {}
        for source in sorted({row["source"] for row in rows}):
            mask = np.array([row["source"] == source for row in rows])
            by_source[source] = classification_metrics(labels.numpy()[mask], scores[mask])
        results[name] = {"metrics": metrics, "loss": loss, "by_source": by_source,
                         "subject_count": len(rows), "checkpoint_sha256": item["sha256"]}
        with (report / f"{name}_predictions.csv").open("x", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["source", "subject", "label", "parkinson_probability"])
            writer.writerows((row["source"], row["subject"], row["label"], float(score))
                             for row, score in zip(rows, scores))
    (report / "held_out.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--train", action="store_true")
    group.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    train() if args.train else evaluate()


if __name__ == "__main__":
    main()
