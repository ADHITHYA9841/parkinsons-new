"""Train transfer models using only the shared training and validation manifests."""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml

from src.data.split import load_split_csv, validate_split_source
from src.evaluation.metrics import classification_metrics
from src.models.cnn import build_model
from src.preprocessing.image import preprocess_image
from src.utils.config import load_config, resolve_path


def transfer_config(base: dict, settings: dict, name: str) -> dict:
    """Create the exact configuration stored in each checkpoint."""
    config = deepcopy(base)
    config["model"].update(name=name, input_channels=3, num_classes=2)
    config["model"]["transfer_learning"] = {
        "pretrained": True, "weights": settings["weights"], "freeze_backbone": True
    }
    config["preprocessing"].update(image_size=settings["image_size"], grayscale=False, normalize="imagenet")
    config["augmentation"]["enabled"] = False
    config["inference"].update(threshold=0.5, ensemble_model_paths=[], ensemble_model_weights=[],
                               model_path=f"{settings.get('output_root', 'models/phase2')}/{name}/feature_extraction_best.pt")
    config["split"]["random_seed"] = settings["random_seed"]
    return config


def _load_images(rows: list[dict], config: dict) -> tuple[torch.Tensor, torch.Tensor]:
    images = np.stack([preprocess_image(row["path"], config) for row in rows])
    labels = torch.tensor([int(row["label"]) for row in rows], dtype=torch.long)
    return torch.from_numpy(images), labels


def _head(model, name):
    return model.fc if name == "resnet18" else model.classifier


def _last_block(model, name):
    return model.layer4 if name == "resnet18" else model.features[-2:]


def _features(model, name, images):
    if name == "resnet18":
        x = model.maxpool(model.relu(model.bn1(model.conv1(images))))
        x = model.layer4(model.layer3(model.layer2(model.layer1(x))))
        return model.avgpool(x).flatten(1)
    return model.avgpool(model.features(images)).flatten(1)


def _batches(length, batch_size, generator=None):
    indices = torch.randperm(length, generator=generator) if generator is not None else torch.arange(length)
    return indices.split(batch_size)


def _evaluate(model, images, labels, batch_size, criterion, name, cached=False):
    model.eval()
    losses, scores = [], []
    with torch.no_grad():
        for indices in _batches(len(labels), batch_size):
            logits = _head(model, name)(images[indices]) if cached else model(images[indices])
            losses.append(float(criterion(logits, labels[indices])) * len(indices))
            scores.extend(torch.softmax(logits, dim=1)[:, 1].tolist())
    return sum(losses) / len(labels), classification_metrics(labels.numpy(), np.array(scores))


def train_transfer(name: str, config: dict, settings: dict, train_data, validation_data,
                   split_id: str, output: Path) -> dict:
    seed = int(settings["random_seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    output.mkdir(parents=True, exist_ok=True)
    model = build_model(config)
    train_x, train_y = train_data
    val_x, val_y = validation_data
    batch_size = int(settings["batch_size"])
    counts = Counter(train_y.tolist())
    weights = torch.tensor([len(train_y) / (2 * counts[i]) for i in range(2)], dtype=torch.float32)
    train_criterion = torch.nn.CrossEntropyLoss(weight=weights)
    val_criterion = torch.nn.CrossEntropyLoss()
    history, stages = [], {}
    overall_start = time.perf_counter()
    run_id = settings.get("run_id", "phase2")
    best_loss = float("inf")
    selected = None
    for stage, epochs_key, lr_key in (
        ("feature_extraction", "head_epochs", "head_learning_rate"),
        ("fine_tuning", "fine_tune_epochs", "fine_tune_learning_rate"),
    ):
        start = time.perf_counter()
        for parameter in model.parameters():
            parameter.requires_grad = False
        for parameter in _head(model, name).parameters():
            parameter.requires_grad = True
        cached = stage == "feature_extraction"
        if cached:
            model.eval()
            with torch.no_grad():
                def extract(images):
                    return torch.cat([_features(model, name, images[i]) for i in _batches(len(images), batch_size)])
                stage_train, stage_val = extract(train_x), extract(val_x)
        else:
            stage_train, stage_val = train_x, val_x
            for parameter in _last_block(model, name).parameters():
                parameter.requires_grad = True
        optimizer = torch.optim.AdamW(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            lr=float(settings[lr_key]), weight_decay=float(settings["weight_decay"])
        )
        stage_best, stale, stage_history = float("inf"), 0, []
        stage_path = output / f"{stage}_best.pt"
        for epoch in range(1, int(settings[epochs_key]) + 1):
            model.eval()
            _head(model, name).train()
            if not cached:
                _last_block(model, name).train()
            loss_sum = 0.0
            correct = 0
            for indices in _batches(len(train_y), batch_size, generator):
                optimizer.zero_grad()
                logits = (_head(model, name)(stage_train[indices]) if cached else model(stage_train[indices]))
                loss = train_criterion(logits, train_y[indices])
                loss.backward()
                optimizer.step()
                loss_sum += float(loss.detach()) * len(indices)
                correct += int((logits.detach().argmax(dim=1) == train_y[indices]).sum())
            val_loss, metrics = _evaluate(model, stage_val, val_y, batch_size, val_criterion, name, cached)
            entry = {"stage": stage, "epoch": epoch, "train_loss": loss_sum / len(train_y),
                     "train_accuracy": correct / len(train_y),
                     "validation_loss": val_loss, "validation_metrics": metrics}
            history.append(entry)
            stage_history.append(entry)
            print(f"{name} {stage} epoch {epoch}: val_loss={val_loss:.5f} "
                  f"val_f1={metrics['f1']:.4f}", flush=True)
            if val_loss < stage_best:
                stage_best, stale = val_loss, 0
                metadata = {
                    "model_name": name, "model_version": "phase2", "experiment_id": f"{run_id}_{name}_{stage}",
                    "split_id": split_id, "random_seed": seed, "pretrained_weights": settings["weights"],
                    "stage": stage, "best_epoch": epoch, "validation_loss": val_loss,
                    "validation_metrics": metrics, "class_weights": weights.tolist(),
                    "learning_rate": settings[lr_key], "weight_decay": settings["weight_decay"],
                    "optimizer": "AdamW", "batch_size": batch_size, "device": "cpu",
                    "augmentation": False, "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                    "total_parameters": sum(p.numel() for p in model.parameters()),
                    "test_metrics": None, "disclaimer": config["project"]["disclaimer"],
                }
                checkpoint_config = deepcopy(config)
                checkpoint_config["inference"]["model_path"] = str(stage_path)
                torch.save({"model_state_dict": model.state_dict(), "config": checkpoint_config,
                            "metadata": metadata, "history": history}, stage_path)
                if val_loss < best_loss:
                    best_loss = val_loss
                    selected = {"checkpoint": str(stage_path), "stage": stage, "epoch": epoch,
                                "validation_loss": val_loss, "validation_metrics": metrics}
            else:
                stale += 1
                if stale >= int(settings["early_stopping_patience"]):
                    break
        stages[stage] = {"best_validation_loss": stage_best, "epochs": len(stage_history),
                         "checkpoint": str(stage_path), "duration_seconds": time.perf_counter() - start}
        # Fine-tune from the best feature-extraction checkpoint.
        if cached:
            checkpoint = torch.load(stage_path, map_location="cpu", weights_only=False)
            model.load_state_dict(checkpoint["model_state_dict"])
        (output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    result = {"experiment_id": f"{run_id}_{name}", "model": name, "split_id": split_id,
              "seed": seed, "weights": settings["weights"], "settings": settings,
              "stages": stages, "selected": selected, "test_metrics": None,
              "duration_seconds": time.perf_counter() - overall_start,
              "completed_at": datetime.now(timezone.utc).isoformat(),
              "selection": "Lowest unweighted validation cross-entropy across both stages"}
    (output / "experiment.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/transfer_phase2.yaml")
    parser.add_argument("--model", choices=("resnet18", "efficientnet_b0"))
    parser.add_argument("--output-root")
    parser.add_argument("--run-id")
    args = parser.parse_args()
    settings = yaml.safe_load(resolve_path(args.config).read_text(encoding="utf-8"))
    if args.output_root:
        settings["output_root"] = args.output_root
    if args.run_id:
        settings["run_id"] = args.run_id
    base = load_config(resolve_path(settings["base_config"]))
    split_dir = resolve_path("data/splits")
    summary = json.loads((split_dir / "split_report.json").read_text(encoding="utf-8"))
    # Test rows are checked for source consistency and are never loaded as images here.
    splits = {name: load_split_csv(split_dir / f"{name}.csv") for name in ("train", "validation", "test")}
    validate_split_source(base, splits)
    torch.set_num_threads(int(settings["threads"]))
    names = [args.model] if args.model else settings["models"]
    for name in names:
        output = resolve_path(settings.get("output_root", "models/phase2")) / name
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(f"Refusing to overwrite an existing experiment: {output}")
    config = transfer_config(base, settings, names[0])
    train_data = _load_images(splits["train"], config)
    validation_data = _load_images(splits["validation"], config)
    for name in names:
        train_transfer(name, transfer_config(base, settings, name), settings, train_data, validation_data,
                       summary["split_id"], resolve_path(settings.get("output_root", "models/phase2")) / name)


if __name__ == "__main__":
    main()
