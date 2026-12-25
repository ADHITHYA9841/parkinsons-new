"""Fine-tune selected transfer checkpoints using training and validation data only."""

from __future__ import annotations

import argparse
import json
import random
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from src.data.dataset import file_sha256
from src.data.split import load_split_csv, validate_split_source
from src.models.cnn import build_model
from src.training.transfer import _batches, _evaluate, _head, _load_images
from src.utils.config import load_config, resolve_path


def augment_batch(images: torch.Tensor, rng: random.Random, degrees: float, translation: float) -> torch.Tensor:
    """Apply mild affine transforms with ImageNet-normalized black padding."""
    angles = torch.tensor([rng.uniform(-degrees, degrees) for _ in images]) * (np.pi / 180)
    theta = torch.zeros(len(images), 2, 3)
    theta[:, 0, 0], theta[:, 0, 1] = angles.cos(), -angles.sin()
    theta[:, 1, 0], theta[:, 1, 1] = angles.sin(), angles.cos()
    for i in range(len(images)):
        theta[i, 0, 2] = rng.uniform(-2 * translation, 2 * translation)
        theta[i, 1, 2] = rng.uniform(-2 * translation, 2 * translation)
    black = torch.tensor([-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225]).view(1, 3, 1, 1)
    grid = F.affine_grid(theta, images.shape, align_corners=False)
    return F.grid_sample(images - black, grid, mode="bilinear", padding_mode="zeros", align_corners=False) + black


def _blocks(model, name, count=None):
    blocks = [model.layer3, model.layer4] if name == "resnet18" else list(model.features.children())[-3:]
    return blocks if count is None else blocks[-int(count):]


def mixup_batch(images, labels, alpha, rng, generator):
    """Mix training examples and return the paired labels and loss weight."""
    if alpha <= 0:
        return images, labels, 1.0
    weight = rng.betavariate(alpha, alpha)
    permutation = torch.randperm(len(labels), generator=generator)
    return weight * images + (1 - weight) * images[permutation], labels[permutation], weight


def _score(loss, metrics):
    return ((metrics["sensitivity"] + metrics["specificity"]) / 2, -loss)


def refine(name, selected, settings, train_data, val_data, split_id, output):
    seed = int(settings["random_seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    generator = torch.Generator().manual_seed(seed)
    if file_sha256(Path(selected["checkpoint"])) != selected["sha256"]:
        raise ValueError(f"Source checkpoint changed for {name}.")
    checkpoint = torch.load(selected["checkpoint"], map_location="cpu", weights_only=False)
    config = deepcopy(checkpoint["config"])
    model = build_model(config, initialize_pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    train_x, train_y = train_data
    val_x, val_y = val_data
    val_criterion = torch.nn.CrossEntropyLoss()
    batch_size = int(settings["batch_size"])
    baseline_loss, baseline_metrics = _evaluate(model, val_x, val_y, batch_size, val_criterion, name)
    for parameter in model.parameters():
        parameter.requires_grad = False
    blocks = _blocks(model, name, settings.get("unfrozen_blocks"))
    for module in [*blocks, _head(model, name)]:
        for parameter in module.parameters():
            parameter.requires_grad = True
    backbone_params = [p for block in blocks for p in block.parameters()]
    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": float(settings["backbone_learning_rate"])},
        {"params": _head(model, name).parameters(), "lr": float(settings["head_learning_rate"])},
    ], weight_decay=float(settings["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=int(settings["epochs"]), eta_min=float(settings["backbone_learning_rate"]) * 0.1
    )
    counts = torch.bincount(train_y, minlength=2).float()
    weights = (len(train_y) / (2 * counts)).sqrt()
    criterion = torch.nn.CrossEntropyLoss(weight=weights, label_smoothing=float(settings["label_smoothing"]))
    output.mkdir(parents=True, exist_ok=False)
    best_score, stale, history = None, 0, []
    start = time.perf_counter()
    best_path = output / "fine_tuned_best.pt"
    for epoch in range(1, int(settings["epochs"]) + 1):
        model.eval()
        for module in [*blocks, _head(model, name)]:
            module.train()
        total_loss, correct = 0.0, 0
        for indices in _batches(len(train_y), batch_size, generator):
            images = augment_batch(train_x[indices], rng, float(settings["rotation_degrees"]),
                                   float(settings["translation_fraction"]))
            labels = train_y[indices]
            images, paired_labels, mix_weight = mixup_batch(
                images, labels, float(settings.get("mixup_alpha", 0)), rng, generator
            )
            optimizer.zero_grad()
            logits = model(images)
            loss = mix_weight * criterion(logits, labels) + (1 - mix_weight) * criterion(logits, paired_labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            total_loss += float(loss.detach()) * len(indices)
            predictions = logits.detach().argmax(1)
            correct += mix_weight * int((predictions == labels).sum())
            correct += (1 - mix_weight) * int((predictions == paired_labels).sum())
        val_loss, metrics = _evaluate(model, val_x, val_y, batch_size, val_criterion, name)
        score = _score(val_loss, metrics)
        entry = {"epoch": epoch, "train_loss": total_loss / len(train_y), "train_accuracy": correct / len(train_y),
                 "validation_loss": val_loss, "validation_metrics": metrics, "balanced_accuracy": score[0],
                 "learning_rates": [group["lr"] for group in optimizer.param_groups]}
        history.append(entry)
        print(f"{name} epoch {epoch}: balanced_accuracy={score[0]:.4f} "
              f"val_loss={val_loss:.4f} f1={metrics['f1']:.4f}", flush=True)
        if best_score is None or score > best_score:
            best_score, stale = score, 0
            saved_config = deepcopy(config)
            saved_config["inference"]["model_path"] = str(best_path)
            run_id = settings.get("run_id", "transfer_refinement")
            metadata = {"model_name": name, "model_version": run_id,
                        "experiment_id": f"{run_id}_{name}", "split_id": split_id,
                        "random_seed": seed, "best_epoch": epoch, "validation_metrics": metrics,
                        "validation_loss": val_loss, "balanced_accuracy": score[0],
                        "source_checkpoint": selected["checkpoint"], "settings": settings,
                        "pretrained_weights": checkpoint["metadata"].get("pretrained_weights"),
                        "test_metrics": None}
            torch.save({"model_state_dict": model.state_dict(), "config": saved_config,
                        "metadata": metadata, "history": history}, best_path)
        else:
            stale += 1
        scheduler.step()
        (output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if stale >= int(settings["patience"]):
            break
    baseline_score = _score(baseline_loss, baseline_metrics)
    best_epoch = max(history, key=lambda row: _score(row["validation_loss"], row["validation_metrics"]))
    improved = best_score > baseline_score
    result = {"experiment_id": f"{settings.get('run_id', 'transfer_refinement')}_{name}",
              "model": name, "split_id": split_id, "settings": settings, "seed": seed,
              "source_checkpoint": selected["checkpoint"], "source_validation_loss": baseline_loss,
              "source_validation_metrics": baseline_metrics, "best_fine_tuned_epoch": best_epoch,
              "fine_tuned_checkpoint": str(best_path), "selected_checkpoint": str(best_path) if improved else selected["checkpoint"],
              "selected_stage": "refined" if improved else "source",
              "selection_metric": "Balanced accuracy, with validation cross-entropy as tie breaker",
              "epochs_completed": len(history), "duration_seconds": time.perf_counter() - start,
              "completed_at": datetime.now(timezone.utc).isoformat(), "test_metrics": None}
    (output / "experiment.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/transfer_refinement.yaml")
    args = parser.parse_args()
    settings = yaml.safe_load(resolve_path(args.config).read_text(encoding="utf-8"))
    selection = json.loads(resolve_path(settings["selection_path"]).read_text(encoding="utf-8"))
    split = json.loads(resolve_path("data/splits/split_report.json").read_text(encoding="utf-8"))
    if selection["split_id"] != split["split_id"]:
        raise ValueError("Source checkpoints and current split differ.")
    rows = {name: load_split_csv(f"data/splits/{name}.csv") for name in ("train", "validation")}
    base = load_config()
    validate_split_source(base, rows)
    for partition in rows.values():
        for row in partition:
            if file_sha256(Path(row["path"])) != row["sha256"]:
                raise ValueError(f"Image changed since splitting: {row['path']}")
    torch.set_num_threads(int(settings["threads"]))
    output = resolve_path(settings["output_root"])
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing refinement: {output}")
    selected = {name: {**entry["selected"], "sha256": entry["checkpoint_sha256"]}
                for name, entry in selection["models"].items()}
    first = next(iter(selected.values()))
    checkpoint = torch.load(first["checkpoint"], map_location="cpu", weights_only=False)
    train_data = _load_images(rows["train"], checkpoint["config"])
    val_data = _load_images(rows["validation"], checkpoint["config"])
    for name, entry in selected.items():
        refine(name, entry, settings, train_data, val_data, split["split_id"], output / name)


if __name__ == "__main__":
    main()
