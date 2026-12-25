"""Five-fold participant-level CV on OpenNeuro ds005892 anatomical T1 MRI.

No 2D slice from a participant crosses an outer fold. Model selection occurs
inside each outer training fold; only the resulting checkpoint is evaluated on
that fold's unseen participants. This is exploratory research, not diagnosis.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, os, random, sys, time
from pathlib import Path
import nibabel as nib
import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.evaluation.metrics import classification_metrics
from src.models.cnn import build_model
from src.training import four_model_subject_comparison_taowu as base

DEFAULT_DATA = Path(r"C:\Users\madhi\AppData\Local\Temp\parkinsons_ds005892")
DEFAULT_OUT = ROOT / "artifacts/model_evaluation/openneuro_ds005892_cv"
MODELS = ["custom_cnn", "hybrid_cnn_transformer", "resnet18", "efficientnet_b0"]

def load_rows(data_dir: Path, size: int = 128) -> list[dict]:
    table = data_dir / "participants.tsv"
    rows = []
    with table.open(encoding="utf-8", newline="") as f:
        participants = list(csv.DictReader(f, delimiter="\t"))
    for item in participants:
        sid, group = item["participant_id"], item["group"]
        if group == "Control": label = 0
        elif group in {"PD-NC", "PD-MCI"}: label = 1
        else: raise ValueError(f"Unexpected group {group!r} for {sid}")
        path = data_dir / sid / "anat" / f"{sid}_T1w.nii.gz"
        if not path.is_file(): raise FileNotFoundError(path)
        volume = np.asarray(nib.as_closest_canonical(nib.load(str(path))).get_fdata(dtype=np.float32))
        if volume.ndim != 3 or not np.isfinite(volume).all(): raise ValueError(f"Invalid T1 volume: {sid} {volume.shape}")
        positive = volume[volume > 0]
        if positive.size < 1000: raise ValueError(f"T1 has too few positive voxels: {sid}")
        low, high = np.percentile(positive, [1.0, 99.5])
        norm = np.clip((volume - low) / max(float(high-low), 1e-6), 0, 1)
        zdim = norm.shape[2]
        # Five predeclared, evenly spaced central axial slices per person.
        z_indices = np.rint(np.linspace(zdim * 0.32, zdim * 0.68, 5)).astype(int)
        slices = []
        for zi in z_indices:
            plane = norm[:, :, int(zi)]
            # Remove only large empty margins, retaining the full brain.
            mask = plane > 0.025
            ys, xs = np.where(mask)
            if len(xs) > 100:
                x0, x1 = max(0, xs.min()-8), min(plane.shape[1], xs.max()+9)
                y0, y1 = max(0, ys.min()-8), min(plane.shape[0], ys.max()+9)
                plane = plane[y0:y1, x0:x1]
            pil = Image.fromarray(np.uint8(np.clip(plane, 0, 1) * 255), mode="L")
            pil = pil.resize((size, size), Image.Resampling.BILINEAR)
            slices.append(np.asarray(pil, dtype=np.uint8))
        image_tensor = torch.from_numpy(np.stack(slices).copy()).float().div_(255).unsqueeze(1)
        rows.append({"source": "OpenNeuro ds005892", "subject": sid, "group": group,
                     "label": label, "split": "", "images": image_tensor})
    return rows

def run(data_dir: Path, out_dir: Path, seed: int = 2026) -> dict:
    out_dir.mkdir(parents=True, exist_ok=False)
    checkpoint_root = Path(os.environ.get("OPENNEURO_CHECKPOINT_DIR", str(Path.home() / ".cache/parkinsons_openneuro_cv")))
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    rows = load_rows(data_dir)
    y = np.asarray([r["label"] for r in rows], dtype=np.int64)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    settings = base.read_settings()
    settings.update(seed=seed, threads=2, epochs=14, head_epochs=8, fine_tune_epochs=5,
                    patience=3, subject_batch_size=4, threshold=0.5)
    torch.set_num_threads(2)
    manifest = [{"subject": r["subject"], "group": r["group"], "label": r["label"]} for r in rows]
    manifest_hash = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    all_records = {name: [] for name in MODELS}
    fold_notes = []
    start_all = time.perf_counter()
    for fold, (trainval_ids, test_ids) in enumerate(splitter.split(np.zeros(len(y)), y), start=1):
        inner = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=seed + fold)
        inner_train_rel, val_rel = next(inner.split(np.zeros(len(trainval_ids)), y[trainval_ids]))
        inner_train = set(trainval_ids[inner_train_rel].tolist())
        val_ids = set(trainval_ids[val_rel].tolist())
        test_set = set(test_ids.tolist())
        for i, row in enumerate(rows):
            row["split"] = "train" if i in inner_train else "validation" if i in val_ids else "test"
        fold_notes.append({"fold": fold, "train_subjects": len(inner_train), "validation_subjects": len(val_ids),
                           "test_subjects": len(test_set), "train_labels": [int(y[i]) for i in sorted(inner_train)],
                           "validation_labels": [int(y[i]) for i in sorted(val_ids)],
                           "test_subjects_ids": [rows[i]["subject"] for i in sorted(test_set)]})
        base.MODELS = checkpoint_root / f"fold_{fold}"
        base.MODELS.mkdir(parents=True, exist_ok=True)
        print(f"\nOuter fold {fold}/5: train={len(inner_train)} validation={len(val_ids)} held_out={len(test_set)}", flush=True)
        for model_name in MODELS:
            settings["seed"] = seed + fold * 31
            result = base.fit_one(model_name, settings, rows, manifest_hash)
            checkpoint = Path(result["checkpoint"])
            bundle = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model = build_model(bundle["config"], initialize_pretrained=False)
            model.load_state_dict(bundle["model_state_dict"])
            test_rows = [rows[i] for i in sorted(test_set)]
            labels, scores, loss = base.evaluate(model, test_rows, model_name, int(settings["subject_batch_size"]))
            for row, label, score in zip(test_rows, labels, scores):
                all_records[model_name].append({"fold": fold, "subject": row["subject"], "group": row["group"],
                                                "label": int(label), "probability_parkinson": float(score),
                                                "predicted_label": int(score >= 0.5)})
            print(f"OUTER {model_name}: fold={fold} acc={np.mean((scores>=0.5)==labels):.3f} loss={loss:.4f}", flush=True)
    summary = {"dataset": "OpenNeuro ds005892 v1.0.0; T1-weighted anatomical MRI; binary Control vs PD-NC/PD-MCI",
               "participants": len(rows), "controls": int(np.sum(y == 0)), "parkinson": int(np.sum(y == 1)),
               "unit_of_split": "participant", "outer_folds": 5, "inner_validation": "stratified 20% of each outer-training fold",
               "fixed_threshold": 0.5, "seed": seed, "manifest_sha256": manifest_hash,
               "test_scoring": "Each participant has exactly one out-of-fold prediction; no outer test fold is used for checkpoint selection.",
               "folds": fold_notes, "elapsed_seconds": time.perf_counter() - start_all, "models": {}}
    for model_name, records in all_records.items():
        records.sort(key=lambda r: r["subject"])
        labels = np.asarray([r["label"] for r in records], dtype=int)
        scores = np.asarray([r["probability_parkinson"] for r in records], dtype=float)
        metrics = classification_metrics(labels, scores)
        metrics["balanced_accuracy"] = (metrics["sensitivity"] + metrics["specificity"]) / 2
        metrics["cross_entropy"] = float(-np.mean(labels*np.log(np.clip(scores,1e-7,1))+(1-labels)*np.log(np.clip(1-scores,1e-7,1))))
        metrics["accuracy_bootstrap_95_ci"] = base.bootstrap_ci(labels, scores, "accuracy", seed=seed, reps=2000)
        metrics["roc_auc_bootstrap_95_ci"] = base.bootstrap_ci(labels, scores, "roc_auc", seed=seed + 1, reps=2000)
        metrics["accuracy_by_outer_fold"] = {
            str(fold): float(np.mean([r["predicted_label"] == r["label"] for r in records if r["fold"] == fold]))
            for fold in sorted({r["fold"] for r in records})
        }
        summary["models"][model_name] = {"metrics": metrics, "predictions": records}
        with (out_dir / f"{model_name}_oof_predictions.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    (out_dir / "cross_validation_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    make_plots(summary, out_dir)
    write_report(summary, out_dir)
    return summary

def make_plots(summary: dict, out_dir: Path) -> None:
    import matplotlib.pyplot as plt
    names = list(summary["models"])
    labels = ["Accuracy", "Precision", "Sensitivity", "Specificity", "F1", "ROC-AUC"]
    keys = ["accuracy", "precision", "sensitivity", "specificity", "f1", "roc_auc"]
    fig, ax = plt.subplots(figsize=(10, 5)); x = np.arange(len(keys)); width = 0.19
    for i, name in enumerate(names):
        vals = [summary["models"][name]["metrics"].get(k, 0) or 0 for k in keys]
        ax.bar(x + (i-1.5)*width, vals, width, label=name)
    ax.set_xticks(x, labels); ax.set_ylim(0, 1); ax.set_ylabel("Out-of-fold participant score"); ax.legend(fontsize=8)
    ax.set_title("OpenNeuro ds005892 · five-fold participant-level CV")
    fig.tight_layout(); fig.savefig(out_dir / "model_metric_comparison.png", dpi=160); plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(8, 8))
    for ax, name in zip(axes.ravel(), names):
        cm = np.asarray(summary["models"][name]["metrics"]["confusion_matrix"])
        ax.imshow(cm, cmap="Blues"); ax.set_title(name); ax.set_xticks([0,1], ["Control", "PD"]); ax.set_yticks([0,1], ["Control", "PD"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        for a in range(2):
            for b in range(2): ax.text(b, a, str(int(cm[a,b])), ha="center", va="center")
    fig.tight_layout(); fig.savefig(out_dir / "confusion_matrices.png", dpi=160); plt.close(fig)
    from sklearn.metrics import roc_curve, precision_recall_curve, average_precision_score
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name, record in summary["models"].items():
        ys = np.asarray([r["label"] for r in record["predictions"]], dtype=int)
        ps = np.asarray([r["probability_parkinson"] for r in record["predictions"]], dtype=float)
        fpr, tpr, _ = roc_curve(ys, ps)
        precision, recall, _ = precision_recall_curve(ys, ps)
        axes[0].plot(fpr, tpr, label=f"{name} AUC={record['metrics']['roc_auc']:.3f}")
        axes[1].plot(recall, precision, label=f"{name} AP={average_precision_score(ys, ps):.3f}")
    axes[0].plot([0, 1], [0, 1], "--", color="gray")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="Out-of-fold ROC")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Out-of-fold precision–recall")
    axes[0].legend(fontsize=7); axes[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out_dir / "roc_pr_comparison.png", dpi=160); plt.close(fig)

def write_report(summary: dict, out_dir: Path) -> None:
    lines = ["# OpenNeuro ds005892 training and evaluation", "",
             "Five-fold participant-level cross-validation on T1-weighted MRI. PD-NC and PD-MCI are combined as Parkinson; Control is the negative class.",
             "Each participant receives one out-of-fold prediction. A stratified inner validation partition selects the checkpoint within each outer fold. Threshold is fixed at 0.50.",
             "This is a small single-site cohort and remains exploratory. The result is not clinical validation.", "",
             f"Participants: {summary['participants']} ({summary['controls']} controls, {summary['parkinson']} Parkinson).", "",
             "| Model | Accuracy (95% participant bootstrap CI) | Precision | Sensitivity | Specificity | F1 | ROC-AUC |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name, record in summary["models"].items():
        m = record["metrics"]
        ci = m.get("accuracy_bootstrap_95_ci", [None, None])
        accuracy_text = f"{m['accuracy']:.1%} ({ci[0]:.1%}–{ci[1]:.1%})" if ci[0] is not None else f"{m['accuracy']:.1%}"
        lines.append(f"| {name} | {accuracy_text} | {m['precision']:.1%} | {m['sensitivity']:.1%} | {m['specificity']:.1%} | {m['f1']:.1%} | {m['roc_auc']:.3f} |")
    lines += ["", "Dataset: [OpenNeuro ds005892](https://openneuro.org/datasets/ds005892/versions/1.0.0); participant-level diagnostic groups and T1 scans.",
              "Raw scans are local only and were not added to Git."]
    (out_dir / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    run(args.data, args.output, args.seed)

if __name__ == "__main__": main()
