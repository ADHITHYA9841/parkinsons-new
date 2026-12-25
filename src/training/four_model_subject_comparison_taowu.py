"""Compare CustomCNN, CNN–Transformer, ResNet18 and EfficientNet-B0 by subject."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.data.dataset import file_sha256
from src.evaluation.metrics import classification_metrics
from src.explainability.gradcam import heatmap_to_image, make_gradcam_heatmap, overlay_heatmap
from src.explainability.transformer_attention import transformer_attention_for_tensor
from src.models.cnn import build_model, count_parameters
from src.utils.config import resolve_path

DATA = ROOT / "data/external/taowu_pd_mri"
RUN_ID = "taowu_external_v1"
OUT = ROOT / f"reports/evaluation/four_model_subject_comparison_{RUN_ID}"
MODELS = ROOT / f"models/four_model_subject_comparison_{RUN_ID}"
CONFIG_PATH = ROOT / "configs/four_model_subject_comparison_taowu.yaml"


def read_settings():
    import yaml
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def load_subjects():
    manifest_path = DATA / "split_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    subjects = []
    for row in manifest["subjects"]:
        path = Path(row["path"])
        if not path.is_absolute():
            path = ROOT / path
        if file_sha256(path) != row["sha256"]:
            raise ValueError(f"Prepared subject hash mismatch: {path}")
        with np.load(path) as archive:
            image = archive["images"].copy()
        if image.ndim != 3 or image.shape[0] != 5:
            raise ValueError(f"Expected five slices per subject: {path}")
        subjects.append({**row, "images": torch.from_numpy(image).float().div_(255).unsqueeze(1)})
    return manifest, subjects, file_sha256(manifest_path)


def dataset_audit(subjects):
    """Verify subject grouping and screen sampled slices for cross-subject near duplicates."""
    split_subjects = defaultdict(set)
    counts = defaultdict(Counter)
    flat = []
    for row in subjects:
        key = f"{row['source']}:{row['subject']}"
        if key in split_subjects[row["split"]]:
            raise ValueError(f"Duplicate subject row in split {row['split']}: {key}")
        split_subjects[row["split"]].add(key)
        counts[row["split"]][(row["source"], row["label"])] += 1
        for index, image in enumerate(row["images"]):
            flat.append((row["source"], row["subject"], row["label"], row["split"], index, image[0].numpy()))
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        overlap = split_subjects[a] & split_subjects[b]
        if overlap:
            raise ValueError(f"Subject overlap between {a} and {b}: {sorted(overlap)}")

    # Exact pixel-byte duplicates and heuristic perceptual similarity on 32x32 thumbnails.
    exact = defaultdict(list)
    thumbs = []
    for index, (source, subject, label, split, slice_index, image) in enumerate(flat):
        exact[hashlib.sha256(image.tobytes()).hexdigest()].append(index)
        resized = torch.from_numpy(image).view(1, 1, *image.shape)
        thumb = F.interpolate(resized, size=(32, 32), mode="bilinear", align_corners=False)[0, 0].numpy().astype(np.float32)
        thumbs.append(thumb)
    exact_pairs = []
    for ids in exact.values():
        if len(ids) > 1:
            exact_pairs.extend((ids[0], other) for other in ids[1:])
    matrix = np.stack(thumbs).reshape(len(thumbs), -1)
    centered = matrix - matrix.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(centered, axis=1)
    normalized = centered / np.maximum(norm[:, None], 1e-12)
    correlation = normalized @ normalized.T
    near_pairs, cross_subject_near, cross_split_near = [], 0, 0
    for i in range(len(flat)):
        for j in range(i + 1, len(flat)):
            if correlation[i, j] < 0.99:
                continue
            left, right = flat[i], flat[j]
            if left[1] == right[1] and left[0] == right[0]:
                continue
            cross_subject_near += 1
            if left[3] != right[3]:
                cross_split_near += 1
            if len(near_pairs) < 250:
                near_pairs.append({"left": f"{left[0]}:{left[1]}:slice{left[4]}", "right": f"{right[0]}:{right[1]}:slice{right[4]}",
                                   "left_split": left[3], "right_split": right[3], "thumbnail_correlation": float(correlation[i, j])})
    return {
        "unit": "subject; each subject has five sampled slices",
        "subject_counts_by_split_source_label": {split: {f"{source}_label{label}": n for (source, label), n in sorted(counter.items())}
                                                  for split, counter in counts.items()},
        "subject_overlap_checks": {"train_validation": 0, "train_test": 0, "validation_test": 0},
        "sampled_slice_count": len(flat), "exact_duplicate_slice_groups": sum(len(v) > 1 for v in exact.values()),
        "exact_duplicate_slice_pairs": len(exact_pairs), "cross_subject_near_duplicate_pairs_corr_ge_0_99": cross_subject_near,
        "cross_split_near_duplicate_pairs_corr_ge_0_99": cross_split_near,
        "near_duplicate_method": "32x32 grayscale thumbnail Pearson correlation >= 0.99; candidates require manual review",
        "near_duplicate_examples": near_pairs,
    }


def model_config(name, settings):
    common = {"model": {"name": name, "num_classes": 2, "dropout": float(settings.get("dropout", 0.45))},
              "preprocessing": {"image_size": [settings["image_size"], settings["image_size"]], "grayscale": True, "normalize": "minmax", "input_normalization": "symmetric"}}
    if name == "custom_cnn":
        common["model"].update(input_channels=1, architecture={"conv_channels": [32, 64, 128], "dense_units": 128, "pooling": "adaptive"})
    elif name == "hybrid_cnn_transformer":
        common["model"].update(input_channels=1, hybrid={"conv_channels": [16, 32, 64], "embed_dim": 64, "depth": 2, "num_heads": 4, "mlp_ratio": 2.0})
    else:
        common["model"].update(input_channels=3, transfer_learning={"pretrained": True, "weights": settings["weights"], "freeze_backbone": False})
        common["preprocessing"].update(grayscale=False, normalize="imagenet", input_normalization="imagenet")
    common["inference"] = {"threshold": float(settings["threshold"]), "uncertainty_margin": 0.1}
    return common


def tensors(rows, name):
    images = torch.stack([row["images"] for row in rows])
    labels = torch.tensor([row["label"] for row in rows], dtype=torch.long)
    if name in {"resnet18", "efficientnet_b0"}:
        images = images.expand(-1, -1, 3, -1, -1).contiguous()
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)
        images = (images - mean) / std
    else:
        images = (images - 0.5) / 0.5
    return images, labels


def augment(images, rng, degrees, translation):
    angles = torch.tensor([rng.uniform(-degrees, degrees) for _ in images]) * (np.pi / 180)
    theta = torch.zeros(len(images), 2, 3)
    theta[:, 0, 0], theta[:, 0, 1] = angles.cos(), -angles.sin()
    theta[:, 1, 0], theta[:, 1, 1] = angles.sin(), angles.cos()
    for i in range(len(images)):
        theta[i, 0, 2] = rng.uniform(-2 * translation, 2 * translation)
        theta[i, 1, 2] = rng.uniform(-2 * translation, 2 * translation)
    pad = 0.0 if images.shape[1] == 1 else torch.tensor([-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225]).view(1, 3, 1, 1)
    shift = images - pad
    grid = F.affine_grid(theta, images.shape, align_corners=False)
    return F.grid_sample(shift, grid, mode="bilinear", padding_mode="zeros", align_corners=False) + pad


def aggregate(model, x, name, cached_features=None):
    batch, slices = x.shape[:2]
    if cached_features is not None:
        logits = cached_features
    else:
        logits = model(x.flatten(0, 1))
    return logits.reshape(batch, slices, 2).mean(dim=1)


def get_head(model, name):
    return model.fc if name == "resnet18" else model.classifier


def get_features(model, name, x):
    if name == "resnet18":
        x = model.maxpool(model.relu(model.bn1(model.conv1(x))))
        x = model.layer4(model.layer3(model.layer2(model.layer1(x))))
        return model.avgpool(x).flatten(1)
    return model.avgpool(model.features(x)).flatten(1)


def evaluate(model, rows, name, batch_size, cached=False):
    model.eval(); all_labels=[]; all_scores=[]; losses=[]
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            part = rows[start:start+batch_size]
            x, y = tensors(part, name)
            x = x.flatten(0,1)
            if cached:
                logits = model(x).reshape(len(part), 5, 2).mean(1)
            else:
                logits = model(x).reshape(len(part), 5, 2).mean(1)
            losses.append(float(F.cross_entropy(logits, y)))
            all_labels.extend(y.tolist()); all_scores.extend(logits.softmax(1)[:,1].tolist())
    return np.asarray(all_labels), np.asarray(all_scores), float(np.mean(losses))


def model_selection_score(metrics, loss):
    return (metrics["balanced_accuracy"], metrics["roc_auc"] or 0.0, -loss)


def complete_metrics(labels, scores, threshold=0.5):
    metrics = classification_metrics(labels, scores, threshold=threshold)
    metrics["balanced_accuracy"] = (metrics["sensitivity"] + metrics["specificity"]) / 2
    return metrics


def fit_one(name, settings, rows, manifest_hash):
    seed = int(settings["seed"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    rng = random.Random(seed)
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "validation"]
    config = model_config(name, settings)
    model = build_model(config)
    output = MODELS / name
    output.mkdir(parents=True, exist_ok=False)
    total_start = time.perf_counter()
    history=[]; best_score=None; best_entry=None; best_path=output/"selected.pt"
    train_counts = torch.bincount(torch.tensor([r["label"] for r in train]), minlength=2).float()
    class_weights = len(train) / (2 * train_counts)
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
    batch_size = int(settings["subject_batch_size"])

    if name in {"custom_cnn", "hybrid_cnn_transformer"}:
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(settings["custom_learning_rate"]), weight_decay=float(settings["weight_decay"]))
        for epoch in range(1, int(settings["epochs"])+1):
            model.train(); order=np.random.permutation(len(train)); loss_sum=0.0; seen=0
            for start in range(0,len(order),batch_size):
                part=[train[i] for i in order[start:start+batch_size]]
                x,y=tensors(part,name); x=x.flatten(0,1); x=augment(x,rng,settings["rotation_degrees"],settings["translation_fraction"])
                y=y
                logits=model(x).reshape(len(part),5,2).mean(1)
                target=torch.tensor([r["label"] for r in part],dtype=torch.long)
                loss=criterion(logits,target); optimizer.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),2.0); optimizer.step()
                loss_sum+=float(loss.detach())*len(part); seen+=len(part)
            labels,scores,val_loss=evaluate(model,val,name,batch_size)
            metrics=complete_metrics(labels,scores)
            entry={"epoch":epoch,"stage":"full_model","train_loss":loss_sum/seen,"validation_loss":val_loss,"validation_metrics":metrics}
            history.append(entry); print(f"{name} epoch={epoch} val_balanced_accuracy={metrics['balanced_accuracy']:.3f} val_auc={metrics['roc_auc']:.3f}",flush=True)
            rank=model_selection_score(metrics,val_loss)
            if best_score is None or rank>best_score:
                best_score=rank; best_entry=entry
                torch.save({"model_state_dict":model.state_dict(),"config":config,"model_name":name,"manifest_sha256":manifest_hash,"selection":entry},best_path)
        model.load_state_dict(torch.load(best_path,map_location="cpu",weights_only=True)["model_state_dict"])
    else:
        # Stage 1: classifier-only training on cached pretrained features.
        for p in model.parameters(): p.requires_grad=False
        head=get_head(model,name)
        for p in head.parameters(): p.requires_grad=True
        model.eval()
        train_x,train_y=tensors(train,name); val_x,val_y=tensors(val,name)
        with torch.no_grad():
            def cache(x):
                parts=[]
                for start in range(0,len(x),batch_size):
                    ix=x[start:start+batch_size].flatten(0,1)
                    parts.append(get_features(model,name,ix).reshape(len(x[start:start+batch_size]),5,-1))
                return torch.cat(parts)
            cached_train=cache(train_x); cached_val=cache(val_x)
        head_opt=torch.optim.AdamW(head.parameters(),lr=float(settings["head_learning_rate"]),weight_decay=float(settings["weight_decay"]))
        for epoch in range(1,int(settings["head_epochs"])+1):
            model.eval(); head.train(); order=np.random.permutation(len(train)); loss_sum=0.0; seen=0
            for start in range(0,len(order),batch_size):
                ids=order[start:start+batch_size]; z=cached_train[ids]; target=train_y[ids]
                logits=head(z.flatten(0,1)).reshape(len(ids),5,2).mean(1)
                loss=criterion(logits,target); head_opt.zero_grad(set_to_none=True);loss.backward();head_opt.step();loss_sum+=float(loss.detach())*len(ids);seen+=len(ids)
            # Validation must use inference mode for the classifier too; otherwise
            # dropout remains active after model.eval() and checkpoint ranking is noisy.
            head.eval()
            with torch.no_grad():
                logits=head(cached_val.flatten(0,1)).reshape(len(val),5,2).mean(1)
                scores=logits.softmax(1)[:,1].numpy(); labels=val_y.numpy(); val_loss=float(F.cross_entropy(logits,val_y))
            metrics=complete_metrics(labels,scores);entry={"epoch":epoch,"stage":"head","train_loss":loss_sum/seen,"validation_loss":val_loss,"validation_metrics":metrics};history.append(entry)
            print(f"{name} head epoch={epoch} val_balanced_accuracy={metrics['balanced_accuracy']:.3f} val_auc={metrics['roc_auc']:.3f}",flush=True)
            rank=model_selection_score(metrics,val_loss)
            if best_score is None or rank>best_score:
                best_score=rank;best_entry=entry;torch.save({"model_state_dict":model.state_dict(),"config":config,"model_name":name,"manifest_sha256":manifest_hash,"selection":entry},best_path)
        # Resume fine-tuning from the best head checkpoint, unfreezing only final blocks.
        model.load_state_dict(torch.load(best_path,map_location="cpu",weights_only=True)["model_state_dict"])
        blocks=[model.layer4] if name=="resnet18" else list(model.features.children())[-2:]
        for block in blocks:
            for p in block.parameters():p.requires_grad=True
        for p in head.parameters():p.requires_grad=True
        opt=torch.optim.AdamW([{"params":[p for block in blocks for p in block.parameters()],"lr":float(settings["backbone_learning_rate"])},{"params":head.parameters(),"lr":float(settings["head_learning_rate"])*0.1}],weight_decay=float(settings["weight_decay"]))
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=int(settings["fine_tune_epochs"]),eta_min=float(settings["backbone_learning_rate"])*0.1)
        stale=0
        for epoch in range(1,int(settings["fine_tune_epochs"])+1):
            model.eval();head.train()
            for block in blocks:block.train()
            order=np.random.permutation(len(train));loss_sum=0.;seen=0
            for start in range(0,len(order),batch_size):
                part=[train[i] for i in order[start:start+batch_size]];x,y=tensors(part,name);x=augment(x.flatten(0,1),rng,settings["rotation_degrees"],settings["translation_fraction"]);target=y
                logits=model(x).reshape(len(part),5,2).mean(1);loss=criterion(logits,target);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.0);opt.step();loss_sum+=float(loss.detach())*len(part);seen+=len(part)
            scheduler.step()
            labels,scores,val_loss=evaluate(model,val,name,batch_size);metrics=complete_metrics(labels,scores)
            entry={"epoch":epoch,"stage":"fine_tune","train_loss":loss_sum/seen,"validation_loss":val_loss,"validation_metrics":metrics};history.append(entry)
            print(f"{name} fine_tune epoch={epoch} val_balanced_accuracy={metrics['balanced_accuracy']:.3f} val_auc={metrics['roc_auc']:.3f}",flush=True)
            rank=model_selection_score(metrics,val_loss)
            if rank>best_score:
                best_score=rank;best_entry=entry;stale=0;torch.save({"model_state_dict":model.state_dict(),"config":config,"model_name":name,"manifest_sha256":manifest_hash,"selection":entry},best_path)
            else:
                stale+=1
                if stale>=int(settings["patience"]):break
        model.load_state_dict(torch.load(best_path,map_location="cpu",weights_only=True)["model_state_dict"])

    (output/"history.json").write_text(json.dumps(history,indent=2),encoding="utf-8")
    result={"model":name,"config":config,"selected_epoch":best_entry["epoch"],"selected_stage":best_entry["stage"],"validation_metrics":best_entry["validation_metrics"],"validation_loss":best_entry["validation_loss"],"trainable_parameters":count_parameters(model),"duration_seconds":time.perf_counter()-total_start,"checkpoint":str(best_path),"checkpoint_sha256":file_sha256(best_path),"manifest_sha256":manifest_hash}
    (output/"experiment.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result


def bootstrap_ci(y, p, metric, seed=42, reps=5000):
    rng=np.random.default_rng(seed); n=len(y); values=[]
    for _ in range(reps):
        ids=rng.integers(0,n,n); yy=y[ids]
        if metric=="roc_auc" and len(np.unique(yy))<2:continue
        values.append(metric_value(yy,p[ids],metric))
    return [float(np.quantile(values,.025)),float(np.quantile(values,.975))] if values else [None,None]


def metric_value(y,p,name):
    metrics=classification_metrics(y,p)
    return metrics["accuracy" if name=="accuracy" else name]


def evaluate_test(rows, selection, threshold=0.5):
    test=[r for r in rows if r["split"]=="test"]
    if not test:
        raise ValueError("The participant-held-out test split is empty.")
    outputs={}
    for name,record in selection.items():
        if file_sha256(Path(record["checkpoint"]))!=record["checkpoint_sha256"]:raise ValueError(f"Checkpoint changed: {name}")
        ckpt=torch.load(record["checkpoint"],map_location="cpu",weights_only=True);model=build_model(ckpt["config"],initialize_pretrained=False);model.load_state_dict(ckpt["model_state_dict"])
        y,p,loss=evaluate(model,test,name,4);metrics=complete_metrics(y,p,threshold=threshold)
        metrics["cross_entropy"]=loss;metrics["subjects"]=len(y)
        metrics["accuracy_bootstrap_95_ci"]=bootstrap_ci(y,p,"accuracy")
        metrics["roc_auc_bootstrap_95_ci"]=bootstrap_ci(y,p,"roc_auc")
        for source in sorted({r["source"] for r in test}):
            mask=np.array([r["source"]==source for r in test]);metrics.setdefault("by_source",{})[source]=complete_metrics(y[mask],p[mask],threshold=threshold)
        outputs[name]={"metrics":metrics,"predictions":[{"source":r["source"],"subject":r["subject"],"label":r["label"],"probability_parkinson":float(q)} for r,q in zip(test,p)]}
        with (OUT/f"{name}_test_predictions.csv").open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=["source","subject","label","probability_parkinson","predicted_label"]);writer.writeheader()
            for row,score in zip(test,p):writer.writerow({"source":row["source"],"subject":row["subject"],"label":row["label"],"probability_parkinson":float(score),"predicted_label":int(score>=threshold)})
        generate_explanations(model,test,name,record["config"])
    (OUT/"test_results.json").write_text(json.dumps(outputs,indent=2),encoding="utf-8")
    return outputs


def save_final_test_metrics(results, test_split, manifest_hash, threshold):
    """Write a compact, explicit metrics record for the final held-out test run."""
    required_models = {"custom_cnn", "hybrid_cnn_transformer", "resnet18", "efficientnet_b0"}
    if set(results) != required_models:
        missing = sorted(required_models - set(results))
        unexpected = sorted(set(results) - required_models)
        raise ValueError(f"Expected final metrics for all four models; missing={missing}, unexpected={unexpected}")

    metric_fields = ("accuracy", "precision", "recall", "sensitivity", "specificity", "f1", "roc_auc")
    models = {}
    for name, result in sorted(results.items()):
        metrics = result["metrics"]
        missing_fields = [field for field in metric_fields if field not in metrics]
        if missing_fields:
            raise ValueError(f"Final test metrics for {name} are missing: {missing_fields}")
        models[name] = {
            **{field: float(metrics[field]) for field in metric_fields},
            "threshold": float(threshold),
            "test_subjects": int(metrics.get("subjects", test_split["subjects"])),
            "confusion_matrix": metrics.get("confusion_matrix"),
            "cross_entropy": metrics.get("cross_entropy"),
        }

    record = {
        "dataset": "Tao Wu PD MRI processed cohort",
        "evaluation_unit": "participant",
        "split": "held-out test",
        "manifest_sha256": manifest_hash,
        "test_split": test_split,
        "models": models,
    }
    (OUT / "final_test_metrics.json").write_text(json.dumps(record, indent=2), encoding="utf-8")

    fields = ["model", "test_subjects", "threshold", *metric_fields, "cross_entropy"]
    with (OUT / "final_test_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for name, metrics in models.items():
            writer.writerow({"model": name, **{field: metrics.get(field) for field in fields if field != "model"}})
    return record


def generate_explanations(model,test,name,config):
    directory=OUT/"explanations"/name;directory.mkdir(parents=True,exist_ok=True)
    for row in test:
        image=row["images"][2,0].numpy();original=Image.fromarray(np.uint8(np.clip(image,0,1)*255)).convert('RGB')
        x=row["images"][2:3]
        if name in {"resnet18","efficientnet_b0"}:
            x=x.expand(-1,3,-1,-1);x=(x-torch.tensor([.485,.456,.406]).view(1,3,1,1))/torch.tensor([.229,.224,.225]).view(1,3,1,1)
        else:x=(x-.5)/.5
        x=x.float(); model.eval()
        try:
            predicted_class=int(model(x).argmax(dim=1).item())
            heat=make_gradcam_heatmap(model,x,target_class=predicted_class)
            heat_image=heatmap_to_image(heat,original.size)
            overlay_heatmap(original,heat_image,.42).save(directory/f"{row['source']}_{row['subject']}_gradcam.png")
        except Exception as exc:
            (directory/f"{row['source']}_{row['subject']}_gradcam_error.txt").write_text(str(exc),encoding="utf-8")
        if name=="hybrid_cnn_transformer":
            try:
                attention=transformer_attention_for_tensor(model,x,original,config)
                if attention.get("available"):attention["overlay_image"].save(directory/f"{row['source']}_{row['subject']}_attention.png")
            except Exception as exc:
                (directory/f"{row['source']}_{row['subject']}_attention_error.txt").write_text(str(exc),encoding="utf-8")


def make_figures(histories,results,audit):
    names=list(histories)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for n in names:
        h=histories[n];axes[0].plot([x['epoch'] for x in h],[x['train_loss'] for x in h],label=n);axes[1].plot([x['epoch'] for x in h],[x['validation_metrics']['balanced_accuracy'] for x in h],label=n)
    axes[0].set(title='Training loss by model',xlabel='Epoch',ylabel='Weighted cross entropy');axes[0].legend(fontsize=7)
    axes[1].set(title='Validation balanced accuracy',xlabel='Epoch',ylabel='Balanced accuracy',ylim=(0,1));axes[1].legend(fontsize=7)
    fig.tight_layout();fig.savefig(OUT/'training_comparison.png',dpi=160);plt.close(fig)
    metrics=['accuracy','precision','sensitivity','specificity','f1','roc_auc'];fig,ax=plt.subplots(figsize=(11,5));width=.16;x=np.arange(len(metrics))
    for i,n in enumerate(names):ax.bar(x+(i-1.5)*width,[results[n]['metrics'][m] for m in metrics],width,label=n)
    ax.set_xticks(x,metrics);ax.set_ylim(0,1);ax.set_ylabel('Held-out subject score');ax.set_title('Four-model held-out comparison');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(OUT/'metric_comparison.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(9,8))
    for ax,n in zip(axes.ravel(),names):
        m=results[n]['metrics'];cm=np.array(m['confusion_matrix']);ax.imshow(cm,cmap='Blues');ax.set(title=n,xticks=[0,1],yticks=[0,1],xticklabels=['Normal','Parkinson'],yticklabels=['Normal','Parkinson'],xlabel='Predicted',ylabel='Actual')
        for i in range(2):
            for j in range(2):ax.text(j,i,str(cm[i,j]),ha='center',va='center')
    fig.tight_layout();fig.savefig(OUT/'confusion_matrices.png',dpi=160);plt.close(fig)
    from src.evaluation.metrics import precision_recall_curve_points, roc_curve_points
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name, record in results.items():
        y = np.array([row["label"] for row in record["predictions"]])
        p = np.array([row["probability_parkinson"] for row in record["predictions"]])
        fpr, tpr, _ = roc_curve_points(y, p)
        precision, recall, _ = precision_recall_curve_points(y, p)
        axes[0].plot(fpr, tpr, label=f"{name} AUC={record['metrics']['roc_auc']:.3f}")
        axes[1].plot(recall, precision, label=f"{name} AP={record['metrics']['average_precision']:.3f}")
    axes[0].plot([0, 1], [0, 1], "--", color="gray"); axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="Held-out subject ROC")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Held-out subject precision–recall"); axes[0].legend(fontsize=7); axes[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT/"roc_pr_comparison.png", dpi=160); plt.close(fig)
    (OUT/'dataset_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')


def run(run_id=RUN_ID):
    global OUT, MODELS
    if not run_id.replace("_", "").isalnum():
        raise ValueError("run_id must contain only letters, numbers, and underscores")
    OUT = ROOT / f"reports/evaluation/four_model_subject_comparison_{run_id}"
    MODELS = ROOT / f"models/four_model_subject_comparison_{run_id}"
    if OUT.exists() or MODELS.exists():raise FileExistsError("Comparison output exists. Choose a new run_id or archive it before rerunning.")
    OUT.mkdir(parents=True);MODELS.mkdir(parents=True)
    settings=read_settings();torch.set_num_threads(int(settings['threads']))
    expected_models={"custom_cnn","hybrid_cnn_transformer","resnet18","efficientnet_b0"}
    if set(settings["models"])!=expected_models:raise ValueError("The final Tao Wu run must include all four configured models.")
    manifest,subjects,manifest_hash=load_subjects();audit=dataset_audit(subjects)
    (OUT/'dataset_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    split_counts={sp:{'subjects':sum(r['split']==sp for r in subjects),'controls':sum(r['split']==sp and r['label']==0 for r in subjects),'parkinson':sum(r['split']==sp and r['label']==1 for r in subjects)} for sp in ('train','validation','test')}
    (OUT/'split_counts.json').write_text(json.dumps({'manifest_sha256':manifest_hash,'seed':manifest['seed'],'split_counts':split_counts},indent=2),encoding='utf-8')
    selections={};histories={}
    for name in settings['models']:
        result=fit_one(name,settings,subjects,manifest_hash);selections[name]=result;histories[name]=json.loads((MODELS/name/'history.json').read_text(encoding='utf-8'))
    frozen={'manifest_sha256':manifest_hash,'selection_metric':'validation balanced accuracy, then validation ROC AUC, then validation cross entropy','decision_threshold':settings['threshold'],'models':selections}
    (OUT/'selection_freeze.json').write_text(json.dumps(frozen,indent=2),encoding='utf-8')
    results=evaluate_test(subjects,selections,threshold=float(settings.get("threshold",0.5)))
    final_test_metrics=save_final_test_metrics(results,split_counts["test"],manifest_hash,float(settings.get("threshold",0.5)))
    make_figures(histories,results,audit)
    summary={'dataset':'Tao Wu PD MRI processed cohort only; 40 labeled participants, participant-held-out evaluation','subject_split':split_counts,'final_test_metrics_files':['final_test_metrics.json','final_test_metrics.csv'],'final_test_manifest_sha256':final_test_metrics['manifest_sha256'],'models':{n:{'selected_epoch':v['selected_epoch'],'selected_stage':v['selected_stage'],'validation':v['validation_metrics'],'test':results[n]['metrics']} for n,v in selections.items()},'audit':{k:v for k,v in audit.items() if k!='near_duplicate_examples'}}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');parser.add_argument('--run-id',default=RUN_ID);args=parser.parse_args();run(args.run_id)
