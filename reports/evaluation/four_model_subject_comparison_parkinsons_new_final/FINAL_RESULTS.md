# Final participant-held-out model comparison

Training and model selection used the participant-level training and validation partitions. The held-out test partition was evaluated once after checkpoint selection. Threshold was fixed at 0.50.

## Cohort and split

- Dataset used: Tao Wu processed 2D T1 MRI derivatives only; 40 labeled participants (20 controls, 20 Parkinson participants), five sampled slices per participant.
- Split unit: participant. Train: 24 (12/class); validation: 8 (4/class); test: 8 (4/class). No participant overlap across splits.
- Duplicate audit: 0 exact duplicate slice pairs; 0 cross-subject near-duplicate pairs at thumbnail Pearson correlation ≥ 0.99.
- Dataset IDs are the provided subject identifiers; class mapping is 0=control and 1=Parkinson.
- This is an exploratory internal holdout from a small cohort, not independent external validation. Confidence intervals are wide.

## Held-out test metrics

| Model | Accuracy | Precision | Sensitivity | Specificity | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Custom CNN | 50.0% | 0.0% | 0.0% | 100.0% | 0.0% | 0.500 |
| CNN–Transformer | 25.0% | 25.0% | 25.0% | 25.0% | 25.0% | 0.250 |
| ResNet18 | 75.0% | 75.0% | 75.0% | 75.0% | 75.0% | 0.812 |
| EfficientNet-B0 | 75.0% | 66.7% | 100.0% | 50.0% | 80.0% | 0.938 |

## Interpretation

On this held-out set of eight participants, ResNet18 and EfficientNet-B0 each classified 6/8 participants correctly (75%). Custom CNN classified 4/8 (50%); CNN–Transformer classified 2/8 (25%). These results do not establish clinical performance. Each participant changes accuracy by 12.5 percentage points, and the reported bootstrap intervals are correspondingly broad.

The models disagree substantially. Do not treat a single scan prediction, confidence score, majority vote, or heatmap as a clinical conclusion. The application is a research prototype and is not a validated diagnostic system.

## Artifacts

- `summary.json` and `test_results.json`: numerical results and confusion matrices.
- `*_test_predictions.csv`: participant-level predictions and scores.
- `confusion_matrices.png`, `roc_pr_comparison.png`, `metric_comparison.png`, `training_comparison.png`: evaluation figures.
- `selection_freeze.json`: validation-based checkpoint selection and hashes.
- `dataset_audit.json`: split/duplicate audit.
- `../models/four_model_subject_comparison_parkinsons_new_final/`: selected checkpoints and training histories.
