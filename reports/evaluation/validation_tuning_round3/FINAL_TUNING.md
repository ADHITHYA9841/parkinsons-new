# Additional participant-level tuning

Four training settings were compared for each architecture on the same participant split. Checkpoint selection used validation balanced accuracy, then validation ROC-AUC, then cross-entropy. The held-out test partition was not accessed in these tuning rounds.

## Active checkpoint validation results

| Model | Selected setting | Epoch | Validation accuracy | Balanced accuracy | ROC-AUC |
|---|---|---:|---:|---:|---:|
| Custom CNN | seed2027_dropout030 | 3 | 62.5% | 62.5% | 0.438 |
| CNN–Transformer | seed2029_dropout040_moderate_aug | 10 | 75.0% | 75.0% | 0.625 |
| ResNet18 | previous_final | 1 | 75.0% | 75.0% | 0.812 |
| EfficientNet-B0 | seed2027_dropout030 | 7 | 87.5% | 87.5% | 0.875 |

The validation set contains eight participants, so one participant changes accuracy by 12.5 percentage points. These validation results are tuning estimates and do not establish generalization.

## Historical test results

The already-reported held-out results (Custom CNN 50%, CNN–Transformer 25%, ResNet18 75%, EfficientNet-B0 75%) belong to the earlier checkpoints in `reports/evaluation/four_model_subject_comparison_parkinsons_new_final/`. They are not test results for the active tuned checkpoints. The test set was deliberately not rerun after tuning to avoid repeated test-set feedback.

## Search artifacts

- `validation_search.json`: selected checkpoint, hashes, all candidate validation metrics, and the test-set exclusion note. `validation_tuned_model_comparison.png`: validation-only accuracy and ROC-AUC graph.
- `../models/four_model_validation_tuning_round2_*` and `../models/four_model_validation_tuning_round3_*`: per-trial histories and experiment metadata. The active checkpoints are included; non-selected checkpoint binaries are not included.
- `configs/model_selection.json` and `configs/ensemble.json`: active validation-selected models and validation-only ensemble weights.

The active candidates are experimental and require an untouched external cohort for an independent estimate. The system remains a research prototype, not a diagnostic tool.
