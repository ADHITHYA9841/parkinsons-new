# Final validation tuning results

All additional training used the participant-level training split and eight validation participants. Checkpoint choice used validation balanced accuracy, then ROC-AUC, then cross-entropy at the fixed 0.50 threshold. The held-out test split was not accessed again.

## Reproducible active checkpoints

| Model | Validation accuracy at 0.50 | Balanced accuracy | ROC-AUC | Maximum accuracy after threshold sweep* |
|---|---:|---:|---:|---:|
| Custom CNN | 62.5% | 62.5% | 0.500 | 75.0% |
| CNN–Transformer | 75.0% | 75.0% | 0.625 | 75.0% |
| ResNet18 | 75.0% | 75.0% | 0.812 | 87.5% |
| EfficientNet-B0 | 62.5% | 62.5% | 0.625 | 62.5% |

*The threshold-sweep maximum uses the same eight validation participants to choose and score a threshold, so it is optimistic and is not used by the app. Even this maximum remains below 90% for every architecture.

## Transfer-learning validation correction

An audit found that earlier classifier-only ResNet18/EfficientNet-B0 validation ran with dropout active. Those head-stage validation metrics were stochastic and did not reproduce in inference mode. The transfer checkpoints above were re-evaluated with `model.eval()` (dropout off); this corrected result supersedes earlier transfer validation figures. The current EfficientNet-B0 active checkpoint has 62.5% validation accuracy, not the earlier apparent 87.5%.

## Limits and prior test results

The validation set has eight participants, so accuracy changes in 12.5-point steps. Reaching at least 90% requires 8/8 correct; the present candidates do not do that. Further selecting on this same validation set would increasingly overfit these eight people. A larger labeled participant cohort is needed to make the target meaningful.

The earlier reported test accuracies (Custom CNN 50%, CNN–Transformer 25%, ResNet18 75%, EfficientNet-B0 75%) belong to earlier frozen checkpoints, not the active tuned checkpoints. Test data were not reopened after tuning.

## Artifacts

- `final_validation_selection.json`: active checkpoints and reproducible validation metrics.
- `validation_threshold_sweep.json`: diagnostic threshold sweep; not used for deployment.
- `validation_accuracy_threshold_sweep.png`: visual comparison.
- `../validation_tuning_corrected_transfer/` and `../validation_tuning_corrected_transfer_round2/`: corrected transfer trials and histories.
- `../models/` run directories: selected active checkpoints and training histories.
