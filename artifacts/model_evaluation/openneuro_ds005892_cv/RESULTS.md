# OpenNeuro ds005892 training and evaluation

Five-fold participant-level cross-validation on T1-weighted MRI. PD-NC and PD-MCI are combined as Parkinson; Control is the negative class.
Each participant receives one out-of-fold prediction. A stratified inner validation partition selects the checkpoint within each outer fold. Threshold is fixed at 0.50.
This is a small single-site cohort and remains exploratory. The result is not clinical validation.

Participants: 55 (22 controls, 33 Parkinson).

| Model | Accuracy (95% participant bootstrap CI) | Precision | Sensitivity | Specificity | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| custom_cnn | 63.6% (50.9%–76.4%) | 68.6% | 72.7% | 50.0% | 70.6% | 0.663 |
| hybrid_cnn_transformer | 52.7% (40.0%–65.5%) | 66.7% | 42.4% | 68.2% | 51.9% | 0.653 |
| resnet18 | 63.6% (50.9%–76.4%) | 71.0% | 66.7% | 59.1% | 68.8% | 0.671 |
| efficientnet_b0 | 65.5% (52.7%–78.2%) | 67.5% | 81.8% | 40.9% | 74.0% | 0.653 |

Dataset: [OpenNeuro ds005892](https://openneuro.org/datasets/ds005892/versions/1.0.0); participant-level diagnostic groups and T1 scans.
Raw scans are local only and were not added to Git.
