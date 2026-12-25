# Parkinson MRI Research Workbench

A local research prototype for experimenting with Parkinson’s disease MRI image classification. It supports 2D slice upload, four-model predictions, Grad-CAM/attention visualizations, and downloadable reports. It is not a clinically validated diagnostic system.

## Start the application

On Windows, double-click **Start Parkinson MRI Workbench.bat**. The launcher prepares a local Python environment and opens the Streamlit application in your browser.

Manual setup:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-runtime.txt
streamlit run app/streamlit_app.py
```

## Models included

- Custom CNN
- CNN–Transformer
- ResNet18 with ImageNet transfer learning
- EfficientNet-B0 with ImageNet transfer learning

Weights, training histories, and selection details are under `models/four_model_subject_comparison_parkinsons_new_final/`. The app uses the selected checkpoints listed in `configs/model_selection.json`.

## Dataset and evaluation

This training run used only the included processed Tao Wu Parkinson MRI cohort: 40 participants (20 controls and 20 Parkinson participants), represented by five sampled 2D slices per participant. Attribution and license information are in `data/external/taowu_pd_mri/ATTRIBUTION.md`. The included split manifest is participant-level and project-relative.

The held-out test set contains eight participants (four per class). The initial frozen checkpoints scored 50% for Custom CNN, 25% for CNN–Transformer, and 75% for both ResNet18 and EfficientNet-B0. Those historical test scores do not apply to the subsequently tuned active checkpoints. The active settings and validation-only results are recorded in `artifacts/model_evaluation/active_validation_selection.json`. Transfer-learning selection was corrected to disable dropout during validation. The test set was not accessed again after tuning.

The participant split was fixed before fitting. Model/checkpoint selection used training and validation only; the held-out test partition was evaluated after selection. A fresh test run should not be used to tune the models.
A second experiment used OpenNeuro ds005892 (55 participants: 22 controls and 33 Parkinson groups) with five-fold participant-level cross-validation on T1-weighted scans. Out-of-fold accuracy was 63.6% Custom CNN, 52.7% CNN–Transformer, 63.6% ResNet18, and 65.5% EfficientNet-B0. These results do not reach the requested 90–97% range. The experiment metrics are in `artifacts/model_evaluation/openneuro_ds005892_cv/cross_validation_results.json`. It is separate from the active app checkpoints, which remain the Tao Wu models listed in `configs/model_selection.json`.

The 55 raw OpenNeuro scans are downloaded locally and are not stored in Git. To reproduce this experiment, install `requirements-training.txt`, run `python scripts/download_openneuro_ds005892_t1.py`, then run `python -m src.training.openneuro_subject_cv`.

## Train again

The subject-held-out comparison is implemented in `src/training/four_model_subject_comparison_taowu.py` and configured by `configs/four_model_subject_comparison_taowu.yaml`. From the project folder, run:

```powershell
$env:PYTHONPATH = (Get-Location).Path
python -c "from src.training.four_model_subject_comparison_taowu import run; run('taowu_reproduction')"
```

This CPU-friendly configuration can take a while. It writes a new run folder and does not overwrite the included final artifacts.

## Responsible use

Predictions and explanation maps describe model behavior on an uploaded image; they are not diagnoses or disease biomarkers. Do not use the application for care decisions. Review `docs/responsible_ai.md`.
