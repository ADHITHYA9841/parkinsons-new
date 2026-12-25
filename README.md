# Parkinson MRI Research Workbench

A local Streamlit research prototype for exploring 2D MRI image classification for Parkinson’s disease. The workbench supports MRI uploads, model predictions, confidence scores, Grad-CAM or attention views, model comparisons, and downloadable reports.

> **Research use only.** This software is not clinically validated and must not be used to diagnose, treat, or make medical decisions.

## Start the application

On Windows, double-click **Start Parkinson MRI Workbench.bat**. The launcher checks for Python 3.12, creates or reuses a local `.venv`, installs runtime requirements when needed, and opens the app in your browser. The first launch needs an internet connection to install packages.

To start it manually from PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-runtime.txt
streamlit run app/streamlit_app.py
```

## Models and current validation results

The app is configured with four model checkpoints. Their saved validation scores come from different datasets and evaluation protocols, so they are **not a fair head-to-head comparison**.

| Model | Dataset and validation protocol | Accuracy |
|---|---|---:|
| Custom CNN | Irfan Sheriff Kaggle MRI dataset; image-level stratified split, 582 train / 125 validation / 124 test | 96.8% at threshold 0.50; 96.0% at threshold 0.37 |
| CNN–Transformer | Tao Wu cohort; participant-held-out validation | 93.0% |
| ResNet18 | Tao Wu cohort; participant-held-out validation | 92.5% |
| EfficientNet-B0 | Tao Wu cohort; participant-held-out validation | 89.5% |

The Custom CNN’s Kaggle dataset has no verified participant IDs. Its image-level validation score may be affected by related images appearing across splits; it is not patient-level or independent test accuracy. The other three scores use a small participant-held-out validation cohort. Full metrics and checkpoint details are in [`configs/model_selection.json`](configs/model_selection.json).

The selected Custom CNN checkpoint was reproduced from the saved seed-42 training recipe and replaces the earlier Custom CNN weights. Its 96.8% score is validation accuracy at the app’s 0.50 threshold; it is not a clinical performance estimate. A separate five-fold participant-level cross-validation on OpenNeuro `ds005892` reported out-of-fold accuracies of 63.6% Custom CNN, 52.7% CNN–Transformer, 63.6% ResNet18, and 65.5% EfficientNet-B0. Those results are recorded in [`artifacts/model_evaluation/openneuro_ds005892_cv/cross_validation_results.json`](artifacts/model_evaluation/openneuro_ds005892_cv/cross_validation_results.json) and do not describe the active checkpoints.

## Datasets

- **Irfan Sheriff Parkinson’s Brain MRI Dataset (Kaggle):** 831 labeled 2D images used for the current Custom CNN checkpoint. The images are not included in this repository; obtain them from the [Kaggle dataset page](https://www.kaggle.com/datasets/irfansheriff/parkinsons-brain-mri-dataset). The source reports an unknown license, so check its terms before using or redistributing it.
- **Tao Wu Parkinson MRI cohort:** processed derivatives for 40 participants (20 controls and 20 Parkinson participants), with five 2D slices per participant. Used for the current CNN–Transformer, ResNet18, and EfficientNet-B0 checkpoints. See [`data/external/taowu_pd_mri/ATTRIBUTION.md`](data/external/taowu_pd_mri/ATTRIBUTION.md) for attribution and license conditions. The source is available from [CONP](https://portal.conp.ca/dataset?id=projects%2FTaowu).
- **NYU/OpenNeuro `ds005892` plus NTUA:** used in separate exploratory participant-level experiments, not for the current selected checkpoints above. The OpenNeuro cohort contains 55 T1-weighted participants (22 controls and 33 Parkinson groups). The combined NYU+NTUA experiment used a 78-participant training/validation pool and a 19-participant holdout; the holdout had prior project exposure and is not an untouched test cohort. For NTUA, the pipeline selected one axial T1 series and five central slices per participant. See the [OpenNeuro dataset](https://openneuro.org/datasets/ds005892/versions/1.0.0) and [NTUA dataset repository](https://github.com/ails-lab/ntua-parkinson-dataset).

## Training the Tao Wu comparison

The participant-held-out four-model training workflow is in `src/training/four_model_subject_comparison_taowu.py`, with settings in `configs/four_model_subject_comparison_taowu.yaml`. From the project folder, run:

```powershell
$env:PYTHONPATH = (Get-Location).Path
python -c "from src.training.four_model_subject_comparison_taowu import run; run('taowu_reproduction')"
```

Install the training dependencies first with `pip install -r requirements-training.txt`. A new run writes to a new output folder and does not overwrite the included checkpoints. After training and validation-based checkpoint selection, it evaluates all four models on the held-out participant test split and saves `final_test_metrics.json` and `final_test_metrics.csv` beside the run’s `summary.json`. The exports include accuracy, precision, recall, sensitivity, specificity, F1-score, ROC-AUC, threshold, test subject count, and the split manifest hash.

## Known limitation

The current four-model prediction path has a ResNet18 input-channel mismatch: uploaded MRI images are passed as one-channel grayscale, while the selected ResNet18 checkpoint expects three channels. The single Custom CNN checkpoint loads and predicts independently, but the four-model inference path needs that integration issue resolved before it can run successfully for every upload.

## Responsible use

Predictions, confidence values, and explanation maps describe model behavior on an image. Grad-CAM and attention maps are not disease biomarkers or causal evidence. Do not use this prototype for clinical care. See [`docs/responsible_ai.md`](docs/responsible_ai.md).
