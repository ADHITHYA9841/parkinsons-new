# Parkinson MRI Research Workbench

A local Streamlit research prototype for exploring 2D MRI image classification for Parkinson’s disease. It supports MRI uploads, model predictions, confidence scores, explainability views, model comparisons, and downloadable reports.

> **Research use only.** This software is not clinically validated and must not be used to diagnose, treat, or make medical decisions.

## Start the application

On Windows, double-click **Start Parkinson MRI Workbench.bat**. The launcher creates or reuses a local `.venv`, installs runtime requirements when needed, and opens the app in your browser. The first launch needs an internet connection to install packages. Clone the repository with Git LFS installed to retrieve the trained weights. If necessary, run `git lfs pull` in the project folder before launching.

To start it manually from PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-runtime.txt
streamlit run app/streamlit_app.py
```

## Datasets and models

The active four-model training and evaluation workflow uses the Tao Wu Parkinson MRI cohort. It contains processed derivatives for 40 participants (20 controls and 20 Parkinson participants), with five 2D slices per participant. All four models use the same participant-level split in the Tao Wu workflow. See [`data/external/taowu_pd_mri/ATTRIBUTION.md`](data/external/taowu_pd_mri/ATTRIBUTION.md) for attribution and license conditions. The source is available from [CONP](https://portal.conp.ca/dataset?id=projects%2FTaowu).

The four model families are Custom CNN, CNN–Transformer, ResNet18, and EfficientNet-B0. The active checkpoint and evaluation metadata are recorded in [`configs/model_selection.json`](configs/model_selection.json). Participant-level results use a small cohort and should be treated as exploratory, not as estimates of clinical performance.

The active deeper-tuning version is `local_tuning_deeper_20261227_210301`. At threshold 0.50, the recorded results are

| Model | Validation accuracy | Test accuracy | Test ROC-AUC |
|---|---:|---:|---:|
| Custom CNN | 75% | 62.5% | 0.625 |
| CNN–Transformer | 87.5% | 50% | 0.438 |
| ResNet18 | 75% | 75% | 0.875 |
| EfficientNet-B0 | 75% | 75% | 0.875 |

These are exploratory results on eight test participants with prior project exposure. The selected checkpoint files and their hashes are recorded in the model selection configuration.

NYU/OpenNeuro `ds005892` and NTUA data appear in separate exploratory experiments, not in the active Tao Wu training run. See the [OpenNeuro dataset](https://openneuro.org/datasets/ds005892/versions/1.0.0) and [NTUA dataset repository](https://github.com/ails-lab/ntua-parkinson-dataset).

## Train the four-model Tao Wu comparison

The participant-held-out training workflow is in `src/training/four_model_subject_comparison_taowu.py`, with settings in `configs/four_model_subject_comparison_taowu.yaml`. From the project folder, run:

```powershell
$env:PYTHONPATH = (Get-Location).Path
python -c "from src.training.four_model_subject_comparison_taowu import run; run('taowu_reproduction')"
```

Install training dependencies first with `pip install -r requirements-training.txt`. A new run writes to a new output folder and does not overwrite included checkpoints. It evaluates the frozen models on the held-out participant split and saves final metrics beside the run summary.

## Limitations

The Tao Wu cohort is small, and its held-out results have prior project exposure. They are exploratory and do not establish generalization to an independent clinical population. Predictions and explainability maps are research outputs, not diagnoses or validated biomarkers.
