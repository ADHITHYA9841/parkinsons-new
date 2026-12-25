# OpenNeuro ds005892 experiment

Source: https://openneuro.org/datasets/ds005892/versions/1.0.0
OpenNeuro labels: Control, PD-NC and PD-MCI in `participants.tsv`. This project combines PD-NC and PD-MCI as Parkinson for the binary experiment.

The OpenNeuro dataset repository identifies the release as CC0 1.0. Only the participant T1-weighted anatomical scans and `participants.tsv` were downloaded for this run. Raw scans are kept outside the Git working tree and are not included in this repository.

The model input used five central axial T1 slices per participant, resized to 128 × 128 grayscale. The outer split was five-fold stratified participant-level cross-validation. Within each outer training fold, an inner participant-level validation split selected the checkpoint. Each participant has exactly one out-of-fold prediction; the threshold was fixed at 0.50.

The sample remains small and single-site. The reported scores are exploratory and are not clinical validation.
