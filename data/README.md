# Dataset

The project includes processed derivatives from the Tao Wu Parkinson MRI dataset, with five sampled 2D slices for each of 40 labeled participants. The source license and attribution instructions are in `external/taowu_pd_mri/ATTRIBUTION.md`.

The frozen split is `external/taowu_pd_mri/split_manifest.json`. Paths are relative to the project root; file hashes are checked by the training script. Participants are split 60/20/20 with stratification by class (24 train, 8 validation, 8 test; both classes represented in each partition).

The project does not include the other cohorts mentioned in earlier experiments; they were not used for the final model run reported here.
