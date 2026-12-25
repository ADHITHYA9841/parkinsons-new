# Superseded tuning summary

This report is superseded by [`final_tuning/FINAL_TUNING.md`](../final_tuning/FINAL_TUNING.md). An audit found dropout remained active during earlier classifier-only validation for ResNet18 and EfficientNet-B0. Those head-stage validation rankings were stochastic and did not reproduce in inference mode. Use only the corrected final metrics in the linked report.

The original search JSON and training histories are retained as experiment records, with a warning attached. They are not the final validation comparison. The held-out test set was not accessed during the corrected tuning.
