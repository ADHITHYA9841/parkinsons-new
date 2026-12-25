"""Plot the recorded transfer-learning training histories."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils.config import resolve_path


def main():
    for run in ("phase2_recorded", "phase2_lower_lr_recorded"):
        for name in ("resnet18", "efficientnet_b0"):
            history = json.loads(resolve_path(f"models/{run}/{name}/history.json").read_text(encoding="utf-8"))
            output = resolve_path(f"reports/evaluation/phase2/curves/{run}/{name}")
            output.mkdir(parents=True, exist_ok=True)
            for stage in ("feature_extraction", "fine_tuning"):
                entries = [row for row in history if row["stage"] == stage]
                for metric in ("loss", "accuracy"):
                    train = [row[f"train_{metric}"] for row in entries]
                    valid = [row["validation_loss"] if metric == "loss" else
                             row["validation_metrics"]["accuracy"] for row in entries]
                    figure, axis = plt.subplots(figsize=(6, 4))
                    axis.plot(range(1, len(entries) + 1), train, marker="o", label="Training")
                    axis.plot(range(1, len(entries) + 1), valid, marker="o", label="Validation")
                    axis.set(xlabel="Epoch", ylabel=metric.title(), title=f"{name} {stage.replace('_', ' ')}")
                    axis.legend()
                    figure.tight_layout()
                    figure.savefig(output / f"{stage}_{metric}.png", dpi=150)
                    plt.close(figure)


if __name__ == "__main__":
    main()
