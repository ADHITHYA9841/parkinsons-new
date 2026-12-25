"""Plot recorded refinement histories without loading any images."""

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils.config import resolve_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", default="models/transfer_refinement")
    parser.add_argument("--output", default="reports/evaluation/transfer_refinement")
    args = parser.parse_args()
    output = resolve_path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    for name in ("resnet18", "efficientnet_b0"):
        history = json.loads((resolve_path(args.model_root) / name / "history.json").read_text(encoding="utf-8"))
        epochs = [row["epoch"] for row in history]
        figure, axes = plt.subplots(1, 3, figsize=(13, 4))
        axes[0].plot(epochs, [row["train_loss"] for row in history], label="Training")
        axes[0].plot(epochs, [row["validation_loss"] for row in history], label="Validation")
        axes[0].set_title("Cross-entropy")
        axes[1].plot(epochs, [row["train_accuracy"] for row in history], label="Training")
        axes[1].plot(epochs, [row["validation_metrics"]["accuracy"] for row in history], label="Validation")
        axes[1].set_title("Accuracy")
        axes[2].plot(epochs, [row["balanced_accuracy"] for row in history], label="Validation")
        axes[2].set_title("Balanced accuracy")
        for axis in axes:
            axis.set_xlabel("Epoch")
            axis.legend()
        figure.suptitle(name)
        figure.tight_layout()
        figure.savefig(output / f"{name}_curves.png", dpi=150)
        plt.close(figure)


if __name__ == "__main__":
    main()
