"""Validation-weighted soft-voting utilities for the four research models."""

from __future__ import annotations

from typing import Any


def inverse_loss_weights(validation_losses: dict[str, float]) -> dict[str, float]:
    """Normalize inverse validation cross-entropy scores into model weights."""
    usable: dict[str, float] = {}
    for name, value in validation_losses.items():
        loss = float(value)
        if loss > 0 and loss < float("inf"):
            usable[name] = 1.0 / loss
    total = sum(usable.values())
    if not usable or total <= 0:
        raise ValueError("No finite positive validation losses are available for ensemble weights.")
    return {name: score / total for name, score in usable.items()}


def combine_model_predictions(
    predictions: dict[str, dict[str, Any]],
    weights: dict[str, float],
    *,
    threshold: float = 0.5,
    abstain_margin: float = 0.025,
    minimum_models: int = 3,
) -> dict[str, Any]:
    """Combine per-model Parkinson probabilities and abstain near the threshold.

    The returned score is a weighted mean of model softmax probabilities. It is
    not a clinically calibrated risk probability.
    """
    available = [(name, result) for name, result in predictions.items() if name in weights]
    if not available:
        raise ValueError("No model probabilities are available for ensemble inference.")
    active_weight_total = sum(float(weights[name]) for name, _ in available)
    if active_weight_total <= 0:
        raise ValueError("Available ensemble models have no positive total weight.")
    active_weights = {name: float(weights[name]) / active_weight_total for name, _ in available}
    parkinson_probability = sum(
        active_weights[name] * float(result["parkinson_probability"])
        for name, result in available
    )
    normal_probability = 1.0 - parkinson_probability
    labels = [str(result["prediction"]) for _, result in available]
    vote_counts = {label: labels.count(label) for label in set(labels)}
    top_votes = max(vote_counts.values())
    vote_winners = [label for label, count in vote_counts.items() if count == top_votes]
    voting_tie = len(vote_winners) > 1
    distance_from_threshold = abs(parkinson_probability - float(threshold))

    if len(available) < minimum_models:
        decision = "Inconclusive"
        reason = f"Only {len(available)} of {minimum_models} required models returned usable predictions."
    elif distance_from_threshold <= abstain_margin:
        decision = "Inconclusive"
        reason = "The weighted ensemble score is too close to its validation-selected decision threshold."
    else:
        decision = "Parkinson" if parkinson_probability >= threshold else "Normal"
        reason = "Weighted soft vote from the available model probabilities."

    return {
        "decision": decision,
        "reason": reason,
        "normal_probability": normal_probability,
        "parkinson_probability": parkinson_probability,
        "confidence": max(normal_probability, parkinson_probability),
        "model_agreement": top_votes / len(available),
        "vote_counts": vote_counts,
        "voting_tie": voting_tie,
        "model_count": len(available),
        "weights": active_weights,
        "threshold": float(threshold),
        "abstain_margin": float(abstain_margin),
        "probability_notice": "Weighted mean of model softmax scores; not a clinically calibrated risk probability.",
    }
