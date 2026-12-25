from __future__ import annotations

import pytest

from src.inference.ensemble import combine_model_predictions, inverse_loss_weights


def _result(prediction: str, parkinson_probability: float) -> dict[str, float | str]:
    return {
        "prediction": prediction,
        "parkinson_probability": parkinson_probability,
        "normal_probability": 1.0 - parkinson_probability,
    }


def test_inverse_validation_loss_weights_normalize() -> None:
    weights = inverse_loss_weights({"a": 0.5, "b": 1.0})
    assert weights == pytest.approx({"a": 2 / 3, "b": 1 / 3})


def test_soft_vote_resolves_two_two_vote_when_weighted_score_is_clear() -> None:
    predictions = {
        "a": _result("Normal", 0.15),
        "b": _result("Normal", 0.30),
        "c": _result("Parkinson", 0.60),
        "d": _result("Parkinson", 0.70),
    }
    result = combine_model_predictions(predictions, {name: 0.25 for name in predictions})
    assert result["voting_tie"] is True
    assert result["decision"] == "Normal"
    assert result["parkinson_probability"] == pytest.approx(0.4375)


def test_soft_vote_abstains_near_threshold() -> None:
    predictions = {name: _result("Normal" if index < 2 else "Parkinson", 0.5) for index, name in enumerate("abcd")}
    result = combine_model_predictions(predictions, {name: 0.25 for name in predictions})
    assert result["decision"] == "Inconclusive"
    assert result["voting_tie"] is True


def test_missing_models_are_renormalized_but_too_few_abstains() -> None:
    predictions = {"a": _result("Parkinson", 0.9), "b": _result("Parkinson", 0.8)}
    result = combine_model_predictions(predictions, {name: 0.25 for name in "abcd"})
    assert result["weights"] == pytest.approx({"a": 0.5, "b": 0.5})
    assert result["decision"] == "Inconclusive"
