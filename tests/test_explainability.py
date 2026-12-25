from __future__ import annotations

import copy

import pytest
from PIL import Image


torch = pytest.importorskip("torch")

from src.explainability.gradcam import gradcam_for_tensor  # noqa: E402
from src.explainability.transformer_attention import transformer_attention_for_tensor  # noqa: E402
from src.models.cnn import build_model  # noqa: E402


def test_hybrid_explainability_maps_are_finite_and_match_image_size(base_config):
    config = copy.deepcopy(base_config)
    config["model"]["name"] = "hybrid_cnn_transformer"
    config["model"]["dropout"] = 0.05
    config["model"]["hybrid"] = {
        "conv_channels": [8, 16],
        "embed_dim": 32,
        "depth": 1,
        "num_heads": 4,
        "mlp_ratio": 2.0,
    }
    image = Image.new("L", (128, 128), color=100)
    tensor = torch.rand(1, 1, 128, 128)
    model = build_model(config)

    gradcam = gradcam_for_tensor(model, tensor, image, config)
    attention = transformer_attention_for_tensor(model, tensor, image, config)

    assert gradcam["heatmap"].ndim == 2
    assert torch.isfinite(torch.from_numpy(gradcam["heatmap"])).all()
    assert gradcam["overlay_image"].size == image.size
    assert attention["available"] is True
    assert attention["heatmap"].ndim == 2
    assert torch.isfinite(torch.from_numpy(attention["heatmap"])).all()
    assert attention["overlay_image"].size == image.size


def test_gradcam_rejects_model_without_convolution():
    from src.explainability.gradcam import make_gradcam_heatmap

    model = torch.nn.Linear(8, 2)
    with pytest.raises(ValueError, match="No convolutional layer"):
        make_gradcam_heatmap(model, torch.rand(1, 8))
