import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from src.models.cnn import build_model
from src.preprocessing.image import preprocess_pil_image
from src.training.transfer import _features, _head, transfer_config
from src.training import transfer_evaluate
from src.training.transfer_refine import augment_batch, mixup_batch, _score


@pytest.mark.parametrize("name", ["resnet18", "efficientnet_b0"])
def test_transfer_features_match_classifier(base_config, name):
    settings = {"weights": "IMAGENET1K_V1", "image_size": [64, 64], "random_seed": 42}
    config = transfer_config(base_config, settings, name)
    model = build_model(config, initialize_pretrained=False).eval()
    images = torch.zeros(2, 3, 64, 64)
    with torch.no_grad():
        assert torch.allclose(model(images), _head(model, name)(_features(model, name, images)), atol=1e-6)
    assert model(images).shape == (2, 2)


def test_transfer_preprocessing_uses_imagenet_rgb(base_config):
    settings = {"weights": "IMAGENET1K_V1", "image_size": [64, 64], "random_seed": 42}
    config = transfer_config(base_config, settings, "resnet18")
    array = preprocess_pil_image(Image.new("L", (64, 64), 128), config)
    assert array.shape == (3, 64, 64)
    assert array.dtype == np.float32
    assert np.isfinite(array).all()
    assert not np.array_equal(array[0], array[1])


def test_freeze_selection_uses_validation_and_cannot_be_overwritten(tmp_path, monkeypatch):
    import json

    monkeypatch.setattr(transfer_evaluate, "resolve_path", lambda path: tmp_path / path)
    for run, loss in zip(transfer_evaluate.RUNS, (0.8, 0.7)):
        for name in transfer_evaluate.NAMES:
            directory = tmp_path / run / name
            directory.mkdir(parents=True)
            checkpoint = directory / "checkpoint.pt"
            checkpoint.write_bytes(b"test fixture")
            experiment = {"experiment_id": run, "split_id": "same",
                          "selected": {"stage": "feature_extraction", "epoch": 1,
                                       "validation_loss": loss, "validation_metrics": {},
                                       "checkpoint": str(checkpoint)}}
            (directory / "experiment.json").write_text(json.dumps(experiment), encoding="utf-8")
    selection = transfer_evaluate.freeze_selection()
    assert selection["models"]["resnet18"]["selected"]["validation_loss"] == 0.7
    with pytest.raises(FileExistsError):
        transfer_evaluate.freeze_selection()


def test_refinement_augmentation_and_selection():
    import random

    images = torch.zeros(4, 3, 64, 64)
    a = augment_batch(images, random.Random(42), 5, 0.03)
    b = augment_batch(images, random.Random(42), 5, 0.03)
    assert a.shape == images.shape
    assert torch.isfinite(a).all()
    assert torch.equal(a, b)
    assert _score(0.4, {"sensitivity": 0.8, "specificity": 0.6}) == (0.7, -0.4)
    labels = torch.tensor([0, 1, 0, 1])
    mixed, paired, weight = mixup_batch(images, labels, 0.4, random.Random(42), torch.Generator().manual_seed(42))
    assert mixed.shape == images.shape and paired.shape == labels.shape
    assert 0 <= weight <= 1
