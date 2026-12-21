import os
from unittest.mock import patch

import numpy as np
import pytest
import torch
from PIL import Image

from steam_ijepa.encoder import IJEPAEncoder
from steam_ijepa.vit import build_vit


@pytest.fixture
def tiny_checkpoint(tmp_path):
    path = tmp_path / "tiny.pth.tar"
    torch.save({"encoder": build_vit("vit_tiny").state_dict()}, path)
    return str(path)


@pytest.fixture
def image_paths(tmp_path):
    paths = []
    for i, color in enumerate([(255, 0, 0), (0, 255, 0)]):
        path = tmp_path / f"img{i}.jpg"
        Image.new("RGB", (600, 900), color=color).save(path)
        paths.append(str(path))
    return paths


def make_encoder(checkpoint, cache_dir):
    return IJEPAEncoder(
        model_path=checkpoint,
        arch="vit_tiny",
        device="cpu",
        feature_cache_dir=str(cache_dir),
    )


class TestFeatureCache:
    def test_caches_and_reuses(self, tiny_checkpoint, image_paths, tmp_path):
        cache_dir = tmp_path / "features"
        first = make_encoder(tiny_checkpoint, cache_dir)
        expected = first.encode_images(image_paths)
        assert len(list(cache_dir.glob("*.npy"))) == len(image_paths)

        second = make_encoder(tiny_checkpoint, cache_dir)
        with patch.object(
            second, "_encode_batch", side_effect=AssertionError("should use cached features")
        ):
            actual = second.encode_images(image_paths)
        assert np.allclose(expected, actual, atol=1e-6)

    def test_partial_cache_only_encodes_missing(self, tiny_checkpoint, image_paths, tmp_path):
        cache_dir = tmp_path / "features"
        reference = IJEPAEncoder(model_path=tiny_checkpoint, arch="vit_tiny", device="cpu")
        expected = reference.encode_images(image_paths)

        first = make_encoder(tiny_checkpoint, cache_dir)
        first.encode_images(image_paths[:1])

        second = make_encoder(tiny_checkpoint, cache_dir)
        original = second._encode_batch
        calls = []

        def spy(batch):
            calls.append(batch.shape[0])
            return original(batch)

        with patch.object(second, "_encode_batch", side_effect=spy):
            actual = second.encode_images(image_paths)
        assert calls == [1]
        assert np.allclose(expected, actual, atol=1e-6)

    def test_content_change_invalidates(self, tiny_checkpoint, image_paths, tmp_path):
        cache_dir = tmp_path / "features"
        first = make_encoder(tiny_checkpoint, cache_dir)
        before = first.encode_images(image_paths[:1])[0]

        Image.new("RGB", (600, 900), color=(1, 2, 3)).save(image_paths[0])
        second = make_encoder(tiny_checkpoint, cache_dir)
        after = second.encode_images(image_paths[:1])[0]
        assert not np.allclose(before, after)
        assert len(list(cache_dir.glob("*.npy"))) == 2

    def test_no_cache_with_random_weights(self, image_paths, tmp_path):
        cache_dir = tmp_path / "features"
        encoder = IJEPAEncoder(
            arch="vit_tiny",
            device="cpu",
            allow_random_weights=True,
            feature_cache_dir=str(cache_dir),
        )
        encoder.encode_images(image_paths)
        assert not os.path.exists(cache_dir) or not list(cache_dir.glob("*.npy"))
