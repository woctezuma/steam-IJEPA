import numpy as np
import pytest
import torch
from PIL import Image

from steam_ijepa.encoder import IJEPAEncoder
from steam_ijepa.vit import build_vit


@pytest.fixture(scope="module")
def encoder():
    return IJEPAEncoder(arch="vit_tiny", device="cpu", allow_random_weights=True)


@pytest.fixture
def sample_image(tmp_path):
    path = tmp_path / "test.jpg"
    img = Image.new("RGB", (600, 900), color=(120, 60, 200))
    img.save(path)
    return str(path)


@pytest.fixture
def tiny_checkpoint(tmp_path):
    path = tmp_path / "tiny.pth.tar"
    model = build_vit("vit_tiny")
    torch.save({"encoder": model.state_dict(), "epoch": 1}, path)
    return str(path)


class TestIJEPAEncoder:
    def test_encode_image_shape(self, encoder, sample_image):
        features = encoder.encode_image(sample_image)
        assert isinstance(features, np.ndarray)
        assert features.ndim == 1
        assert features.shape[0] == encoder.feature_dim == 192

    def test_encode_images_batch(self, encoder, tmp_path):
        paths = []
        for i, color in enumerate([(255, 0, 0), (0, 255, 0), (0, 0, 255)]):
            p = tmp_path / f"img{i}.jpg"
            Image.new("RGB", (600, 900), color=color).save(p)
            paths.append(str(p))
        features = encoder.encode_images(paths)
        assert features.ndim == 2
        assert features.shape == (3, 192)

    def test_encode_images_empty(self, encoder):
        features = encoder.encode_images([])
        assert features.shape == (0, 192)

    def test_batch_matches_single(self, encoder, sample_image):
        single = encoder.encode_image(sample_image)
        batched = encoder.encode_images([sample_image], batch_size=1)[0]
        assert np.allclose(single, batched, atol=1e-6)

    def test_identical_images_similar(self, encoder, tmp_path):
        p1 = tmp_path / "a.jpg"
        p2 = tmp_path / "b.jpg"
        Image.new("RGB", (600, 900), color=(10, 20, 30)).save(p1)
        Image.new("RGB", (600, 900), color=(10, 20, 30)).save(p2)
        f = encoder.encode_images([str(p1), str(p2)])
        dot = float(np.dot(f[0], f[1]) / (np.linalg.norm(f[0]) * np.linalg.norm(f[1])))
        assert dot > 0.99


class TestInitValidation:
    def test_unknown_arch(self):
        with pytest.raises(ValueError, match="Unknown arch"):
            IJEPAEncoder(arch="vit_huge_2", allow_random_weights=True)

    def test_missing_model_path(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            IJEPAEncoder(model_path=str(tmp_path / "nope.pth"))

    def test_no_weights_source(self):
        with pytest.raises(ValueError, match="No checkpoint available"):
            IJEPAEncoder(weights_cache_dir=None)


class TestCheckpointLoading:
    def test_loads_official_format(self, tiny_checkpoint, sample_image):
        encoder = IJEPAEncoder(model_path=tiny_checkpoint, arch="vit_tiny", device="cpu")
        features = encoder.encode_image(sample_image)
        assert features.shape == (192,)
        assert np.isfinite(features).all()

    def test_features_are_mean_pooled_patch_tokens(self, tiny_checkpoint, sample_image):
        encoder = IJEPAEncoder(model_path=tiny_checkpoint, arch="vit_tiny", device="cpu")
        reference = build_vit("vit_tiny")
        reference.load_state_dict(torch.load(tiny_checkpoint, weights_only=True)["encoder"])
        reference.eval()
        with Image.open(sample_image) as image:
            tensor = encoder.transform(image.convert("RGB")).unsqueeze(0)
        with torch.no_grad():
            expected = reference.forward_features(tensor).mean(dim=1)[0].numpy()
        assert np.allclose(encoder.encode_image(sample_image), expected, atol=1e-5)

    def test_deterministic_across_instances(self, tiny_checkpoint, sample_image):
        first = IJEPAEncoder(model_path=tiny_checkpoint, arch="vit_tiny", device="cpu")
        second = IJEPAEncoder(model_path=tiny_checkpoint, arch="vit_tiny", device="cpu")
        assert np.allclose(
            first.encode_image(sample_image), second.encode_image(sample_image), atol=1e-6
        )

    def test_strips_module_prefix(self, tmp_path, tiny_checkpoint, sample_image):
        state = torch.load(tiny_checkpoint, weights_only=True)["encoder"]
        prefixed = {f"module.{name}": value for name, value in state.items()}
        path = tmp_path / "prefixed.pth.tar"
        torch.save({"encoder": prefixed}, path)
        encoder = IJEPAEncoder(model_path=str(path), arch="vit_tiny", device="cpu")
        reference = IJEPAEncoder(model_path=tiny_checkpoint, arch="vit_tiny", device="cpu")
        assert np.allclose(
            encoder.encode_image(sample_image), reference.encode_image(sample_image), atol=1e-6
        )

    def test_accepts_target_encoder_key(self, tmp_path, tiny_checkpoint, sample_image):
        state = torch.load(tiny_checkpoint, weights_only=True)["encoder"]
        path = tmp_path / "target.pth.tar"
        torch.save({"target_encoder": state}, path)
        encoder = IJEPAEncoder(model_path=str(path), arch="vit_tiny", device="cpu")
        assert encoder.encode_image(sample_image).shape == (192,)

    def test_arch_mismatch_raises(self, tiny_checkpoint):
        with pytest.raises(ValueError, match="does not match arch"):
            IJEPAEncoder(model_path=tiny_checkpoint, arch="vit_small", device="cpu")

    def test_missing_keys_raise(self, tmp_path, tiny_checkpoint):
        state = torch.load(tiny_checkpoint, weights_only=True)["encoder"]
        del state["norm.weight"]
        path = tmp_path / "broken.pth.tar"
        torch.save({"encoder": state}, path)
        with pytest.raises(RuntimeError, match="incompatible"):
            IJEPAEncoder(model_path=str(path), arch="vit_tiny", device="cpu")

    def test_garbage_checkpoint_raises(self, tmp_path):
        path = tmp_path / "garbage.pth.tar"
        torch.save({"epoch": 3}, path)
        with pytest.raises(ValueError, match="No encoder weights"):
            IJEPAEncoder(model_path=str(path), arch="vit_tiny", device="cpu")

    def test_image_size_interpolation(self, tiny_checkpoint, tmp_path):
        encoder = IJEPAEncoder(
            model_path=tiny_checkpoint, arch="vit_tiny", device="cpu", image_size=128
        )
        path = tmp_path / "small.jpg"
        Image.new("RGB", (600, 900), color=(120, 60, 200)).save(path)
        features = encoder.encode_image(str(path))
        assert features.shape == (192,)
        assert np.isfinite(features).all()
