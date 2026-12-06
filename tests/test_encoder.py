import numpy as np
import pytest
from PIL import Image

from steam_ijepa.encoder import IJEPAEncoder


@pytest.fixture(scope="module")
def encoder():
    return IJEPAEncoder(device="cpu")


@pytest.fixture
def sample_image(tmp_path):
    path = tmp_path / "test.jpg"
    img = Image.new("RGB", (600, 900), color=(120, 60, 200))
    img.save(path)
    return str(path)


class TestIJEPAEncoder:
    def test_encode_image_shape(self, encoder, sample_image):
        features = encoder.encode_image(sample_image)
        assert isinstance(features, np.ndarray)
        assert features.ndim == 1
        assert features.shape[0] > 0

    def test_encode_images_batch(self, encoder, tmp_path):
        paths = []
        for i, color in enumerate([(255, 0, 0), (0, 255, 0), (0, 0, 255)]):
            p = tmp_path / f"img{i}.jpg"
            Image.new("RGB", (600, 900), color=color).save(p)
            paths.append(str(p))
        features = encoder.encode_images(paths)
        assert features.ndim == 2
        assert features.shape[0] == 3
        assert features.shape[1] > 0

    def test_identical_images_similar(self, encoder, tmp_path):
        p1 = tmp_path / "a.jpg"
        p2 = tmp_path / "b.jpg"
        Image.new("RGB", (600, 900), color=(10, 20, 30)).save(p1)
        Image.new("RGB", (600, 900), color=(10, 20, 30)).save(p2)
        f = encoder.encode_images([str(p1), str(p2)])
        dot = float(np.dot(f[0], f[1]) / (np.linalg.norm(f[0]) * np.linalg.norm(f[1])))
        assert dot > 0.99
