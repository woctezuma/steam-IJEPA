"""Opt-in integration test against the official I-JEPA checkpoint.

Disabled by default because the full ViT-g/16 training checkpoint is ~16.5 GB.
Run explicitly with:

    STEAM_IJEPA_RUN_INTEGRATION=1 pytest -m integration
"""

import os

import numpy as np
import pytest
from PIL import Image

from steam_ijepa.encoder import IJEPAEncoder

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("STEAM_IJEPA_RUN_INTEGRATION") != "1",
        reason="set STEAM_IJEPA_RUN_INTEGRATION=1 to download the official checkpoint (~16.5 GB)",
    ),
]


def test_official_checkpoint_loads_and_encodes(tmp_path):
    encoder = IJEPAEncoder(device="cpu", weights_cache_dir=str(tmp_path))
    assert encoder.feature_dim == 1408
    image_path = tmp_path / "banner.jpg"
    Image.new("RGB", (600, 900), color=(120, 60, 200)).save(image_path)
    features = encoder.encode_image(str(image_path))
    assert features.shape == (1408,)
    assert np.isfinite(features).all()
    assert np.linalg.norm(features) > 0
