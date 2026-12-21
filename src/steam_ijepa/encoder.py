"""I-JEPA image encoder wrapper.

Loads an official I-JEPA Vision Transformer checkpoint and extracts image
features used for similarity comparison. I-JEPA encoders have no CLS token,
so features are the mean of the final patch tokens.

By default the official ViT-g/16 checkpoint (ImageNet-22K, 224px) is
downloaded on first use. Note that the full training checkpoint is large
(~16.5 GB); pass ``model_path`` to reuse a local copy. Any download or
loading problem raises an error unless ``allow_random_weights=True`` is set
explicitly, which is intended for tests only.
"""

from __future__ import annotations

import hashlib
import math
import os
import pickle
import warnings

import numpy as np
import requests
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from steam_ijepa.vit import ARCH_CONFIGS, build_vit

DEFAULT_MODEL_URL = "https://dl.fbaipublicfiles.com/ijepa/IN22K-vit.g.16-600e.pth.tar"
DEFAULT_ARCH = "vit_giant"
DEFAULT_PATCH_SIZE = 16
DEFAULT_WEIGHTS_CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "steam_ijepa")


def _load_checkpoint_file(path: str) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, RuntimeError, EOFError):
        return torch.load(path, map_location="cpu", weights_only=False)


def _download(url: str, dest: str) -> None:
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    partial = dest + ".part"
    try:
        with requests.get(url, stream=True, timeout=60) as response:
            response.raise_for_status()
            total = int(response.headers.get("content-length", 0))
            with open(partial, "wb") as file, tqdm(
                total=total, unit="B", unit_scale=True, desc=os.path.basename(dest)
            ) as progress:
                for chunk in response.iter_content(chunk_size=1 << 20):
                    file.write(chunk)
                    progress.update(len(chunk))
        os.replace(partial, dest)
    except Exception as error:
        if os.path.exists(partial):
            os.remove(partial)
        raise RuntimeError(f"Failed to download I-JEPA checkpoint from {url}: {error}") from error


def _extract_encoder_state(checkpoint: dict) -> dict[str, torch.Tensor]:
    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint is not a state dict")
    state = checkpoint
    for key in ("encoder", "target_encoder", "model", "state_dict"):
        candidate = checkpoint.get(key)
        if isinstance(candidate, dict):
            state = candidate
            break
    state = {name.removeprefix("module."): value for name, value in state.items()}
    if not state or not all(isinstance(value, torch.Tensor) for value in state.values()):
        raise ValueError("No encoder weights found in checkpoint")
    return state


class _ImageDataset(Dataset):
    def __init__(self, paths: list[str], transform: transforms.Compose):
        self.paths = paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB"))


class IJEPAEncoder:
    """Encode images into feature vectors using an I-JEPA ViT backbone."""

    def __init__(
        self,
        model_path: str | None = None,
        device: str | None = None,
        image_size: int = 224,
        arch: str = DEFAULT_ARCH,
        patch_size: int = DEFAULT_PATCH_SIZE,
        weights_cache_dir: str | None = DEFAULT_WEIGHTS_CACHE_DIR,
        feature_cache_dir: str | None = None,
        allow_random_weights: bool = False,
        batch_size: int = 8,
    ):
        if arch not in ARCH_CONFIGS:
            raise ValueError(f"Unknown arch {arch!r}; choose from {sorted(ARCH_CONFIGS)}")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.image_size = image_size
        self.arch = arch
        self.patch_size = patch_size
        self.batch_size = batch_size
        self.feature_cache_dir = feature_cache_dir
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        checkpoint_path = self._resolve_checkpoint_path(model_path, weights_cache_dir, allow_random_weights)
        self.model, self._weights_key = self._load_model(checkpoint_path)
        self.model.eval()

    @property
    def feature_dim(self) -> int:
        return self.model.embed_dim

    def _resolve_checkpoint_path(
        self,
        model_path: str | None,
        weights_cache_dir: str | None,
        allow_random_weights: bool,
    ) -> str | None:
        if model_path is not None:
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"I-JEPA checkpoint not found: {model_path}")
            return model_path
        if allow_random_weights:
            warnings.warn(
                "Using randomly initialized weights; features are meaningless. "
                "For real use, provide the official I-JEPA checkpoint.",
                stacklevel=2,
            )
            return None
        if weights_cache_dir is None:
            raise ValueError(
                "No checkpoint available: set model_path, weights_cache_dir, "
                "or allow_random_weights=True for testing."
            )
        path = os.path.join(weights_cache_dir, DEFAULT_MODEL_URL.rsplit("/", 1)[-1])
        if not os.path.exists(path):
            _download(DEFAULT_MODEL_URL, path)
        return path

    def _load_model(self, checkpoint_path: str | None):
        if checkpoint_path is None:
            model = build_vit(self.arch, img_size=self.image_size, patch_size=self.patch_size)
            return model.to(self.device), None
        checkpoint = _load_checkpoint_file(checkpoint_path)
        state = _extract_encoder_state(checkpoint)
        img_size = self.image_size
        pos_embed = state.get("pos_embed")
        if isinstance(pos_embed, torch.Tensor) and pos_embed.ndim == 3:
            num_patches = pos_embed.shape[1]
            grid_size = int(math.sqrt(num_patches))
            if grid_size * grid_size != num_patches:
                raise ValueError(f"Unexpected pos_embed shape in checkpoint: {pos_embed.shape}")
            img_size = grid_size * self.patch_size
            expected_dim = int(ARCH_CONFIGS[self.arch]["embed_dim"])
            if pos_embed.shape[-1] != expected_dim:
                raise ValueError(
                    f"Checkpoint embed_dim {pos_embed.shape[-1]} does not match arch "
                    f"{self.arch!r} ({expected_dim}); pass the matching arch."
                )
        model = build_vit(self.arch, img_size=img_size, patch_size=self.patch_size)
        try:
            model.load_state_dict(state, strict=True)
        except RuntimeError as error:
            raise RuntimeError(
                f"Checkpoint {checkpoint_path} is incompatible with arch {self.arch!r}: {error}"
            ) from error
        modified = int(os.path.getmtime(checkpoint_path))
        weights_key = f"{self.arch}/p{self.patch_size}/{os.path.abspath(checkpoint_path)}:{modified}"
        return model.to(self.device), weights_key

    def _encode_batch(self, tensor: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            tokens = self.model.forward_features(tensor.to(self.device))
            features = tokens.mean(dim=1)
        return features.cpu().numpy()

    def _cache_path(self, image_path: str) -> str | None:
        if self.feature_cache_dir is None or self._weights_key is None:
            return None
        digest = hashlib.sha256()
        digest.update(self._weights_key.encode())
        digest.update(str(self.image_size).encode())
        with open(image_path, "rb") as file:
            digest.update(file.read())
        name = digest.hexdigest()[:32] + ".npy"
        return os.path.join(self.feature_cache_dir, name)

    def encode_image(self, image_path: str) -> np.ndarray:
        """Encode a single image file into a 1D feature vector."""
        return self.encode_images([image_path])[0]

    def encode_images(self, image_paths: list[str], batch_size: int | None = None) -> np.ndarray:
        """Encode a list of images into an (n, d) feature matrix.

        When ``feature_cache_dir`` is set and real checkpoint weights are
        used, per-image vectors are cached on disk keyed by checkpoint and
        image content, so repeated runs skip the forward pass.
        """
        if not image_paths:
            return np.empty((0, self.feature_dim))
        batch_size = batch_size or self.batch_size
        features: list[np.ndarray | None] = [None] * len(image_paths)
        cache_paths = [self._cache_path(path) for path in image_paths]
        missing_paths: list[str] = []
        missing_positions: list[int] = []
        for index, path in enumerate(image_paths):
            cache_path = cache_paths[index]
            if cache_path is not None and os.path.exists(cache_path):
                features[index] = np.load(cache_path)
            else:
                missing_paths.append(path)
                missing_positions.append(index)
        if missing_paths:
            dataset = _ImageDataset(missing_paths, self.transform)
            loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
            encoded = []
            for batch in loader:
                encoded.append(self._encode_batch(batch))
            matrix = np.vstack(encoded)
            for position, index in enumerate(missing_positions):
                features[index] = matrix[position]
                cache_path = cache_paths[index]
                if cache_path is not None:
                    os.makedirs(self.feature_cache_dir, exist_ok=True)
                    np.save(cache_path, matrix[position])
        if any(feature is None for feature in features):
            raise RuntimeError("Some images were not encoded")
        return np.stack(features)
