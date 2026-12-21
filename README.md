# Steam I-JEPA: match banners with Meta AI's I-JEPA

This repository contains Python code to retrieve Steam games with similar store banners, using Meta AI's [**I**mage-based **J**oint-**E**mbedding **P**redictive **A**rchitecture][fb-ijepa-code] (I-JEPA).

Image similarity is assessed by the cosine similarity between image features encoded by I-JEPA. The encoder loads an official I-JEPA checkpoint and mean-pools the final patch tokens (I-JEPA ViTs have no CLS token).

![Similar vertical banners][wiki-cover]

## Installation

```bash
pip install -e ".[dev]"
```

## Model weights

By default, the encoder downloads the official **ViT-g/16** I-JEPA checkpoint (ImageNet-22K, 224px) on first use. The full training checkpoint is **~16.5 GB** and is cached in `~/.cache/steam_ijepa/`. To use a local copy instead:

```python
from steam_ijepa import IJEPAEncoder

encoder = IJEPAEncoder(model_path="/path/to/IN22K-vit.g.16-600e.pth.tar")
```

Download or loading problems raise an error; random weights are only used when `allow_random_weights=True` is passed explicitly (intended for tests).

## Usage

### Download banners

```bash
python scripts/fetch_banners.py --app-ids 730 570 440 --output-dir data/banners
```

Use `--banner-type header` for horizontal capsules instead of the default vertical ones (`vertical`).

### Run the demo

```bash
steam-ijepa-demo --query 730 --k 5
```

Options include `--model-path`, `--arch`, `--banner-type`, `--cache-dir` and `--no-cache`.

Encoded features are cached on disk (keyed by checkpoint and image content) in `~/.cache/steam_ijepa/features/`, so subsequent runs skip the forward pass. Disable with `--no-cache`.

Or programmatically:

```python
from steam_ijepa import IJEPAEncoder, SteamBannerFetcher, cosine_similarity_matrix, top_k_matches

fetcher = SteamBannerFetcher(banner_type="vertical")
games = fetcher.fetch_games([730, 570, 440])
paths = [fetcher.download_banner(g.app_id, "data/banners") for g in games]

encoder = IJEPAEncoder(feature_cache_dir="data/features")
features = encoder.encode_images(paths)
similarity = cosine_similarity_matrix(features)

matches = top_k_matches(similarity, query_index=0, k=3)
```

### Notebook

See [notebooks/demo.ipynb](notebooks/demo.ipynb) for an interactive demo.

## Development

```bash
pip install -e ".[dev]"
ruff check src tests scripts
pytest -v
```

Unit tests use a tiny randomly-initialized architecture and local checkpoints, so they need no network access. An opt-in integration test verifies that the official checkpoint loads and encodes correctly (downloads ~16.5 GB):

```bash
STEAM_IJEPA_RUN_INTEGRATION=1 pytest -m integration
```

## References

-   Meta AI's I-JEPA:
    - [Official blog post][fb-ijepa-blog]
    - [Official Github repository][fb-ijepa-code]
    - [Assran, Mahmoud, et al. *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture*. CVPR 2023.][fb-ijepa-paper] 

<!-- Definitions -->

[wiki-cover]: <https://github.com/woctezuma/steam-IJEPA/wiki/img/illustration.jpg>

[fb-ijepa-blog]: <https://ai.meta.com/blog/yann-lecun-ai-model-i-jepa/>
[fb-ijepa-code]: <https://github.com/facebookresearch/ijepa>
[fb-ijepa-paper]: <https://arxiv.org/abs/2301.08243>
