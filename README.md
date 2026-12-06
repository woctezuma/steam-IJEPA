# Steam I-JEPA: match banners with Meta AI's I-JEPA

This repository contains Python code to retrieve Steam games with similar store banners, using Meta AI's [**I**mage-based **J**oint-**E**mbedding **P**redictive **A**rchitecture][fb-ijepa-code] (I-JEPA).

Image similarity is assessed by the cosine similarity between image features encoded by I-JEPA.

![Similar vertical banners][wiki-cover]

## Installation

```bash
pip install -e ".[dev]"
```

## Usage

### Download banners

```bash
python scripts/fetch_banners.py --app-ids 730 570 440 --output-dir data/banners
```

### Run the demo

```bash
steam-ijepa-demo --query 730 --k 5
```

Or programmatically:

```python
from steam_ijepa import IJEPAEncoder, SteamBannerFetcher, cosine_similarity_matrix, top_k_matches

fetcher = SteamBannerFetcher()
games = fetcher.fetch_games([730, 570, 440])
paths = [fetcher.download_banner(g.app_id, "data/banners") for g in games]

encoder = IJEPAEncoder()
features = encoder.encode_images(paths)
similarity = cosine_similarity_matrix(features)

matches = top_k_matches(similarity, query_index=0, k=3)
```

### Notebook

See [notebooks/demo.ipynb](notebooks/demo.ipynb) for an interactive demo.

## Development

```bash
pip install -e ".[dev]"
ruff check src tests
pytest -v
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
