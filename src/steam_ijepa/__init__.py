"""Steam I-JEPA: match Steam game banners with Meta AI's I-JEPA."""

from steam_ijepa.encoder import IJEPAEncoder
from steam_ijepa.similarity import cosine_similarity_matrix, top_k_matches
from steam_ijepa.steam_api import SteamBannerFetcher

__version__ = "0.1.0"

__all__ = [
    "IJEPAEncoder",
    "SteamBannerFetcher",
    "cosine_similarity_matrix",
    "top_k_matches",
]
