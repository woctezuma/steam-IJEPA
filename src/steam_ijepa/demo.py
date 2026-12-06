"""Demo: given one Steam game, find the top-k most similar banners."""

from __future__ import annotations

import argparse
import tempfile

from steam_ijepa.encoder import IJEPAEncoder
from steam_ijepa.similarity import cosine_similarity_matrix, top_k_matches
from steam_ijepa.steam_api import SteamBannerFetcher

DEFAULT_APP_IDS = [730, 570, 440, 105600, 292030, 1085660, 413150, 271590]


def run_demo(app_ids: list[int], query_app_id: int, k: int = 5, output_dir: str | None = None):
    """Download banners, encode them, and print the top-k matches for the query game."""
    output_dir = output_dir or tempfile.mkdtemp(prefix="steam_ijepa_")
    fetcher = SteamBannerFetcher()
    encoder = IJEPAEncoder()

    games = fetcher.fetch_games(app_ids)
    paths = [fetcher.download_banner(g.app_id, output_dir) for g in games]

    features = encoder.encode_images(paths)
    similarity = cosine_similarity_matrix(features)

    query_index = next(i for i, g in enumerate(games) if g.app_id == query_app_id)
    matches = top_k_matches(similarity, query_index, k=k)

    print(f"Query: {games[query_index].name} (app_id={query_app_id})")
    print(f"Top-{k} similar banners:")
    for rank, (idx, score) in enumerate(matches, start=1):
        print(f"  {rank}. {games[idx].name} (app_id={games[idx].app_id}) — similarity={score:.4f}")
    return matches


def main():
    parser = argparse.ArgumentParser(description="Steam I-JEPA demo")
    parser.add_argument("--app-ids", type=int, nargs="+", default=DEFAULT_APP_IDS)
    parser.add_argument("--query", type=int, default=730, help="Query app ID")
    parser.add_argument("--k", type=int, default=5, help="Number of matches")
    args = parser.parse_args()
    run_demo(args.app_ids, args.query, args.k)


if __name__ == "__main__":
    main()
