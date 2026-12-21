"""CLI script to download Steam banners for a list of app IDs."""

import argparse

from steam_ijepa.steam_api import BANNER_PATHS, SteamBannerFetcher

DEFAULT_APP_IDS = [730, 570, 440, 105600, 292030, 1085660, 413150, 271590]


def main():
    parser = argparse.ArgumentParser(description="Download Steam banners")
    parser.add_argument("--app-ids", type=int, nargs="+", default=DEFAULT_APP_IDS)
    parser.add_argument("--output-dir", default="data/banners")
    parser.add_argument("--banner-type", choices=sorted(BANNER_PATHS), default="vertical")
    args = parser.parse_args()

    fetcher = SteamBannerFetcher(banner_type=args.banner_type)
    for app_id in args.app_ids:
        path = fetcher.download_banner(app_id, args.output_dir)
        print(f"Saved {app_id} -> {path}")


if __name__ == "__main__":
    main()
