"""Fetch Steam game banner images via the public Steam Store API."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

import requests

STEAM_CDN_BASE = "https://shared.akamai.steamstatic.com/store_item_assets/steam"
APP_DETAILS_URL = "https://store.steampowered.com/api/appdetails"

BANNER_PATHS = {
    "vertical": "library_600x900.jpg",
    "header": "header.jpg",
}


@dataclass
class GameInfo:
    app_id: int
    name: str
    header_image_url: str


class SteamBannerFetcher:
    """Fetch game metadata and banner (header) images from the Steam Store."""

    def __init__(
        self,
        session: requests.Session | None = None,
        request_delay: float = 0.5,
        banner_type: str = "vertical",
    ):
        if banner_type not in BANNER_PATHS:
            raise ValueError(f"Unknown banner_type {banner_type!r}; choose from {sorted(BANNER_PATHS)}")
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": "steam-ijepa/0.1"})
        self.request_delay = request_delay
        self.banner_type = banner_type

    def get_game_info(self, app_id: int) -> GameInfo:
        """Fetch name and header image URL for a Steam app."""
        params = {"appids": app_id, "filters": "basic"}
        response = self.session.get(APP_DETAILS_URL, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()
        entry = data.get(str(app_id))
        if not entry or not entry.get("success"):
            raise ValueError(f"Steam API returned no data for app_id={app_id}")
        basic = entry["data"]
        return GameInfo(
            app_id=app_id,
            name=basic.get("name", f"app_{app_id}"),
            header_image_url=basic["header_image"],
        )

    def get_banner_url(self, app_id: int, banner_type: str | None = None) -> str:
        """Return the CDN URL of an app's banner for the given banner type."""
        banner_type = banner_type or self.banner_type
        if banner_type not in BANNER_PATHS:
            raise ValueError(f"Unknown banner_type {banner_type!r}; choose from {sorted(BANNER_PATHS)}")
        return f"{STEAM_CDN_BASE}/apps/{app_id}/{BANNER_PATHS[banner_type]}"

    def download_banner(
        self,
        app_id: int,
        output_dir: str,
        overwrite: bool = False,
        banner_type: str | None = None,
    ) -> str:
        """Download the banner image for an app and return the local file path."""
        banner_type = banner_type or self.banner_type
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, f"{app_id}_{banner_type}.jpg")
        if os.path.exists(path) and not overwrite:
            return path
        url = self.get_banner_url(app_id, banner_type)
        response = self.session.get(url, timeout=60)
        response.raise_for_status()
        with open(path, "wb") as f:
            f.write(response.content)
        return path

    def fetch_games(self, app_ids: list[int]) -> list[GameInfo]:
        """Fetch metadata for a list of app IDs with polite rate limiting."""
        games = []
        for app_id in app_ids:
            games.append(self.get_game_info(app_id))
            time.sleep(self.request_delay)
        return games
