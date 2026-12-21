import os
from unittest.mock import MagicMock, patch

import pytest

from steam_ijepa.steam_api import GameInfo, SteamBannerFetcher


@pytest.fixture
def fetcher():
    return SteamBannerFetcher(request_delay=0)


class TestBannerUrl:
    def test_banner_url_format(self, fetcher):
        url = fetcher.get_banner_url(730)
        assert url == "https://shared.akamai.steamstatic.com/store_item_assets/steam/apps/730/library_600x900.jpg"

    def test_header_banner_url(self, fetcher):
        url = fetcher.get_banner_url(730, banner_type="header")
        assert url == "https://shared.akamai.steamstatic.com/store_item_assets/steam/apps/730/header.jpg"

    def test_default_banner_type(self):
        fetcher = SteamBannerFetcher(request_delay=0, banner_type="header")
        assert fetcher.get_banner_url(730).endswith("/apps/730/header.jpg")

    def test_invalid_banner_type(self, fetcher):
        with pytest.raises(ValueError, match="Unknown banner_type"):
            fetcher.get_banner_url(730, banner_type="huge")
        with pytest.raises(ValueError, match="Unknown banner_type"):
            SteamBannerFetcher(banner_type="huge")


class TestGetGameInfo:
    def test_parses_response(self, fetcher):
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "730": {
                "success": True,
                "data": {"name": "Counter-Strike 2", "header_image": "https://example.com/cs2.jpg"},
            }
        }
        mock_response.raise_for_status = MagicMock()
        with patch.object(fetcher.session, "get", return_value=mock_response):
            info = fetcher.get_game_info(730)
        assert isinstance(info, GameInfo)
        assert info.app_id == 730
        assert info.name == "Counter-Strike 2"
        assert info.header_image_url == "https://example.com/cs2.jpg"

    def test_raises_on_failure(self, fetcher):
        mock_response = MagicMock()
        mock_response.json.return_value = {"999": {"success": False}}
        mock_response.raise_for_status = MagicMock()
        with (
            patch.object(fetcher.session, "get", return_value=mock_response),
            pytest.raises(ValueError),
        ):
            fetcher.get_game_info(999)


class TestDownloadBanner:
    def test_downloads_and_caches(self, fetcher, tmp_path):
        mock_response = MagicMock()
        mock_response.content = b"fake-image-bytes"
        mock_response.raise_for_status = MagicMock()
        with patch.object(fetcher.session, "get", return_value=mock_response):
            path = fetcher.download_banner(730, str(tmp_path))
            assert os.path.exists(path)
            with open(path, "rb") as f:
                assert f.read() == b"fake-image-bytes"
            # Second call should not re-download
            with patch.object(fetcher.session, "get", side_effect=AssertionError("should not fetch")):
                path2 = fetcher.download_banner(730, str(tmp_path))
            assert path2 == path

    def test_banner_types_do_not_collide(self, fetcher, tmp_path):
        mock_response = MagicMock()
        mock_response.content = b"fake-image-bytes"
        mock_response.raise_for_status = MagicMock()
        with patch.object(fetcher.session, "get", return_value=mock_response) as mock_get:
            vertical = fetcher.download_banner(730, str(tmp_path), banner_type="vertical")
            header = fetcher.download_banner(730, str(tmp_path), banner_type="header")
        assert vertical != header
        assert vertical.endswith("730_vertical.jpg")
        assert header.endswith("730_header.jpg")
        assert mock_get.call_count == 2
        assert mock_get.call_args_list[0].args[0].endswith("library_600x900.jpg")
        assert mock_get.call_args_list[1].args[0].endswith("header.jpg")
