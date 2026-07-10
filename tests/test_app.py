"""Smoke-test every Streamlit page against the live local database:
each page must render without raising."""
import pathlib

import pytest
from streamlit.testing.v1 import AppTest

APP_DIR = pathlib.Path(__file__).resolve().parents[1] / "app"

PAGES = [
    APP_DIR / "Home.py",
    APP_DIR / "pages" / "1_Forecast.py",
    APP_DIR / "pages" / "2_Spike_Risk.py",
    APP_DIR / "pages" / "3_Anatomy.py",
    APP_DIR / "pages" / "4_Case_Study.py",
]


@pytest.mark.parametrize("page", PAGES, ids=[p.stem for p in PAGES])
def test_page_renders(page):
    at = AppTest.from_file(str(page), default_timeout=120)
    at.run()
    assert not at.exception, f"{page.name} raised: {at.exception}"
