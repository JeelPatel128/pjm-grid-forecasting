"""Thin client for PJM's public Data Miner 2 API.

Access strategy: the Data Miner 2 website serves an anonymous guest
subscription key to every visitor in its public settings.json. We fetch
that key at runtime (never hardcoded, PJM can rotate it) and use it with
polite pacing. This is the same access path a browser session uses, and
it is also what the gridstatus library accepts as its api_key. For any
range this API refuses, the documented fallback is a manual CSV export
from dataminer2.pjm.com dropped into data/raw/pjm/.
"""
import logging
import time

import requests

log = logging.getLogger(__name__)

class BadRequestError(Exception):
    """PJM rejected the query (invalid filter, archived-data rules)."""


SETTINGS_URL = "https://dataminer2.pjm.com/config/settings.json"
BASE_URL = "https://api.pjm.com/api/v1"
PAGE_SIZE = 50000
SLEEP_BETWEEN_REQUESTS = 0.6


class PJMClient:
    def __init__(self):
        self._key = None

    @property
    def key(self) -> str:
        if self._key is None:
            resp = requests.get(SETTINGS_URL, timeout=30)
            resp.raise_for_status()
            self._key = resp.json()["subscriptionKey"]
            log.info("obtained PJM guest subscription key from Data Miner 2 settings")
        return self._key

    def fetch(self, endpoint: str, params: dict, max_retries: int = 5) -> list[dict]:
        """Fetch all pages for one filtered query. Returns list of row dicts."""
        rows: list[dict] = []
        start_row = 1
        while True:
            q = dict(params, rowCount=PAGE_SIZE, startRow=start_row)
            attempt = 0
            while True:
                try:
                    resp = requests.get(
                        f"{BASE_URL}/{endpoint}",
                        params=q,
                        headers={"Ocp-Apim-Subscription-Key": self.key},
                        timeout=180,
                    )
                    if resp.status_code == 400:
                        # client error: do not retry, surface PJM's message
                        raise BadRequestError(resp.text[:500])
                    if resp.status_code == 429 or resp.status_code >= 500:
                        raise requests.HTTPError(f"HTTP {resp.status_code}")
                    resp.raise_for_status()
                    payload = resp.json()
                    break
                except (requests.RequestException, ValueError) as exc:
                    attempt += 1
                    if attempt > max_retries:
                        raise
                    wait = min(60, 2**attempt * 2)
                    log.warning("%s attempt %d failed (%s), retrying in %ds", endpoint, attempt, exc, wait)
                    time.sleep(wait)
            items = payload.get("items", [])
            rows.extend(items)
            total = payload.get("totalRows", len(rows))
            if len(items) < PAGE_SIZE or len(rows) >= total:
                break
            start_row += PAGE_SIZE
            time.sleep(SLEEP_BETWEEN_REQUESTS)
        time.sleep(SLEEP_BETWEEN_REQUESTS)
        return rows
