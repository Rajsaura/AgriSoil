"""Fetch daily weather and FAO-56 ET0 from the Open-Meteo Archive API.

Reads the active region and its districts from ``configs/regions.yaml``,
fetches historical daily weather variables for each district with retries,
and saves the combined dataset to ``data/raw/western_up_weather.csv``.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd
import requests
import yaml
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "regions.yaml"
OUTPUT_PATH = PROJECT_ROOT / "data" / "raw" / "western_up_weather.csv"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

DEFAULT_START_DATE = "2024-01-01"
DEFAULT_END_DATE = "2026-12-01"
TIMEZONE = "Asia/Kolkata"

COLUMN_MAP = {
    "time": "timestamp",
    "temperature_2m_mean": "temp_c",
    "precipitation_sum": "rainfall_mm",
    "et0_fao_evapotranspiration": "et0_mm",
    "wind_speed_10m_max": "wind_speed_kmh",
}

OUTPUT_COLUMNS = [
    "timestamp",
    "district_id",
    "district_name",
    "cgwb_status",
    "temp_c",
    "rainfall_mm",
    "et0_mm",
    "wind_speed_kmh",
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_region_config(config_path: Path = CONFIG_PATH) -> tuple[str, list[dict]]:
    """Load the active region name and district metadata from regions.yaml."""
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)

    if not isinstance(config, dict) or "active_region" not in config:
        raise ValueError("Invalid regions.yaml: missing 'active_region' key.")

    active_region = config["active_region"]
    regions = config.get("regions", {})
    if active_region not in regions:
        raise KeyError(
            f"Active region '{active_region}' not found in 'regions' ({list(regions.keys())})."
        )

    districts = regions[active_region].get("districts", [])
    if not districts:
        raise ValueError(f"No districts configured for region '{active_region}'.")

    return active_region, districts


def build_retry_session(retries: int = 4, backoff_factor: float = 1.5) -> requests.Session:
    """Create a requests.Session configured with exponential backoff retries."""
    retry_strategy = Retry(
        total=retries,
        connect=retries,
        read=retries,
        status=retries,
        backoff_factor=backoff_factor,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session = requests.Session()
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def fetch_district_weather(
    district: dict,
    session: requests.Session,
    start_date: str = DEFAULT_START_DATE,
    end_date: str = DEFAULT_END_DATE,
    timeout: int = 30,
) -> pd.DataFrame:
    """Fetch daily weather and FAO-56 ET0 for a single district."""
    params = {
        "latitude": district["lat"],
        "longitude": district["lon"],
        "start_date": start_date,
        "end_date": end_date,
        "daily": [
            "temperature_2m_mean",
            "precipitation_sum",
            "et0_fao_evapotranspiration",
            "wind_speed_10m_max",
        ],
        "timezone": TIMEZONE,
    }

    try:
        response = session.get(ARCHIVE_URL, params=params, timeout=timeout)
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Open-Meteo request failed for {district['name']} ({district['id']}): {exc}"
        ) from exc

    if payload.get("error"):
        raise RuntimeError(
            f"Open-Meteo API error for {district['name']}: {payload.get('reason', 'unknown')}"
        )

    daily_data = payload.get("daily")
    if not daily_data or "time" not in daily_data:
        raise ValueError(f"Missing 'daily' weather payload for {district['name']}.")

    df = pd.DataFrame(daily_data).rename(columns=COLUMN_MAP)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["district_id"] = district["id"]
    df["district_name"] = district["name"]
    df["cgwb_status"] = district["cgwb_status"]

    return df[OUTPUT_COLUMNS]


def fetch_all_weather(
    config_path: Path = CONFIG_PATH,
    output_path: Path = OUTPUT_PATH,
    start_date: str = DEFAULT_START_DATE,
    end_date: str = DEFAULT_END_DATE,
    request_delay_sec: float = 0.3,
) -> pd.DataFrame:
    """Fetch weather for every district in the active region and write to CSV."""
    active_region, districts = load_region_config(config_path)
    logger.info(
        "Loaded region '%s' with %d districts (%s to %s, tz=%s).",
        active_region,
        len(districts),
        start_date,
        end_date,
        TIMEZONE,
    )

    frames: list[pd.DataFrame] = []
    with build_retry_session() as session:
        for idx, district in enumerate(districts):
            logger.info(
                "[%d/%d] Fetching weather + ET0 for %s (lat=%.4f, lon=%.4f)...",
                idx + 1,
                len(districts),
                district["name"],
                district["lat"],
                district["lon"],
            )
            district_df = fetch_district_weather(
                district=district,
                session=session,
                start_date=start_date,
                end_date=end_date,
            )
            frames.append(district_df)
            logger.info("  -> %d rows fetched for %s.", len(district_df), district["name"])

            if idx < len(districts) - 1 and request_delay_sec > 0:
                time.sleep(request_delay_sec)

    combined = (
        pd.concat(frames, ignore_index=True)
        .sort_values(["district_id", "timestamp"])
        .reset_index(drop=True)
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_path, index=False, date_format="%Y-%m-%d")
    logger.info("Saved combined dataset to %s", output_path)
    return combined


def main() -> None:
    """Run Phase 1 weather ingestion and print verification diagnostics."""
    df = fetch_all_weather()

    print("\n=== VERIFICATION SUMMARY ===")
    print(f"Output path : {OUTPUT_PATH}")
    print(f"df.shape    : {df.shape}")
    print(f"Date range  : {df['timestamp'].min().date()} to {df['timestamp'].max().date()}")
    print(f"Districts   : {df['district_id'].nunique()}")
    print("\ndf.head():")
    print(df.head().to_string(index=False))
    print("\nNull count per column:")
    print(df.isna().sum().to_string())


if __name__ == "__main__":
    main()
