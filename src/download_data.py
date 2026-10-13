"""
Data download utility for Maharashtra power-demand forecasting.

Fetches satellite-derived meteorological observations from the NASA POWER API
for the Maharashtra centroid (Lat 19.75, Lon 75.71) and verifies required raw data files.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_RAW_DIR, POWER_RAW_PATH, WEATHER_RAW_PATH

# Maharashtra geographic centroid coordinates
MAHARASHTRA_LAT = 19.7515
MAHARASHTRA_LON = 75.7139

# NASA POWER API endpoint
NASA_POWER_API_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"

# Canonical parameters required by the preprocessing pipeline
WEATHER_PARAMETERS = [
    "T2M",
    "T2M_MAX",
    "T2M_MIN",
    "T2MDEW",
    "U10M",
    "V10M",
    "WS10M",
    "ALLSKY_SFC_SW_DWN",
    "CLOUD_AMT",
]


def check_raw_data_status() -> dict[str, bool]:
    """Verify presence of weather.csv and power.csv in data/raw/."""
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    status = {
        "weather": WEATHER_RAW_PATH.is_file(),
        "power": POWER_RAW_PATH.is_file(),
    }
    return status


def fetch_nasa_power_data(
    start_date: str = "20130101",
    end_date: str = "20260531",
    output_path: Path | None = None,
) -> Path:
    """
    Download daily weather observations from NASA POWER API in CSV format.
    """
    dest = output_path or WEATHER_RAW_PATH
    dest.parent.mkdir(parents=True, exist_ok=True)

    params = {
        "parameters": ",".join(WEATHER_PARAMETERS),
        "community": "RE",
        "longitude": MAHARASHTRA_LON,
        "latitude": MAHARASHTRA_LAT,
        "start": start_date,
        "end": end_date,
        "format": "CSV",
    }

    print(f"[*] Requesting NASA POWER data from {start_date} to {end_date}...")
    response = requests.get(NASA_POWER_API_URL, params=params, timeout=120)
    response.raise_for_status()

    with dest.open("w", encoding="utf-8") as handle:
        handle.write(response.text)

    print(f"[+] Weather dataset saved successfully to: {dest.resolve()}")
    return dest


def print_posoco_instructions() -> None:
    """Print instructions on acquiring historical POSOCO / Grid-India demand records."""
    print("\n" + "=" * 72)
    print("POSOCO / GRID-INDIA POWER DATA INSTRUCTIONS")
    print("=" * 72)
    print("POSOCO daily energy consumption reports are published by Grid-India.")
    print("To update or restore data/raw/power.csv:")
    print("1. Visit https://www.grid-india.in or the POSOCO Daily Reports repository.")
    print("2. Ensure the CSV contains columns: 'yyyymmdd' and 'Maharashtra: EnergyMet'.")
    print(f"3. Place the file at: {POWER_RAW_PATH.resolve()}")
    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check and download raw datasets for Maharashtra Power Demand Forecasting."
    )
    parser.add_argument(
        "--fetch-weather",
        action="store_true",
        help="Download latest weather data from NASA POWER API",
    )
    parser.add_argument(
        "--start-date",
        default="20130101",
        help="Start date YYYYMMDD for NASA POWER fetch",
    )
    parser.add_argument(
        "--end-date",
        default=datetime.now().strftime("%Y%m%d"),
        help="End date YYYYMMDD for NASA POWER fetch",
    )
    args = parser.parse_args()

    status = check_raw_data_status()
    print("=" * 72)
    print("DATA STATUS CHECK")
    print("=" * 72)
    print(f"Weather data (data/raw/weather.csv) : {'Found' if status['weather'] else 'Missing'}")
    print(f"Power data   (data/raw/power.csv)   : {'Found' if status['power'] else 'Missing'}")
    print("=" * 72)

    if args.fetch_weather:
        fetch_nasa_power_data(args.start_date, args.end_date)
    elif not status["weather"] or not status["power"]:
        print("\nNote: Processed datasets (data/processed/final_dataset.csv and")
        print("data/processed/engineered_dataset.csv) are already provided in the repository,")
        print("so model training, evaluation, and dashboard run without needing raw files.")
        print_posoco_instructions()


if __name__ == "__main__":
    main()
