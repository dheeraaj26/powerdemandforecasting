"""
Utility script to inspect columns and summary info across raw and processed datasets.
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent

raw_weather = ROOT / "data" / "raw" / "weather.csv"
raw_power = ROOT / "data" / "raw" / "power.csv"
final_data = ROOT / "data" / "processed" / "final_dataset.csv"
eng_data = ROOT / "data" / "processed" / "engineered_dataset.csv"

print("=" * 60)
print("DATASET COLUMNS INSPECTOR")
print("=" * 60)

if raw_weather.is_file():
    weather = pd.read_csv(raw_weather)
    print("\n[+] Raw Weather Columns:", weather.columns.tolist())
else:
    print("\n[-] Raw Weather: data/raw/weather.csv not present (using processed data)")

if raw_power.is_file():
    power = pd.read_csv(raw_power)
    print("\n[+] Raw Power Columns:", power.columns.tolist())
else:
    print("[-] Raw Power: data/raw/power.csv not present (using processed data)")

if final_data.is_file():
    df_final = pd.read_csv(final_data)
    print(f"\n[+] Final Processed Dataset ({df_final.shape[0]:,} rows, {df_final.shape[1]} cols):")
    print(df_final.columns.tolist())

if eng_data.is_file():
    df_eng = pd.read_csv(eng_data)
    print(f"\n[+] Engineered Dataset ({df_eng.shape[0]:,} rows, {df_eng.shape[1]} cols):")
    print(df_eng.columns.tolist())

print("\n" + "=" * 60)