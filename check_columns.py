import pandas as pd

weather = pd.read_csv("data/raw/weather.csv")

print("=" * 50)
print("WEATHER COLUMNS")
print("=" * 50)
print(weather.columns.tolist())

print("\n")

power = pd.read_csv("data/raw/power.csv")

print("=" * 50)
print("POWER COLUMNS")
print("=" * 50)
print(power.columns.tolist())