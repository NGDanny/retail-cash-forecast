# =============================================================================
# AI FOR FINANCE - Class 5 assignment - Team 10
# Step 1: connect to an external source with a FREE API call (Open-Meteo)
#
# What it does: for each German state where Rossmann has stores, ask the
# Open-Meteo archive API for the daily weather (max temperature, rain) over
# the same period as the sales data, and save it as one CSV.
#
# Why Open-Meteo: free, no account, no API key, no token cost.
# Docs: https://open-meteo.com/en/docs/historical-weather-api
#
# Run:  python3 1_weather_api.py      (needs internet, about 15 seconds)
# Output: data/weather_by_state.csv
# =============================================================================

import json                      # read the API answer (standard library)
import time                      # small pause between calls (standard library)
import urllib.error              # read the error code of a failed call (standard library)
import urllib.request            # make the HTTP call (standard library)
import pandas as pd              # build the table

# --- 0. Settings --------------------------------------------------------------
START = "2013-01-01"             # first day of the Rossmann sales data
END = "2015-07-31"               # last day of the Rossmann sales data
OUTPUT = "data/weather_by_state.csv"

# One point per state: the biggest city, where most stores and customers are.
# "HB,NI" is how store_states.csv writes Bremen + Lower Saxony together.
STATES = {
    "BE":    ("Berlin",      52.52, 13.41),
    "BW":    ("Stuttgart",   48.78,  9.18),
    "BY":    ("Munich",      48.14, 11.58),
    "HB,NI": ("Hanover",     52.37,  9.73),
    "HE":    ("Frankfurt",   50.11,  8.68),
    "HH":    ("Hamburg",     53.55,  9.99),
    "NW":    ("Cologne",     50.94,  6.96),
    "RP":    ("Mainz",       50.00,  8.27),
    "SH":    ("Kiel",        54.32, 10.13),
    "SN":    ("Dresden",     51.05, 13.74),
    "ST":    ("Magdeburg",   52.13, 11.63),
    "TH":    ("Erfurt",      50.98, 11.03),
}

URL = ("https://archive-api.open-meteo.com/v1/archive"
       "?latitude={lat}&longitude={lon}&start_date={start}&end_date={end}"
       "&daily=temperature_2m_max,precipitation_sum&timezone=Europe%2FBerlin")

# --- 1. One API call per state -------------------------------------------------
tables = []
for code, (city, lat, lon) in STATES.items():
    url = URL.format(lat=lat, lon=lon, start=START, end=END)
    for attempt in range(6):                       # retry if the free API says "too many requests"
        try:
            with urllib.request.urlopen(url, timeout=30) as answer:
                data = json.load(answer)["daily"]  # dict of lists
            break
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == 5:
                raise
            print(f"{code:6} rate limit reached, waiting {15 * (attempt + 1)} s")
            time.sleep(15 * (attempt + 1))
    table = pd.DataFrame({
        "Date": data["time"],
        "State": code,
        "City": city,
        "TempMax": data["temperature_2m_max"],     # degrees C
        "Rain": data["precipitation_sum"],         # mm per day
    })
    tables.append(table)
    print(f"{code:6} {city:10} {len(table)} days")
    time.sleep(2)                                  # be polite with a free API

# --- 2. Save -------------------------------------------------------------------
weather = pd.concat(tables, ignore_index=True)
weather.to_csv(OUTPUT, index=False)
print(f"\nSaved {len(weather):,} rows to {OUTPUT}")
