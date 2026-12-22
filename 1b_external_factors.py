# =============================================================================
# AI FOR FINANCE - Group project - Team 10
# Step 1b: build the EXTERNAL FACTORS table, one row per state and day
#
# Why: our project title is "cash forecast using external factors". This script
# puts every external factor in one place, so 5_model.py can test them as a block.
#
# External factors built here:
#   1. Public holidays and school holidays per state (from the Rossmann file,
#      but decided outside the company, so they count as external)
#   2. Days to the next public holiday and days since the last one
#      (people stock up before a holiday; holiday dates are known in advance)
#   2b. Improved holiday calendar: holidays in the same week (catch-up), day before and
#      after a holiday, bridge days, days to/since school holidays, Carnival
#   3. 2014 football World Cup: tournament days, Germany match days, day after
#   4. Weather: actual max temperature and rain (from 1_weather_api.py),
#      plus "normal weather" = average of the same state and calendar week
#      in the OTHER years. The treasurer has no weather forecast 6 weeks ahead,
#      so 5_model.py uses normal weather for weeks 3 to 6.
#   5. Google Trends per state, ONLY if data/googletrend.csv exists
#      (file from the Kaggle Rossmann forum, same source as store_states.csv)
#
# Run:  python3 1b_external_factors.py      (about 20 seconds)
# Input:  data/train.csv, data/store_states.csv, data/weather_by_state.csv,
#         data/test.csv (optional), data/googletrend.csv (optional)
# Output: data/external_by_state_day.csv
# =============================================================================

import os
import pandas as pd
from dateutil.easter import easter     # comes with pandas

OUTPUT = "data/external_by_state_day.csv"

# --- 1. Load ---------------------------------------------------------------------
sales = pd.read_csv("data/train.csv", dtype={"StateHoliday": str}, parse_dates=["Date"],
                    usecols=["Store", "Date", "StateHoliday", "SchoolHoliday"])
if os.path.exists("data/test.csv"):            # Kaggle test file: Aug-Sep 2015 calendar
    future = pd.read_csv("data/test.csv", dtype={"StateHoliday": str}, parse_dates=["Date"],
                         usecols=["Store", "Date", "StateHoliday", "SchoolHoliday"])
    sales = pd.concat([sales, future], ignore_index=True)
states = pd.read_csv("data/store_states.csv")
weather = pd.read_csv("data/weather_by_state.csv", parse_dates=["Date"])
sales = sales.merge(states, on="Store")

# --- 2. Holidays per state and day ------------------------------------------------
# StateHoliday: "0" none, "a" public holiday, "b" Easter, "c" Christmas.
sales["PublicHoliday"] = (sales["StateHoliday"].fillna("0") != "0").astype(int)
cal = sales.groupby(["State", "Date"]).agg(
    PublicHoliday=("PublicHoliday", "max"),          # a holiday in the state that day
    SchoolHolidayShare=("SchoolHoliday", "mean"),    # share of stores in school holidays
).reset_index()

# Fill every calendar day (Sundays are missing for most stores in the file)
days = pd.date_range(cal["Date"].min(), cal["Date"].max(), freq="D")
full = pd.MultiIndex.from_product([cal["State"].unique(), days], names=["State", "Date"])
cal = cal.set_index(["State", "Date"]).reindex(full).reset_index()
cal["PublicHoliday"] = cal["PublicHoliday"].fillna(0).astype(int)
cal["SchoolHolidayShare"] = cal.groupby("State")["SchoolHolidayShare"].transform(
    lambda s: s.ffill().bfill()).round(2)


def days_since(flags):
    """Days since the last day where flags == 1, capped at 30."""
    out, count = [], 30
    for v in flags:
        count = 0 if v == 1 else min(count + 1, 30)
        out.append(count)
    return out


cal = cal.sort_values(["State", "Date"]).reset_index(drop=True)
cal["DaysSinceHoliday"] = cal.groupby("State")["PublicHoliday"].transform(
    lambda s: pd.Series(days_since(s.values), index=s.index))
cal["DaysToHoliday"] = cal.groupby("State")["PublicHoliday"].transform(
    lambda s: pd.Series(days_since(s.values[::-1])[::-1], index=s.index))

# --- 2b. Improved holiday calendar (all known in advance) -------------------------------
# Catch-up: when a holiday closes the stores, shoppers move to the other days of that week.
cal["Weekday"] = cal["Date"].dt.dayofweek                       # 0 = Monday ... 6 = Sunday
cal["Week"] = cal["Date"].dt.to_period("W-SUN")
cal["HolidaysInWeek"] = cal.assign(h=cal["PublicHoliday"] * (cal["Weekday"] <= 5)).groupby(
    ["State", "Week"])["h"].transform("sum")
cal["HolidayTomorrow"] = cal.groupby("State")["PublicHoliday"].shift(-1).fillna(0).astype(int)
cal["HolidayYesterday"] = cal.groupby("State")["PublicHoliday"].shift(1).fillna(0).astype(int)

# Bridge days (Brueckentage): Friday after a Thursday holiday (Ascension, Corpus Christi),
# Monday before a Tuesday holiday. Many people take the day off.
cal["BridgeDay"] = (((cal["Weekday"] == 4) & (cal["HolidayYesterday"] == 1))
                    | ((cal["Weekday"] == 0) & (cal["HolidayTomorrow"] == 1))).astype(int)

# School holidays: days to the start and since the end (people shop before they travel)
school = (cal["SchoolHolidayShare"] >= 0.5).astype(int)
cal["DaysToSchoolHoliday"] = school.groupby(cal["State"]).transform(
    lambda s: pd.Series(days_since(s.values[::-1])[::-1], index=s.index))
cal["DaysSinceSchoolHoliday"] = school.groupby(cal["State"]).transform(
    lambda s: pd.Series(days_since(s.values), index=s.index))

# Carnival: Weiberfastnacht (Thursday), Rose Monday and Shrove Tuesday. Not public holidays,
# so not in the Rossmann file, but many stores close early in the Carnival regions.
CARNIVAL_STATES = ["NW", "RP", "BW", "BY"]
carnival_days = []
for year in cal["Date"].dt.year.unique():
    e = pd.Timestamp(easter(int(year)))
    carnival_days += [e - pd.Timedelta(days=d) for d in (52, 48, 47)]
cal["Carnival"] = (cal["Date"].isin(carnival_days) & cal["State"].isin(CARNIVAL_STATES)).astype(int)
cal = cal.drop(columns=["Weekday", "Week"])

# --- 3. 2014 football World Cup (Brazil, 12 June - 13 July 2014) ----------------------
# Germany played 7 matches and won the final. Most kick-offs were in the evening, German time.
GERMANY_MATCHES = pd.to_datetime(["2014-06-16", "2014-06-21", "2014-06-26", "2014-06-30",
                                  "2014-07-04", "2014-07-08", "2014-07-13"])
cal["WorldCup"] = cal["Date"].between("2014-06-12", "2014-07-13").astype(int)
cal["GermanyMatch"] = cal["Date"].isin(GERMANY_MATCHES).astype(int)
cal["DayAfterGermanyMatch"] = cal["Date"].isin(GERMANY_MATCHES + pd.Timedelta(days=1)).astype(int)

# --- 4. Weather: actual and "normal" ------------------------------------------------------
weather = weather[["State", "Date", "TempMax", "Rain"]]
cal = cal.merge(weather, on=["State", "Date"], how="left")
cal["Year"] = cal["Date"].dt.year
cal["WeekOfYear"] = cal["Date"].dt.isocalendar().week.astype(int)

# Normal weather for a day = average of the same state and calendar week in the OTHER
# years only, so a day never "sees" its own weather.
weekly = cal.dropna(subset=["TempMax"]).groupby(["State", "WeekOfYear", "Year"])[
    ["TempMax", "Rain"]].mean().reset_index()
normals = []
for year in cal["Year"].unique():
    other = weekly[weekly["Year"] != year].groupby(["State", "WeekOfYear"])[
        ["TempMax", "Rain"]].mean().reset_index()
    other["Year"] = year
    normals.append(other.rename(columns={"TempMax": "TempNormal", "Rain": "RainNormal"}))
cal = cal.merge(pd.concat(normals), on=["State", "WeekOfYear", "Year"], how="left")
cal[["TempNormal", "RainNormal"]] = cal[["TempNormal", "RainNormal"]].round(1)

# Flags for the extremes, where our EDA found an effect
cal["Frost"] = (cal["TempMax"] <= 0).astype(int)
cal["HeavyRain"] = (cal["Rain"] > 10).astype(int)
cal.loc[cal["TempMax"].isna(), ["Frost", "HeavyRain"]] = pd.NA   # no weather after Jul 2015

# --- 5. Google Trends per state (optional) ----------------------------------------------
# Expected format (Kaggle forum file): columns file, week, trend
#   file = "Rossmann_DE_BY", week = "2012-12-02 - 2012-12-08", trend = 0-100
if os.path.exists("data/googletrend.csv"):
    gt = pd.read_csv("data/googletrend.csv")
    gt["State"] = gt["file"].str.split("_").str[-1].replace({"NI": "HB,NI"})
    gt["WeekStart"] = pd.to_datetime(gt["week"].str.split(" - ").str[0])
    gt = gt[gt["State"].isin(cal["State"].unique())]
    # Spread each weekly value over the 7 days of its week
    gt = gt.loc[gt.index.repeat(7)].copy()
    gt["Date"] = gt["WeekStart"] + pd.to_timedelta(gt.groupby(level=0).cumcount(), unit="D")
    cal = cal.merge(gt[["State", "Date", "trend"]].rename(columns={"trend": "GoogleTrend"}),
                    on=["State", "Date"], how="left")
    print("Google Trends added")
else:
    print("No data/googletrend.csv: Google Trends skipped")

# --- 6. Save -------------------------------------------------------------------------------
cal = cal.drop(columns=["Year", "WeekOfYear"])
cal.to_csv(OUTPUT, index=False)
print(f"Saved {len(cal):,} rows ({cal['State'].nunique()} states, "
      f"{cal['Date'].min().date()} to {cal['Date'].max().date()}) to {OUTPUT}")
print("Missing values per column:")
print(cal.isna().sum()[cal.isna().sum() > 0].to_string() or "none")
