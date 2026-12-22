# =============================================================================
# AI FOR FINANCE - Group project - Team 10
# Step 5: the forecast model, and the test of our project claim
#
# Claim we test: "External factors improve a 6-week cash forecast, and by how much
# in euros." We add the factors in layers and measure each layer:
#
#   Baseline  Same week last year (as in 2_eda.py, the number to beat: 10.6%)
#   Model 1   LightGBM, internal data only: store, weekday, promotion, store type...
#   Model 2   Model 1 + holidays and events (public/school holidays, World Cup 2014)
#   Model 3   Model 2 + improved holiday calendar: holiday-week catch-up, bridge days,
#             school holiday start/end, Carnival (all known in advance)
#   Model 4   Model 3 + payday (days to the end of the month)
#   Model 5   Model 4 + weather, REALISTIC: actual weather for weeks 1-2 (stands in
#             for a weather forecast), normal weather for weeks 3-6
#   Model 6   Same model as 5, but with actual weather for all 6 weeks. Nobody has
#             this in real life: it is the upper limit of what weather could add.
#
# Honest test: rolling 6-week forecasts over Jan-Jul 2015. At each start date the
# model trains ONLY on the days before, then forecasts the next 6 weeks. Five start
# dates cover the same 30 weeks as the baseline test in 2_eda.py.
# Error is measured on exactly the same store-weeks as the baseline.
#
# Run:  python3 5_model.py        (about 15-25 minutes on a laptop: 26 model fits;
#       python3 5_model.py 2014   robustness check on Jan-Jul 2014, see CHECK_2014 below
#                                   set FAST = True for a 2-minute test run)
# Needs: pip install pandas lightgbm scikit-learn
# Input:  data/train.csv, data/store.csv, data/store_states.csv,
#         data/external_by_state_day.csv (from 1b), data/test.csv (optional)
# Output: output/model_results.json        the headline table + error by horizon week
#         output/forecast_by_state_week.csv actual vs. baseline vs. models, per state
#         output/store_alerts.csv           stores far from forecast, last 6 weeks
#         output/feature_importance.csv     what drives the forecast (best model)
#         output/forecast_next_6w.csv       real forecast Aug-Sep 2015 (if test.csv)
# =============================================================================

import json
import os
import sys
import time
import numpy as np
import pandas as pd
import lightgbm as lgb

FAST = False                       # True = fewer trees, for a quick test run
# "python3 5_model.py 2014" = robustness check: the same test on Jan-Jul 2014, trained
# on 2013 only. Our features were chosen after looking at 2015 errors, so 2014 is the
# clean check that they did not just fit the 2015 test.
CHECK_2014 = len(sys.argv) > 1 and sys.argv[1] == "2014"
TEST_START = "2014-01-06" if CHECK_2014 else "2015-01-05"
ORIGINS = pd.date_range(TEST_START, periods=5, freq="42D")   # Mondays, 6 weeks apart
TEST_END = min(ORIGINS[-1] + pd.Timedelta(days=42), pd.Timestamp("2015-07-27"))
HORIZON_DAYS = 42
ALERT_GAP_PCT = 20                 # store alert if actual is more than 20% off forecast
PARAMS = dict(objective="regression", learning_rate=0.1 if not FAST else 0.2,
              n_estimators=300 if not FAST else 80, num_leaves=63,
              min_child_samples=50, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.8, verbose=-1, random_state=10)
os.makedirs("output", exist_ok=True)

# --- 1. Load and join ------------------------------------------------------------------
sales = pd.read_csv("data/train.csv", dtype={"StateHoliday": str}, parse_dates=["Date"])
has_future = os.path.exists("data/test.csv")
if has_future:                     # Kaggle test file: planned openings + promotions, no sales
    future = pd.read_csv("data/test.csv", dtype={"StateHoliday": str}, parse_dates=["Date"])
    future["Open"] = future["Open"].fillna(1)
    sales = pd.concat([sales, future.drop(columns=["Id"])], ignore_index=True)
stores = pd.read_csv("data/store.csv")
states = pd.read_csv("data/store_states.csv")
external = pd.read_csv("data/external_by_state_day.csv", parse_dates=["Date"])

df = sales.merge(stores, on="Store").merge(states, on="Store")
df = df.merge(external.drop(columns=["SchoolHolidayShare"]), on=["State", "Date"], how="left")

# Merge check (Class 7-8 data merge review): no row lost or duplicated, every row has its state
# and its external factors.
assert len(df) == len(sales), f"merge changed the row count: {len(sales):,} -> {len(df):,}"
assert df["State"].notna().all(), "some stores have no state in store_states.csv"
assert df["PublicHoliday"].notna().all(), "some store-days have no external factors (run 1b again)"
print(f"Merge check passed: {len(df):,} store-days, {df['Store'].nunique():,} stores, "
      f"{df['State'].nunique()} states, external factors on every row")

# --- 2. Features --------------------------------------------------------------------------
df["DayOfMonth"] = df["Date"].dt.day
df["Month"] = df["Date"].dt.month
df["WeekOfYear"] = df["Date"].dt.isocalendar().week.astype(int)
df["DaysToMonthEnd"] = df["Date"].dt.days_in_month - df["DayOfMonth"]   # payday: end of month

# Months since the nearest competitor opened (0 if not yet open or unknown)
comp_open = pd.to_datetime(dict(year=df["CompetitionOpenSinceYear"].fillna(1900),
                                month=df["CompetitionOpenSinceMonth"].fillna(1), day=1))
df["CompetitionOpenMonths"] = ((df["Date"] - comp_open).dt.days / 30).clip(lower=0, upper=240)
df.loc[df["CompetitionOpenSinceYear"].isna(), "CompetitionOpenMonths"] = np.nan

# Promo2 (a recurring coupon campaign): active if started and the month is in its interval
MONTHS = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun", 7: "Jul",
          8: "Aug", 9: "Sept", 10: "Oct", 11: "Nov", 12: "Dec"}
p2_start = (pd.to_datetime(df["Promo2SinceYear"].fillna(2100).astype(int).astype(str) + "-01-01")
            + pd.to_timedelta((df["Promo2SinceWeek"].fillna(1) - 1) * 7, unit="D"))
in_month = np.array([MONTHS[m] in str(i).split(",") for m, i in zip(df["Month"], df["PromoInterval"])])
df["Promo2Active"] = ((df["Promo2"] == 1) & (df["Date"] >= p2_start) & in_month).astype(int)

# Google Trends is not known for future weeks: use the value from 6 weeks earlier
has_trend = "GoogleTrend" in df.columns
if has_trend:
    lag = external[["State", "Date", "GoogleTrend"]].copy()
    lag["Date"] = lag["Date"] + pd.Timedelta(days=HORIZON_DAYS)
    df = df.drop(columns=["GoogleTrend"]).merge(
        lag.rename(columns={"GoogleTrend": "GoogleTrendLag6w"}), on=["State", "Date"], how="left")

# Sales level of each store, 6 weeks back: the average daily sales over 8 weeks, ending
# 6 weeks before the day. Always known at the forecast date, and it lets the model follow
# growth (trees cannot extrapolate a trend on their own: without it they under-forecast).
df["Week"] = df["Date"].dt.to_period("W-SUN")
open_sales = df[(df["Open"] == 1) & (df["Sales"] > 0)]
level = open_sales.groupby(["Store", "Week"])["Sales"].mean().unstack()      # store x week
level = level.reindex(columns=pd.period_range(df["Week"].min(), df["Week"].max(), freq="W-SUN"))
level = level.T.rolling(8, min_periods=2).mean().shift(6).T                 # 8-week mean, 6 weeks back
level = level.stack(future_stack=True).rename("SalesLevelLag6w").reset_index()
level.columns = ["Store", "Week", "SalesLevelLag6w"]
df = df.merge(level, on=["Store", "Week"], how="left")

# Planned closures (refurbishments): closed days, not Sundays or holidays, in the 14 days
# before and after. The opening calendar is planned, so both are known in advance.
# Stores sell more after a reopening and before a closure.
df = df.sort_values(["Store", "Date"]).reset_index(drop=True)
df["ClosedPlanned"] = ((df["Open"] == 0) & (df["DayOfWeek"] != 7)
                       & (df["StateHoliday"].fillna("0").astype(str) == "0")).astype(int)
grid = df.pivot_table(index="Date", columns="Store", values="ClosedPlanned", aggfunc="max")
grid = grid.reindex(pd.date_range(df["Date"].min(), df["Date"].max())).fillna(0)
cum = grid.cumsum()
last14 = (cum.shift(1).fillna(0) - cum.shift(15).fillna(0)).stack().rename("ClosedLast14d")
next14 = (cum.shift(-14).ffill() - cum).stack().rename("ClosedNext14d")
closures = pd.concat([last14, next14], axis=1).reset_index()
closures.columns = ["Date", "Store", "ClosedLast14d", "ClosedNext14d"]
df = df.merge(closures, on=["Date", "Store"], how="left")

for col in ["Store", "StoreType", "Assortment", "State", "StateHoliday"]:
    df[col] = df[col].astype(str).astype("category")

INTERNAL = ["Store", "DayOfWeek", "DayOfMonth", "Month", "WeekOfYear", "Promo",
            "Promo2Active", "StoreType", "Assortment", "CompetitionDistance",
            "CompetitionOpenMonths", "SalesLevelLag6w", "ClosedLast14d", "ClosedNext14d"]
EVENTS = ["State", "StateHoliday", "SchoolHoliday", "DaysToHoliday", "DaysSinceHoliday",
          "WorldCup", "GermanyMatch", "DayAfterGermanyMatch"] + (
          ["GoogleTrendLag6w"] if has_trend else [])
CALENDAR = ["HolidaysInWeek", "HolidayTomorrow", "HolidayYesterday", "BridgeDay",
            "DaysToSchoolHoliday", "DaysSinceSchoolHoliday", "Carnival"]
PAYDAY = ["DaysToMonthEnd"]
WEATHER = ["TempMax", "Rain", "Frost", "HeavyRain"]
FEATURES = {"Model 1": INTERNAL,
            "Model 2": INTERNAL + EVENTS,
            "Model 3": INTERNAL + EVENTS + CALENDAR,
            "Model 4": INTERNAL + EVENTS + CALENDAR + PAYDAY,
            "Model 5": INTERNAL + EVENTS + CALENDAR + PAYDAY + WEATHER}
BEST = "Model 4"                   # best realistic model (weather adds nothing): alerts, next 6 weeks
LABELS = {"Baseline": "Same week last year",
          "Model 1": "LightGBM, internal data only",
          "Model 2": "+ holidays and events",
          "Model 3": "+ improved holiday calendar (catch-up, bridge days, Carnival)",
          "Model 4": "+ payday (days to month end)",
          "Model 5": "+ weather, realistic (forecast wk 1-2, normal wk 3-6)",
          "Model 6": "+ weather, perfect (actual weather all 6 weeks)"}


def with_normal_weather(rows):
    """Replace actual weather by normal weather: what the treasurer knows weeks ahead."""
    rows = rows.copy()
    rows["TempMax"], rows["Rain"] = rows["TempNormal"], rows["RainNormal"]
    rows["Frost"] = (rows["TempMax"] <= 0).astype(int)
    rows["HeavyRain"] = (rows["Rain"] > 10).astype(int)
    return rows


def fit(train, cols):
    model = lgb.LGBMRegressor(**PARAMS)
    model.fit(train[cols], np.log1p(train["Sales"]))       # log: % errors, not euro errors
    return model


def predict(model, rows, cols):
    return np.expm1(model.predict(rows[cols])) * rows["Open"].values   # closed day = 0


# --- 3. Rolling 6-week forecasts over Jan-Jul 2015 -------------------------------------------
history = df[df["Sales"].notna()]
preds = []
start = time.time()
for i, origin in enumerate(ORIGINS):
    end = origin + pd.Timedelta(days=HORIZON_DAYS)
    train = history[(history["Date"] < origin) & (history["Open"] == 1) & (history["Sales"] > 0)]
    test = history[(history["Date"] >= origin) & (history["Date"] < end)].copy()
    test["HorizonWeek"] = (test["Date"] - origin).dt.days // 7 + 1
    test["Origin"] = origin

    # Realistic weather: actual for weeks 1-2, normal for weeks 3-6
    realistic = test.copy()
    late = realistic["HorizonWeek"] >= 3
    realistic.loc[late] = with_normal_weather(realistic.loc[late])

    for name, cols in FEATURES.items():
        model = fit(train, cols)
        if name == "Model 5":
            test["Model 5"] = predict(model, realistic, cols)
            test["Model 6"] = predict(model, test, cols)          # same model, actual weather
        else:
            test[name] = predict(model, test, cols)
        if name == BEST:
            last_model = model
    preds.append(test)
    print(f"Start {origin.date()}: trained on {len(train):,} store-days, "
          f"forecast {test['Date'].min().date()} to {test['Date'].max().date()} "
          f"({round(time.time() - start)} s)")
daily = pd.concat(preds)

# --- 4. Weekly store totals + the baseline, exactly as in 2_eda.py ----------------------------
MODELS = ["Model 1", "Model 2", "Model 3", "Model 4", "Model 5", "Model 6"]
sales_all = history[["Store", "Date", "Sales", "Promo"]].copy()
sales_all["Store"] = sales_all["Store"].astype(str).astype(int)
sales_all["Week"] = sales_all["Date"].dt.to_period("W-SUN")
weekly = sales_all.groupby(["Store", "Week"]).agg(
    Sales=("Sales", "sum"), Promo=("Promo", "max"), Days=("Date", "count")).reset_index()
last_year = weekly.rename(columns={"Week": "Week_ly", "Sales": "Baseline",
                                   "Promo": "Promo_ly", "Days": "Days_ly"})
weekly["Week_ly"] = weekly["Week"] - 52
weekly = weekly.merge(last_year, on=["Store", "Week_ly"])

daily["Week"] = daily["Date"].dt.to_period("W-SUN")
daily["Store"] = daily["Store"].astype(str).astype(int)
model_weeks = daily.groupby(["Store", "Week"]).agg(
    **{m: (m, "sum") for m in MODELS}, HorizonWeek=("HorizonWeek", "first"),
    Origin=("Origin", "first")).reset_index()
model_weeks["Store"] = model_weeks["Store"].astype(str).astype(int)
ev = weekly.merge(model_weeks, on=["Store", "Week"])
ev = ev[(ev["Week"].dt.start_time >= TEST_START) & (ev["Week"].dt.end_time < TEST_END)
        & (ev["Days"] == 7) & (ev["Days_ly"] == 7) & (ev["Sales"] > 0) & (ev["Baseline"] > 0)]
same_promo = ev["Promo"] == ev["Promo_ly"]


def store_week_error(col, mask=None):
    e = 100 * (ev[col] - ev["Sales"]).abs() / ev["Sales"]
    return round((e if mask is None else e[mask]).mean(), 1)


chain = ev.groupby("Week")[["Sales", "Baseline"] + MODELS].sum()
rows = []
for col in ["Baseline"] + MODELS:
    gap = (chain[col] - chain["Sales"]).abs()
    rows.append({
        "model": col, "description": LABELS[col],
        "error_per_store_week_pct": store_week_error(col),
        "error_same_promo_calendar_pct": store_week_error(col, same_promo),
        "error_different_promo_calendar_pct": store_week_error(col, ~same_promo),
        "chain_error_per_week_pct": round((100 * gap / chain["Sales"]).mean(), 1),
        "chain_error_per_week_eur_m": round(gap.mean() / 1e6, 2),
        "chain_bias_pct": round((100 * (chain[col] / chain["Sales"] - 1)).mean(), 1),  # - = too low
    })
results = pd.DataFrame(rows)
results = results.astype(object).where(results.notna(), None)   # empty cell -> null in JSON

if CHECK_2014:                     # robustness check: save the table only, then stop
    with open("output/robustness_2014.json", "w") as f:
        json.dump({"test": {"start_dates": [str(o.date()) for o in ORIGINS],
                            "weeks_tested": int(ev["Week"].nunique()),
                            "store_weeks_tested": int(len(ev))},
                   "results": results.to_dict(orient="records")}, f, indent=2, default=str)
    pd.set_option("display.width", 160)
    print("\nRobustness check, Jan-Jul 2014 (trained on 2013 only):\n" + results.to_string(index=False))
    sys.exit()

by_horizon = {m: ev.assign(e=100 * (ev[m] - ev["Sales"]).abs() / ev["Sales"])
              .groupby("HorizonWeek")["e"].mean().round(1).to_dict() for m in MODELS}

# --- 5. What drives the forecast (best model, last start date) ----------------------------------
gain = last_model.booster_.feature_importance(importance_type="gain")
importance = pd.DataFrame({"feature": FEATURES[BEST], "gain_pct": 100 * gain / gain.sum()})
importance["group"] = importance["feature"].map(
    lambda f: "internal" if f in INTERNAL else "holidays and events" if f in EVENTS
    else "improved holiday calendar" if f in CALENDAR else "payday" if f in PAYDAY else "weather")
importance = importance.sort_values("gain_pct", ascending=False).round(2)
importance.to_csv("output/feature_importance.csv", index=False)
group_share = importance.groupby("group")["gain_pct"].sum().round(1).to_dict()

# --- 6. Per state per week, for the dashboard -------------------------------------------------
ev = ev.merge(states, on="Store")
ev["WeekStart"] = ev["Week"].dt.start_time.dt.date.astype(str)
by_state = ev.groupby(["State", "WeekStart"])[["Sales", "Baseline"] + MODELS].sum().round()
by_state.reset_index().to_csv("output/forecast_by_state_week.csv", index=False)

# --- 7. Store alerts: last 6-week window, actual far from the realistic forecast --------------
last = ev[ev["Origin"] == ORIGINS[-1]].copy()
last["gap_pct"] = (100 * (last["Sales"] / last[BEST] - 1)).round(1)
alerts = last[last["gap_pct"].abs() > ALERT_GAP_PCT][
    ["Store", "State", "WeekStart", "Sales", BEST, "gap_pct", "Promo"]]
alerts = alerts.rename(columns={"Sales": "actual_eur", BEST: "forecast_eur"}).round(0)
alerts.sort_values("gap_pct", key=abs, ascending=False).to_csv("output/store_alerts.csv", index=False)

# --- 8. Real forecast for the next 6 weeks after the data ends (needs data/test.csv) -----------
next_6w = None
if has_future:
    first = pd.Timestamp("2015-08-03")              # first Monday after the last sales day
    train = history[(history["Open"] == 1) & (history["Sales"] > 0)]
    rows_future = df[(df["Date"] >= first) & (df["Date"] < first + pd.Timedelta(days=HORIZON_DAYS))]
    rows_future = with_normal_weather(rows_future)  # no weather data exists for these weeks
    model = fit(train, FEATURES[BEST])
    rows_future = rows_future.assign(Forecast=predict(model, rows_future, FEATURES[BEST]))
    rows_future["WeekStart"] = rows_future["Date"].dt.to_period("W-SUN").dt.start_time.dt.date.astype(str)
    next_6w = rows_future.groupby(["State", "WeekStart"]).agg(
        forecast_eur=("Forecast", "sum"), stores=("Store", "nunique")).round().reset_index()
    next_6w.to_csv("output/forecast_next_6w.csv", index=False)
    n_future_stores = int(rows_future["Store"].nunique())

# --- 9. Save and print -------------------------------------------------------------------------
summary = {
    "test": {"start_dates": [str(o.date()) for o in ORIGINS], "horizon_weeks": 6,
             "store_weeks_tested": int(len(ev)), "weeks_tested": int(ev["Week"].nunique()),
             "same_store_weeks_as_baseline": True},
    "results": results.to_dict(orient="records"),
    "error_per_store_week_by_horizon_week_pct": by_horizon,
    "feature_importance_by_group_pct": group_share,
    "top_10_features": importance.head(10)[["feature", "group", "gain_pct"]].to_dict(orient="records"),
    "store_alerts_last_6_weeks": int(len(alerts)),
    "avg_weekly_chain_sales_eur_m": round(chain["Sales"].mean() / 1e6, 1),
    "next_6_weeks_forecast_eur_m": (round(next_6w["forecast_eur"].sum() / 1e6, 1)
                                    if next_6w is not None else None),
    "next_6_weeks_stores": n_future_stores if next_6w is not None else None,
    "assumptions": [
        "Cash in = sales. Card payments settle 1-2 days later, ignored at weekly level.",
        "The opening and promotion calendar for the next 6 weeks is known in advance.",
        "Weeks 1-2 use actual weather as a stand-in for a weather forecast.",
    ],
}
with open("output/model_results.json", "w") as f:
    json.dump(summary, f, indent=2, default=str)

pd.set_option("display.width", 160)
print("\n" + results.to_string(index=False))
print("\nError per store-week by horizon week (%):")
print(pd.DataFrame(by_horizon).to_string())
print("\nFeature importance by group (%):", group_share)
print(f"\nStore alerts (> {ALERT_GAP_PCT}% off, last 6 weeks): {len(alerts)}")
if next_6w is not None:
    print(f"Next 6 weeks (from {first.date()}): EUR {summary['next_6_weeks_forecast_eur_m']} m")
print(f"\nSaved output/model_results.json and 4 CSV files ({round(time.time() - start)} s)")
