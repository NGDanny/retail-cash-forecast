# =============================================================================
# AI FOR FINANCE - Class 5 assignment - Team 10
# Step 2: exploratory data analysis (EDA)
#
# Business objective: help a retailer's treasurer know how much cash the
# stores will bring in over the next weeks.
#
# Two data sources:
#   1. Rossmann store sales (Kaggle): train.csv, store.csv, store_states.csv
#   2. Open-Meteo weather, fetched by 1_weather_api.py
#
# Run:  python3 2_eda.py        (about 30 seconds)
# Output: charts/*.png, output/eda_summary.json, output/dashboard_data.json
# =============================================================================

import json
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")                       # save charts without opening windows
import matplotlib.pyplot as plt

os.makedirs("charts", exist_ok=True)
os.makedirs("output", exist_ok=True)

NAVY, RED, GREY, LIGHT = "#1F3A5F", "#C8102E", "#8A8F98", "#D9DEE5"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150})

# --- 1. Load ---------------------------------------------------------------------
sales = pd.read_csv("data/train.csv", dtype={"StateHoliday": str}, parse_dates=["Date"])
stores = pd.read_csv("data/store.csv")
states = pd.read_csv("data/store_states.csv")
weather = pd.read_csv("data/weather_by_state.csv", parse_dates=["Date"])

summary = {}                                 # every number the LLM will be allowed to use

# --- 2. Data quality ---------------------------------------------------------------
stores_per_day = sales.groupby("Date")["Store"].nunique()
gap_day = stores_per_day[stores_per_day == 935].index[0]
missing = set(sales["Store"]) - set(sales.loc[sales["Date"] == gap_day, "Store"])
missing_by_state = states[states["Store"].isin(missing)]["State"].value_counts().to_dict()
summary["data"] = {
    "rows": len(sales),
    "stores": int(sales["Store"].nunique()),
    "first_day": str(sales["Date"].min().date()),
    "last_day": str(sales["Date"].max().date()),
    "missing_values_in_sales_file": int(sales.isna().sum().sum()),
    "stores_missing_competition_distance": int(stores["CompetitionDistance"].isna().sum()),
    "days_with_only_935_stores": int((stores_per_day == 935).sum()),
    "gap_first_day": str(gap_day.date()),
    "missing_stores_by_state": missing_by_state,
    "closed_store_days_share_pct": round(100 * (1 - sales["Open"].mean()), 1),
    "open_days_with_zero_sales": int(((sales["Open"] == 1) & (sales["Sales"] == 0)).sum()),
    "weather_rows": len(weather),
}

# Keep only days when a store was open and sold something: the rest is no cash.
open_days = sales[(sales["Open"] == 1) & (sales["Sales"] > 0)].copy()
open_days = open_days.merge(stores, on="Store").merge(states, on="Store")
open_days = open_days.merge(weather, on=["Date", "State"], how="left")

summary["cash"] = {
    "total_sales_eur_bn": round(sales["Sales"].sum() / 1e9, 2),
    "avg_sales_per_open_store_day_eur": round(open_days["Sales"].mean()),
    "avg_basket_eur": round((open_days["Sales"] / open_days["Customers"]).mean(), 2),
    "corr_sales_customers": round(open_days[["Sales", "Customers"]].corr().iloc[0, 1], 2),
}

# --- 3. Cash over time (chart 1) -----------------------------------------------------
monthly = sales.groupby(sales["Date"].dt.to_period("M")).agg(
    sales=("Sales", "sum"), stores=("Store", "nunique"))
monthly["per_store"] = monthly["sales"] / monthly["stores"]
summary["seasonality"] = {
    "best_month": str(monthly["per_store"].idxmax()),
    "december_vs_average_pct": round(100 * (monthly.loc[monthly.index.month == 12, "per_store"].mean()
                                             / monthly["per_store"].mean() - 1), 1),
}

fig, ax = plt.subplots(figsize=(10, 4.2))
x = monthly.index.to_timestamp()
ax.bar(x, monthly["sales"] / 1e6, width=20, color=NAVY, label="Total sales (EUR m)")
gap = monthly["stores"] < 1115
ax.bar(x[gap], monthly["sales"][gap] / 1e6, width=20, color=GREY,
       label="Months with the 180 Bavarian stores missing")
ax.set_ylabel("EUR million")
ax.set_title("Monthly cash in: December peaks, and a data gap in H2 2014", loc="left", fontweight="bold")
ax.set_ylim(0, monthly["sales"].max() / 1e6 * 1.25)
ax.legend(frameon=False, loc="upper center", ncol=2)
plt.tight_layout(); plt.savefig("charts/chart_1_cash_over_time.png"); plt.close()

# --- 4. What drives cash (chart 2) ----------------------------------------------------
avg = open_days["Sales"].mean()
def uplift(mask):
    """Average daily sales per store when mask is true, in % vs. when it is false."""
    return round(100 * (open_days.loc[mask, "Sales"].mean() / open_days.loc[~mask, "Sales"].mean() - 1), 1)

drivers = {
    "Promotion day": uplift(open_days["Promo"] == 1),
    "Monday": uplift(open_days["DayOfWeek"] == 1),
    "School holiday": uplift(open_days["SchoolHoliday"] == 1),
    "Saturday": uplift(open_days["DayOfWeek"] == 6),
    "Competitor < 1 km": uplift(open_days["CompetitionDistance"] < 1000),
}
summary["drivers_pct_vs_other_days"] = drivers
summary["store_type_avg_daily_sales_eur"] = (
    open_days.groupby("StoreType")["Sales"].mean().round().astype(int).to_dict())

fig, ax = plt.subplots(figsize=(8, 4))
names = list(drivers)[::-1]
values = [drivers[n] for n in names]
ax.barh(names, values, color=[NAVY if v >= 0 else RED for v in values])
for i, v in enumerate(values):
    ax.text(v + (1 if v >= 0 else -1), i, f"{v:+.1f}%", va="center",
            ha="left" if v >= 0 else "right", fontsize=10)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlim(min(values) - 12, max(values) + 12)
ax.set_xlabel("Average sales per store-day, vs. other days")
ax.set_title("Promotions move cash far more than anything else", loc="left", fontweight="bold")
plt.tight_layout(); plt.savefig("charts/chart_2_drivers.png"); plt.close()

# --- 5. Does the weather matter? (chart 3) ----------------------------------------------
# Raw averages mix weather with season (it rains more in winter). So we compare each
# day with the same store, same month, same weekday and same promo status.
od = open_days
od["Month"] = od["Date"].dt.to_period("M")
od["normal"] = od.groupby(["Store", "Month", "DayOfWeek", "Promo"])["Sales"].transform("mean")
od["gap_pct"] = 100 * (od["Sales"] / od["normal"] - 1)
od["Weather"] = pd.cut(od["Rain"], [-1, 0.9, 10, 1000], labels=["Dry", "Rain 1-10 mm", "Heavy rain > 10 mm"])
od["Cold"] = od["TempMax"] <= 0

weather_all = od.groupby("Weather", observed=True)["gap_pct"].mean().round(1)
weather_sat = od[od["DayOfWeek"] == 6].groupby("Weather", observed=True)["gap_pct"].mean().round(1)
summary["weather_effect_pct_vs_normal_day"] = {
    "all_days": weather_all.to_dict(),
    "saturdays": weather_sat.to_dict(),
    "frost_days_max_temp_below_0": round(od.loc[od["Cold"], "gap_pct"].mean(), 1),
    "corr_rain_vs_gap": round(od[["Rain", "gap_pct"]].corr().iloc[0, 1], 3),
}

fig, ax = plt.subplots(figsize=(8, 4))
labels = list(weather_all.index)
pos = range(len(labels))
ax.bar([p - 0.2 for p in pos], weather_all.values, width=0.4, color=NAVY, label="All days")
ax.bar([p + 0.2 for p in pos], weather_sat.values, width=0.4, color=RED, label="Saturdays")
for shift, values in [(-0.2, weather_all.values), (0.2, weather_sat.values)]:
    for p, v in zip(pos, values):
        ax.text(p + shift, v + (0.05 if v >= 0 else -0.05), f"{v:+.1f}%", ha="center",
                va="bottom" if v >= 0 else "top", fontsize=9)
low = min(weather_all.min(), weather_sat.min())
high = max(weather_all.max(), weather_sat.max())
ax.set_ylim(low - 0.6, high + 0.6)
ax.set_xticks(list(pos)); ax.set_xticklabels(labels)
ax.axhline(0, color="black", lw=0.8)
ax.set_ylabel("Sales vs. a normal day (%)")
ax.set_title("Weather: a small effect, visible on rainy Saturdays", loc="left", fontweight="bold")
ax.legend(frameon=False, loc="lower left")
plt.tight_layout(); plt.savefig("charts/chart_3_weather.png"); plt.close()

# --- 6. How good is "same week last year"? (chart 4) --------------------------------------
# The simplest forecast a treasurer uses. We measure its error on 2015 (Jan-Jul).
sales["Week"] = sales["Date"].dt.to_period("W-SUN")
weekly = sales.groupby(["Store", "Week"]).agg(
    Sales=("Sales", "sum"), Promo=("Promo", "max"), Days=("Date", "count")).reset_index()
last_year = weekly.rename(columns={"Week": "Week_ly", "Sales": "Sales_ly",
                                   "Promo": "Promo_ly", "Days": "Days_ly"})
weekly["Week_ly"] = weekly["Week"] - 52
test = weekly.merge(last_year, on=["Store", "Week_ly"])
test = test[(test["Week"].dt.start_time >= "2015-01-05") & (test["Week"].dt.end_time < "2015-07-27")
            & (test["Days"] == 7) & (test["Days_ly"] == 7) & (test["Sales"] > 0) & (test["Sales_ly"] > 0)]
test["error_pct"] = 100 * (test["Sales"] - test["Sales_ly"]).abs() / test["Sales"]
same_promo = test["Promo"] == test["Promo_ly"]
national = test.groupby("Week")[["Sales", "Sales_ly"]].sum()
summary["baseline_same_week_last_year"] = {
    "store_weeks_tested": len(test),
    "weeks_tested": int(test["Week"].nunique()),
    "avg_error_per_store_week_pct": round(test["error_pct"].mean(), 1),
    "error_when_promo_calendar_same_pct": round(test.loc[same_promo, "error_pct"].mean(), 1),
    "error_when_promo_calendar_different_pct": round(test.loc[~same_promo, "error_pct"].mean(), 1),
    "share_of_store_weeks_with_different_promo_pct": round(100 * (~same_promo).mean(), 1),
    "avg_error_national_week_pct": round((100 * (national["Sales"] - national["Sales_ly"]).abs()
                                          / national["Sales"]).mean(), 1),
}

b = summary["baseline_same_week_last_year"]
fig, ax = plt.subplots(figsize=(8, 4))
bars = ["Same promo\ncalendar", "All store-weeks", "Different promo\ncalendar"]
vals = [b["error_when_promo_calendar_same_pct"], b["avg_error_per_store_week_pct"],
        b["error_when_promo_calendar_different_pct"]]
ax.bar(bars, vals, color=[NAVY, GREY, RED], width=0.55)
for i, v in enumerate(vals):
    ax.text(i, v + 0.6, f"{v:.1f}%", ha="center", fontweight="bold")
ax.set_ylabel("Average error per store-week (%)")
ax.set_title("'Same week last year' fails when promotions move", loc="left", fontweight="bold")
plt.tight_layout(); plt.savefig("charts/chart_4_baseline_error.png"); plt.close()

# --- 7. Save the summary (for the LLM) and the data for the dashboard ---------------------
with open("output/eda_summary.json", "w") as f:
    json.dump(summary, f, indent=2, default=str)

# Weekly cash in by state, with promo share and weather, full weeks only.
od["Week"] = od["Date"].dt.to_period("W-SUN")
by_state = od.groupby(["State", "Week"]).agg(
    sales=("Sales", "sum"), stores=("Store", "nunique"), promo=("Promo", "mean"),
    rain=("Rain", "mean"), temp=("TempMax", "mean")).reset_index()
by_state = by_state[(by_state["Week"].dt.start_time >= "2013-01-07")
                    & (by_state["Week"].dt.end_time < "2015-07-27")]
dashboard = {"weeks": sorted(str(w.start_time.date()) for w in by_state["Week"].unique()),
             "states": {}, "summary": summary}
for state, g in by_state.groupby("State"):
    g = g.set_index(g["Week"].map(lambda w: str(w.start_time.date())))
    g = g.reindex(dashboard["weeks"])
    dashboard["states"][state] = {
        "city": weather.loc[weather["State"] == state, "City"].iloc[0],
        "stores": int(states["State"].eq(state).sum()),
        "sales": [None if pd.isna(v) else round(v) for v in g["sales"]],
        "promo": [None if pd.isna(v) else round(v, 2) for v in g["promo"]],
        "rain": [None if pd.isna(v) else round(v, 1) for v in g["rain"]],
        "temp": [None if pd.isna(v) else round(v, 1) for v in g["temp"]],
        "reporting": [None if pd.isna(v) else int(v) for v in g["stores"]],
    }
with open("output/dashboard_data.json", "w") as f:
    json.dump(dashboard, f)

# --- 8. Print the key figures ------------------------------------------------------------
print(json.dumps(summary, indent=2, default=str))
print("\nCharts saved in charts/, summary in output/eda_summary.json")
