# =============================================================================
# AI FOR FINANCE - Group project - Team 10
# Step 3: the weekly CASH NOTE for the treasurer, written by a LOCAL LLM
#
# Rule from Class 4: Python does the maths, Gen AI writes the explanation.
#
# What changed since Class 5:
#   - The note now reads the MODEL results (5_model.py), not the EDA summary.
#   - Python first turns every number into a finished fact in plain English
#     ("forecast for the next 6 weeks: EUR 206.0 m"). The model only rewrites
#     these facts. In Class 5 the model read raw JSON and misread 3 numbers.
#   - A 5th section: recommended actions for the treasurer (Gen AI recommendations).
#   - Temperature 0: the same input gives the same note.
#   - Python checks every number in the note against the facts.
#   - Without Ollama, the script still writes the note from the facts (no AI),
#     so the dashboard always has a note.
#
# Before running:  install Ollama (ollama.com), then:  ollama pull qwen3:1.7b
# Run:  python3 3_llm_explain.py                 (default model qwen3:1.7b)
#       python3 3_llm_explain.py qwen3:8b        (any other local model)
#       python3 3_llm_explain.py none            (no AI: note built from the facts)
# Input:  output/model_results.json, output/forecast_next_6w.csv,
#         output/store_alerts.csv, output/feature_importance.csv,
#         data/train.csv, data/test.csv, data/external_by_state_day.csv
# Output: output/llm_note.md                      latest note (read by the dashboard)
#         output/llm_note_<model>.md              one file per model, to compare
#         output/cash_facts.txt                   the facts the model received
#         output/llm_prompt.txt                   the full prompt (auditable)
# =============================================================================

import json
import re
import sys
import time
import pandas as pd
from llm_local import ask_local_llm, number_check

MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen3:1.7b"
TOP_ALERTS = 5

# Plain names for the model features (the LLM never sees the code names)
PLAIN = {"SalesLevelLag6w": "each store's recent sales level", "Store": "the store itself, "
         "meaning its location, size and customers", "Promo": "the promotion calendar", "DayOfWeek":
         "the weekday pattern", "WeekOfYear": "the time of year", "StoreType": "the store type",
         "DaysToHoliday": "days to the next public holiday", "DaysToMonthEnd":
         "days to the end of the month (payday)", "Month": "the month", "DayOfMonth":
         "the day of the month"}


def eur_m(x, decimals=1):
    return f"EUR {x / 1e6:,.{decimals}f} m"


def eur(x):
    return f"EUR {x:,.0f}"


# --- 1. Load ------------------------------------------------------------------------
with open("output/model_results.json") as f:
    res = json.load(f)
table = {r["model"]: r for r in res["results"]}
best, base = table["Model 4"], table["Baseline"]
nxt = pd.read_csv("output/forecast_next_6w.csv")
alerts = pd.read_csv("output/store_alerts.csv")
importance = pd.read_csv("output/feature_importance.csv")
ext = pd.read_csv("data/external_by_state_day.csv", parse_dates=["Date"])

# --- 2. Python computes every number of the note -----------------------------------------
weeks = sorted(nxt["WeekStart"].unique())
first, last = pd.Timestamp(weeks[0]), pd.Timestamp(weeks[-1]) + pd.Timedelta(days=6)
weekly = nxt.groupby("WeekStart")["forecast_eur"].sum()
total = weekly.sum()
n_stores = res.get("next_6_weeks_stores") or int(nxt.groupby("WeekStart")["stores"].sum().max())

# Same 6 weeks last year (52 weeks earlier), same stores. Bavaria has no data for
# Jul-Dec 2014, so the comparison leaves Bavaria out.
train = pd.read_csv("data/train.csv", parse_dates=["Date"], usecols=["Store", "Date", "Sales"])
future_stores = pd.read_csv("data/test.csv", usecols=["Store"])["Store"].unique()
states = pd.read_csv("data/store_states.csv")
ly_start, ly_end = first - pd.Timedelta(days=364), last - pd.Timedelta(days=364)
ly = train[(train["Date"] >= ly_start) & (train["Date"] <= ly_end)
           & train["Store"].isin(future_stores)].merge(states, on="Store")
ly_total = ly[ly["State"] != "BY"]["Sales"].sum()
fc_total_ex_by = nxt[nxt["State"] != "BY"]["forecast_eur"].sum()
change_ly = 100 * (fc_total_ex_by / ly_total - 1)

# Public holidays in the forecast window
window = ext[(ext["Date"] >= first) & (ext["Date"] <= last) & (ext["PublicHoliday"] == 1)]
holidays = (window.groupby("Date")["State"].apply(lambda s: ", ".join(sorted(s)))
            .reset_index())
holiday_text = "; ".join(f"{d:%d %b} ({s})" for d, s in zip(holidays["Date"], holidays["State"]))

# Promotion weeks in the window (Rossmann runs its main promotion every other week)
plan = pd.read_csv("data/test.csv", parse_dates=["Date"], usecols=["Date", "Promo"])
plan["WeekStart"] = plan["Date"].dt.to_period("W-SUN").dt.start_time.dt.date.astype(str)
promo_weeks = [w for w in weeks if plan.loc[plan["WeekStart"] == w, "Promo"].mean() > 0.3]
promo_avg = weekly[weekly.index.isin(promo_weeks)].mean()
other_avg = weekly[~weekly.index.isin(promo_weeks)].mean()

top3 = importance.head(3)
external_share = sum(v for k, v in res["feature_importance_by_group_pct"].items()
                     if k != "internal")
alerts = alerts.reindex(alerts["gap_pct"].abs().sort_values(ascending=False).index)
top_alerts = alerts.head(TOP_ALERTS)
alert_start = pd.Timestamp(res["test"]["start_dates"][-1])

# --- 3. The facts, in plain English. The LLM receives these lines and nothing else ---------
facts = [
    f"FORECAST: cash in for the next 6 weeks ({first:%d %b} to {last:%d %b %Y}): "
    f"{eur_m(total)} for {n_stores} stores.",
    "FORECAST PER WEEK: " + "; ".join(f"week of {pd.Timestamp(w):%d %b}: {eur_m(v)}"
                                       for w, v in weekly.items()) + ".",
    f"VERSUS LAST YEAR: without Bavaria (no 2014 data), the forecast is {eur_m(fc_total_ex_by)} "
    f"against {eur_m(ly_total)} in the same weeks of 2014, a change of {change_ly:+.1f}%.",
    "PROMOTION WEEKS: promotions run in the weeks of "
    + ", ".join(f"{pd.Timestamp(w):%d %b}" for w in promo_weeks)
    + f". A promotion week brings {eur_m(promo_avg)} on average, other weeks {eur_m(other_avg)}.",
    f"HOLIDAYS IN THE WINDOW: public holiday on {holiday_text}. Stores in that state close that day."
    if holiday_text else "HOLIDAYS IN THE WINDOW: no public holiday on a shopping day.",
    f"ACCURACY: tested on {res['test']['weeks_tested']} weeks of 2015, the chain forecast missed "
    f"by {best['chain_error_per_week_pct']}% per week on average ({eur_m(best['chain_error_per_week_eur_m'] * 1e6, 2)}"
    f" per week). The old method (same week last year) missed by {base['chain_error_per_week_pct']}% "
    f"({eur_m(base['chain_error_per_week_eur_m'] * 1e6, 2)} per week).",
    f"BIAS: in the test the forecast came out {abs(best['chain_bias_pct'])}% too low on average, "
    f"because sales grew in 2015. Treat the forecast as a low estimate.",
    "MAIN DRIVERS, as a share of the model's decisions: " + "; ".join(
        f"{PLAIN.get(f, f)} ({g:.0f}%)" for f, g in zip(top3["feature"], top3["gain_pct"])) + ".",
    f"EXTERNAL FACTORS: holidays, events and payday make {external_share:.0f}% of the model's "
    f"decisions. Weather is not in the model: in our test it gave no meaningful gain.",
    f"STORES TO CHECK: {res['store_alerts_last_6_weeks']} store-weeks missed the forecast by more "
    f"than 20% in the last 6 weeks with known sales (from {alert_start:%d %b} 2015). Largest: "
    + "; ".join(f"store {s} ({st}), week of {pd.Timestamp(w):%d %b}: actual {eur(a)}, forecast "
                f"{eur(fc)}, {g:+.0f}%" for s, st, w, a, fc, g in zip(
                    top_alerts["Store"], top_alerts["State"], top_alerts["WeekStart"],
                    top_alerts["actual_eur"], top_alerts["forecast_eur"], top_alerts["gap_pct"]))
    + ". The data does not say why: the store network must check (reopening, local event).",
    "LIMITS: cash in is taken as equal to sales (card payments settle 1-2 days later). "
    "Sales data ends on 31 Jul 2015. The forecast assumes the planned openings and promotions.",
]
FACTS = "\n".join(facts)

# Fallback actions (no AI): rules written by the team, numbers copied from the facts
ACTIONS = [
    f"Plan liquidity by week: promotion weeks bring {eur_m(promo_avg)} on average, other weeks "
    f"{eur_m(other_avg)}.",
    f"Keep a weekly buffer of about {eur_m(best['chain_error_per_week_eur_m'] * 1e6, 2)}, the average "
    "weekly miss in the test, and lean towards the upper side: the forecast tends to be low.",
    f"Send the list of stores to check to the store network before the next cash meeting.",
]

SYSTEM = ("You are the assistant of a corporate treasurer. You rewrite facts into a short "
          "cash note. Use ONLY the facts given. Copy every number exactly as written, with its "
          "unit. Never calculate, round or add a number. If a fact is missing, leave it out.")
USER = f"""Facts computed by Python for the weekly cash note of a German drugstore chain:

{FACTS}

Write the cash note for the treasurer with exactly these 5 sections:
## Cash outlook
## What drives it
## Stores to check
## How far to trust it
## Recommended actions
Use 2 or 3 short bullet points per section. In "Recommended actions", say what the treasurer
should do this week, based only on the facts (for example liquidity planning, buffers, who to
ask about which stores). Maximum 260 words. Plain English, no jargon."""


def note_without_llm():
    """Same 4 sections, built straight from the facts. Used with 'none' or without Ollama."""
    def pick(*keys):
        lines = [f.split(": ", 1)[1] for f in facts if f.split(":")[0].split(",")[0] in keys]
        return "\n".join(f"- {line[0].upper()}{line[1:]}" for line in lines)
    return (f"## Cash outlook\n{pick('FORECAST', 'FORECAST PER WEEK', 'PROMOTION WEEKS', 'VERSUS LAST YEAR', 'HOLIDAYS IN THE WINDOW')}\n\n"
            f"## What drives it\n{pick('MAIN DRIVERS', 'EXTERNAL FACTORS')}\n\n"
            f"## Stores to check\n{pick('STORES TO CHECK')}\n\n"
            f"## How far to trust it\n{pick('ACCURACY', 'BIAS', 'LIMITS')}\n\n"
            f"## Recommended actions\n" + "\n".join(f"- {a}" for a in ACTIONS))


# --- 4. Call the local model (or fall back to the facts) ------------------------------------
start = time.time()
note = None if MODEL.lower() == "none" else ask_local_llm(MODEL, SYSTEM, USER)
used = MODEL if note else ("no AI" if MODEL.lower() == "none" else "no AI (Ollama not reachable)")
if note is None:
    note = note_without_llm()
seconds = round(time.time() - start)

# --- 5. Number check: every number in the note must appear in the facts ----------------------
check = number_check(note, FACTS + USER)

# --- 6. Save -----------------------------------------------------------------------------------
header = (f"# Weekly cash note, {first:%d %b} to {last:%d %b %Y}\n\n"
          + (f"> Draft written by {used} ({seconds} s) from facts computed in Python "
             if not used.startswith("no AI") else
             f"> Built from the facts computed in Python, without AI "
             ) + "(output/cash_facts.txt). A person checks it before it is shared.\n\n")
text = header + note + f"\n\n---\nNumber check (Python): {check}\n"
for path in ["output/llm_note.md",
             "output/llm_note_" + re.sub(r"[^A-Za-z0-9.]+", "_", used.split(" (")[0]) + ".md"]:
    with open(path, "w") as f:
        f.write(text)
with open("output/cash_facts.txt", "w") as f:
    f.write(FACTS + "\n")
with open("output/llm_prompt.txt", "w") as f:
    f.write("SYSTEM:\n" + SYSTEM + "\n\nUSER:\n" + USER)

print(text)
