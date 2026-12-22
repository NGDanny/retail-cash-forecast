# =============================================================================
# AI FOR FINANCE - Group project - Team 10
# Step 2b: Gen AI in the ANALYSIS: a local LLM reads the EDA results, links them
# to our 3 missions and challenges them (Class 5 assignment, Class 7 framework:
# "Generative and Analytical AI to understand the data").
#
# Same rule as step 3: Python turns every EDA number into a finished fact, the
# model only explains and asks questions, Python checks every number it writes.
# A person reads its open questions and decides which ones the model should test.
#
# Run:  python3 2b_llm_eda.py              (default model qwen3:1.7b)
#       python3 2b_llm_eda.py qwen3:8b     (any other local model)
#       python3 2b_llm_eda.py none         (no AI: facts only)
# Input:  output/eda_summary.json (from 2_eda.py)
# Output: output/llm_eda_note.md, output/eda_facts.txt
# =============================================================================

import json
import sys
import time
from llm_local import ask_local_llm, number_check

MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen3:1.7b"

with open("output/eda_summary.json") as f:
    e = json.load(f)
d, c, dr, w, b = (e["data"], e["cash"], e["drivers_pct_vs_other_days"],
                  e["weather_effect_pct_vs_normal_day"], e["baseline_same_week_last_year"])

# --- 1. Every EDA number as a finished fact, with its meaning -----------------------------
facts = [
    f"DATA: {d['rows']:,} store-days for {d['stores']:,} stores, {d['first_day']} to {d['last_day']}. "
    f"No missing sales values. {d['stores_missing_competition_distance']} stores have no competitor distance.",
    f"GAP: {d['missing_stores_by_state']['BY']} stores in Bavaria (BY) have no data from "
    f"{d['gap_first_day']} to the end of 2014.",
    f"CLOSED DAYS: stores are closed on {d['closed_store_days_share_pct']}% of store-days "
    f"(Sundays and holidays). {d['open_days_with_zero_sales']} store-days are open but record zero sales: "
    f"these are data errors or very rare events, not closed days.",
    f"SIZE: total sales over the whole period: EUR {c['total_sales_eur_bn']} bn. This is history, "
    f"not a forecast. Average sales per open store-day: EUR {c['avg_sales_per_open_store_day_eur']:,}.",
    f"SEASON: December sells {e['seasonality']['december_vs_average_pct']}% more than an average month.",
    "DRIVERS, sales per store-day compared with other days: " + "; ".join(
        f"{k}: {v:+.1f}%" for k, v in dr.items()) + ".",
    f"WEATHER, sales compared with the same store, month, weekday and promotion status: heavy rain "
    f"{w['all_days']['Heavy rain > 10 mm']:+.1f}%, frost days {w['frost_days_max_temp_below_0']:+.1f}%. "
    f"These effects are small: weather explains little of the day-to-day change in sales.",
    f"OLD METHOD (same week last year): misses by {b['avg_error_per_store_week_pct']}% per store-week "
    f"and {b['avg_error_national_week_pct']}% per week for the whole chain. When the promotion calendar "
    f"differs from last year ({b['share_of_store_weeks_with_different_promo_pct']}% of store-weeks), "
    f"it misses by {b['error_when_promo_calendar_different_pct']}%.",
]
FACTS = "\n".join(facts)
MISSIONS = ("Business objective: tell the treasurer of a German drugstore chain how much cash the "
            "stores bring in over the next 6 weeks. Mission 1, forecast: weekly cash in per store and "
            "per state, 6 weeks ahead. Mission 2, explain: which factors move cash. Mission 3, report: "
            "a weekly cash note and the stores to check.")

SYSTEM = ("You are a careful financial analyst reviewing an exploratory data analysis. Use ONLY the "
          "facts given. Copy every number exactly as written. Never calculate or add a number.")
USER = f"""{MISSIONS}

Facts from the exploratory data analysis, computed by Python:
{FACTS}

Write a short review with exactly these 4 sections:
## Mission 1: what matters for the forecast
## Mission 2: what moves cash
## Mission 3: what the treasurer needs to see
## Open questions for the model
Use 2 or 3 bullet points per section. In "Open questions", list what the data cannot answer yet
and which extra data or features could answer it. Maximum 250 words."""

# --- 2. Ask the local model, or fall back to the facts ---------------------------------------
start = time.time()
note = None if MODEL.lower() == "none" else ask_local_llm(MODEL, SYSTEM, USER)
used = MODEL if note else "no AI"
if note is None:
    note = "## Facts from the EDA\n" + "\n".join(f"- {f}" for f in facts)

check = number_check(note, FACTS + USER)
text = (f"# EDA review, draft by {used} ({round(time.time() - start)} s)\n\n"
        "> Written from facts computed in Python (output/eda_facts.txt). A person checks it.\n\n"
        + note + f"\n\n---\nNumber check (Python): {check}\n")
with open("output/llm_eda_note.md", "w") as f:
    f.write(text)
with open("output/eda_facts.txt", "w") as f:
    f.write(FACTS + "\n")
print(text)
