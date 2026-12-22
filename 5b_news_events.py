# =============================================================================
# AI FOR FINANCE - Group project - Team 10
# Step 5b: UNSTRUCTURED data. News headlines -> events, with a local LLM
#
# Why: the course framework asks for structured AND unstructured data. Our sales,
# weather and holiday data are tables. News is free text. A local LLM reads each
# headline and its summary and turns it into a structured event: type, dates,
# region and the expected effect on store sales. Then Python checks whether the
# forecast missed more in the weeks with news events.
#
# Rules: the LLM only extracts what the text says (Prompt 3 in the prompt library).
# Python validates every field: a date must appear in the text, a region must be a
# state the text names (the model sometimes invents regions). If the LLM fails or Ollama is off, keyword rules do the tagging.
#
# Run:  python3 5b_news_events.py             (after 5_model.py; default qwen3:1.7b)
#       python3 5b_news_events.py qwen3:8b
#       python3 5b_news_events.py none        (keyword rules only, no AI)
# Input:  data/news_headlines.csv (date, source, headline, summary, url),
#         output/forecast_by_state_week.csv (backtest from 5_model.py)
# Output: output/news_events.csv       one structured event per headline
#         output/news_event_check.json forecast miss in news weeks vs. other weeks
# =============================================================================

import json
import re
import sys
import pandas as pd
from llm_local import ask_local_llm

MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen3:1.7b"
BEST = "Model 4"
STATES = {"Baden-Wuerttemberg": "BW", "Bavaria": "BY", "Berlin": "BE", "Bremen": "HB,NI",
          "Hamburg": "HH", "Hesse": "HE", "Lower Saxony": "HB,NI", "North Rhine-Westphalia": "NW",
          "Rhineland-Palatinate": "RP", "Saxony-Anhalt": "ST", "Saxony": "SN",
          "Schleswig-Holstein": "SH", "Thuringia": "TH", "Kitzingen": "BY"}
CODES = {"BE", "BW", "BY", "HB,NI", "HE", "HH", "NW", "RP", "SH", "SN", "ST", "TH"}
TYPES = {"strike", "weather", "company", "other"}
MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"

news = pd.read_csv("data/news_headlines.csv", parse_dates=["date"])

SYSTEM = ("You extract events from news text for a retail cash forecast. Use ONLY the text given. "
          "Answer with one JSON object and nothing else.")
PROMPT = """Text (published {date}):
Headline: {headline}
Summary: {summary}

Return a JSON object with these keys:
"event_type": one of "strike", "weather", "company", "other"
"start_date": first day of the event as YYYY-MM-DD, only if the text gives it, else null
"end_date": last day of the event as YYYY-MM-DD, only if the text gives it, else null
"region": "DE" for all of Germany, or a list of German state names named in the text
"effect_on_store_sales": "up", "down", "none" or "unknown", for drugstore sales in that period
"reason": one short sentence explaining the effect, based on the text"""


def dates_in(text):
    """Every 'D Month YYYY' or 'D to D Month YYYY' date written in the text."""
    found = []
    for m in re.finditer(rf"(\d{{1,2}}) ({MONTHS})(?: (\d{{4}}))?", text):
        found.append(pd.Timestamp(f"{m.group(1)} {m.group(2)} {m.group(3) or 2015}"))
    for m in re.finditer(rf"(\d{{1,2}}) to (\d{{1,2}}) ({MONTHS}) (\d{{4}})", text):
        found.append(pd.Timestamp(f"{m.group(1)} {m.group(3)} {m.group(4)}"))
    return sorted(set(found))


def rules(row):
    """Keyword rules: the fallback when the LLM is off or gives an invalid answer."""
    text = f"{row.headline} {row.summary}"
    low = text.lower()
    kind = ("strike" if re.search(r"strike|streik|gdl|lokf", low) else
            "weather" if re.search(r"heat|hitze|degrees|grad|weather|storm", low) else
            "company" if "rossmann" in low else "other")
    found = dates_in(text)
    start = found[0] if found else row.date
    ends_now = kind == "strike" and re.search(r"\b(ends|ended|end)\b", low)
    end = found[-1] if len(found) > 1 else max(start, row.date) if ends_now else start
    region = sorted({c for name, c in STATES.items() if re.search(rf"{name}(?!-)", text)})
    if "nationwide" in low or not region:
        region = ["DE"]
    return {"event_type": kind, "start_date": start, "end_date": end,
            "region": region, "effect_on_store_sales": "unknown",
            "reason": "Tagged by keyword rules, no AI.", "tagged_by": "rules"}


def validate(answer, row):
    """Keep the LLM answer only if every field is valid and every date is in the text."""
    text = f"{row.headline} {row.summary}"
    allowed = set(dates_in(text)) | {row.date}
    out = rules(row)                                 # start from the rules, overwrite if valid
    if answer.get("event_type") in TYPES:
        out["event_type"] = answer["event_type"]
    for key in ["start_date", "end_date"]:
        try:
            d = pd.Timestamp(answer.get(key)) if answer.get(key) else None
        except ValueError:
            d = None
        if d is not None and d in allowed:
            out[key] = d
    region = answer.get("region")
    if region == "DE" or region == ["DE"]:
        out["region"] = ["DE"]
    elif isinstance(region, list):
        # keep a state only if the text names it: the model must not invent regions
        named = {STATES[r] for r in region if r in STATES and re.search(rf"{r}(?!-)", text)}
        codes = sorted(named & CODES)
        out["region"] = codes or out["region"]
    if answer.get("effect_on_store_sales") in {"up", "down", "none", "unknown"}:
        out["effect_on_store_sales"] = answer["effect_on_store_sales"]
        out["reason"] = str(answer.get("reason", ""))[:200]
    out["end_date"] = max(out["end_date"], out["start_date"])
    out["tagged_by"] = MODEL
    return out


# --- 1. Tag every headline ---------------------------------------------------------------
events = []
for row in news.itertuples():
    tagged = None
    if MODEL.lower() != "none":
        reply = ask_local_llm(MODEL, SYSTEM, PROMPT.format(
            date=row.date.date(), headline=row.headline, summary=row.summary))
        if reply is None:                            # Ollama off: rules for all the rest
            MODEL = "none"
        else:
            try:
                tagged = validate(json.loads(re.search(r"\{.*\}", reply, re.S).group(0)), row)
            except (AttributeError, json.JSONDecodeError):
                tagged = None                        # unreadable answer: rules for this one
    tagged = tagged or rules(row)
    events.append({"published": row.date.date(), "source": row.source, "headline": row.headline,
                   **tagged, "url": row.url})
ev = pd.DataFrame(events)
ev["start_date"] = pd.to_datetime(ev["start_date"])
ev["end_date"] = pd.to_datetime(ev["end_date"])
ev["region"] = ev["region"].apply(lambda r: "DE" if r == ["DE"] else " ".join(r))

# --- 2. Did the forecast miss more in weeks with news events? --------------------------------
bt = pd.read_csv("output/forecast_by_state_week.csv", parse_dates=["WeekStart"])
weeks = sorted(bt["WeekStart"].unique())


def miss(states, week_list=None):
    sub = bt if states == "DE" else bt[bt["State"].isin(states.split(" "))]
    g = sub.groupby("WeekStart")[["Sales", BEST]].sum()
    g["gap_pct"] = 100 * (g[BEST] / g["Sales"] - 1)
    return g if week_list is None else g[g.index.isin(week_list)]


rows, news_weeks = [], set()
for e in ev.itertuples():
    hit = [w for w in weeks if w <= e.end_date and w + pd.Timedelta(days=6) >= e.start_date]
    if not hit:
        rows.append(None); continue
    news_weeks |= set(hit) if e.region == "DE" else set()
    g, allw = miss(e.region, hit), miss(e.region)
    rows.append({"weeks": ", ".join(w.strftime("%d %b") for w in hit),
                 "forecast_gap_pct": round(g["gap_pct"].mean(), 1),
                 "usual_abs_gap_pct": round(allw["gap_pct"].abs().mean(), 1)})
check = pd.DataFrame([r or {} for r in rows])
ev = pd.concat([ev, check], axis=1)
ev.to_csv("output/news_events.csv", index=False)

national = miss("DE")
in_news = national[national.index.isin(news_weeks)]["gap_pct"]
other = national[~national.index.isin(news_weeks)]["gap_pct"]
summary = {
    "headlines": int(len(ev)), "tagged_by": ev["tagged_by"].value_counts().to_dict(),
    "events_in_backtest": int(check.dropna(how="all").shape[0]),
    "national_news_weeks": [w.strftime("%Y-%m-%d") for w in sorted(news_weeks)],
    "avg_abs_miss_news_weeks_pct": round(in_news.abs().mean(), 1),
    "avg_abs_miss_other_weeks_pct": round(other.abs().mean(), 1),
    "avg_signed_miss_news_weeks_pct": round(in_news.mean(), 1),
    "note": "Few weeks: a pattern to discuss, not proof. The model has no strike flag.",
}
with open("output/news_event_check.json", "w") as f:
    json.dump(summary, f, indent=2)

pd.set_option("display.width", 200, "display.max_colwidth", 40)
print(ev[["published", "event_type", "start_date", "end_date", "region", "effect_on_store_sales",
          "weeks", "forecast_gap_pct", "usual_abs_gap_pct"]].to_string(index=False))
print("\n" + json.dumps(summary, indent=2))
