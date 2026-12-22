# Team 10 prompt library

Cash forecast for a retail company in Germany using external factors.
Every prompt we use in the project, what it is for, and the rules around it.

## Our rules for every prompt

1. Python computes, Gen AI explains. No prompt ever asks the model for a number.
2. The model gets finished facts, not raw data or raw JSON.
3. Temperature 0, so the same input gives the same answer.
4. Python checks every number in the answer against the input.
5. A local model (Ollama) for anything with company data: nothing leaves the laptop.
6. A person reads and signs off on every note before anyone else sees it.

## Prompt 0: Gen AI review of the EDA (used in 2b_llm_eda.py)

Purpose: Gen AI in the analysis, not only in the report. The model links the EDA to our
3 missions and lists open questions. A person reads them and decides what the model tests next.
Model: local, temperature 0. Input: output/eda_facts.txt, written by Python from 2_eda.py.

SYSTEM
You are a careful financial analyst reviewing an exploratory data analysis. Use ONLY the facts
given. Copy every number exactly as written. Never calculate or add a number.

USER
{business objective and the 3 missions}
Facts from the exploratory data analysis, computed by Python:
{FACTS}
Write a short review with exactly these 4 sections:
## Mission 1: what matters for the forecast
## Mission 2: what moves cash
## Mission 3: what the treasurer needs to see
## Open questions for the model
Use 2 or 3 bullet points per section. In "Open questions", list what the data cannot answer yet
and which extra data or features could answer it. Maximum 250 words.

## Prompt 1: weekly cash note (final version, used in 3_llm_explain.py)

Purpose: turn the model results into a note the treasurer reads in one minute.
Model: qwen3:1.7b or qwen3:8b on Ollama, temperature 0.
Input: the facts in output/cash_facts.txt, written by Python from 5_model.py.

SYSTEM
You are the assistant of a corporate treasurer. You rewrite facts into a short cash note.
Use ONLY the facts given. Copy every number exactly as written, with its unit. Never
calculate, round or add a number. If a fact is missing, leave it out.

USER
Facts computed by Python for the weekly cash note of a German drugstore chain:

{FACTS: one line per fact, for example
FORECAST: cash in for the next 6 weeks (03 Aug to 13 Sep 2015): EUR 206.0 m for 856 stores.
ACCURACY: tested on 29 weeks of 2015, the chain forecast missed by 2.7% per week on average
(EUR 1.22 m per week). The old method (same week last year) missed by 7.2% (EUR 3.15 m per week).}

Write the cash note for the treasurer with exactly these 5 sections:
## Cash outlook
## What drives it
## Stores to check
## How far to trust it
## Recommended actions
Use 2 or 3 short bullet points per section. In "Recommended actions", say what the treasurer
should do this week, based only on the facts (for example liquidity planning, buffers, who to
ask about which stores). Maximum 260 words. Plain English, no jargon.

Check: Python lists any number in the note that is not in the facts (see the end of
output/llm_note.md). Fallback: "python3 3_llm_explain.py none" builds the same 5 sections
from the facts without AI, with actions from rules the team wrote.

## Prompt 1, first version (Class 5): what went wrong and what we changed

The Class 5 version gave the model the raw EDA summary as JSON plus a glossary. The note
contained three errors:
- It called total historical sales (EUR 5,870 m) "the overall cash expected".
- It read "54 open days with zero sales" as days when stores were closed.
- It read a correlation of -0.013 between temperature and sales as proof that weather
  drives sales. The number shows the opposite.

What we changed: Python now writes each number as a finished sentence with its unit and
meaning, the model only rewrites, the temperature went from 0.3 to 0, and the number check
compares against the facts. We keep the old note as the "before" example on the risk slide.

## Prompt 2: EDA script (Class 6 method)

Purpose: get a first exploratory analysis script quickly.
Where: any chat model. Only a 50-row sample of the data goes into the prompt.

I am a finance student analysing daily sales of 1,115 drugstores in Germany (2013-2015).
Here are the first 50 rows of train.csv and store.csv: {sample}.
Write a Python script with pandas and matplotlib that:
1. checks missing values and stores with missing periods,
2. shows average sales by weekday, by promotion and by month,
3. compares holiday and non-holiday days,
4. saves every chart as a PNG and every number in one JSON summary.
Do not generate synthetic data. Use only the columns that exist in the sample.

## Prompt 3: news headlines to events (used in 5b_news_events.py, unstructured data)

Purpose: turn free-text news into structured events for the cash forecast.
Model: local, temperature 0. Input: data/news_headlines.csv (14 real headlines from 2015
with source and link, on rail strikes, the daycare strike, heat records and Rossmann results).

SYSTEM
You extract events from news text for a retail cash forecast. Use ONLY the text given.
Answer with one JSON object and nothing else.

USER
Text (published {date}):
Headline: {headline}
Summary: {summary}
Return a JSON object with these keys:
"event_type": one of "strike", "weather", "company", "other"
"start_date": first day of the event as YYYY-MM-DD, only if the text gives it, else null
"end_date": last day of the event as YYYY-MM-DD, only if the text gives it, else null
"region": "DE" for all of Germany, or a list of German state names named in the text
"effect_on_store_sales": "up", "down", "none" or "unknown", for drugstore sales in that period
"reason": one short sentence explaining the effect, based on the text

Check: Python keeps a field only if it is valid. A date must be written in the text (or be the
publication date), a region must be a real state. Otherwise keyword rules fill the field.

## Prompt 4: code help

Purpose: write and fix the pipeline scripts.
Where: any chat model. No company data in the prompt, only column names and error messages.

Template:
Here is my script {name} and the error message {error}. Explain the cause in one sentence,
then give the corrected lines only. Keep the variable names and the comment style.

## What the final run showed (qwen3:1.7b and qwen3:8b on Ollama, temperature 0)

- Cash note, qwen3:1.7b: wrote "EUR 206 m" instead of "EUR 206.0 m". The number check flagged it.
- Cash note, qwen3:8b: number check PASS, but it called stores that sold far ABOVE forecast
  "underperforming". The check catches numbers, not meaning: a person must read the note.
- News tagging, qwen3:1.7b: listed six states for a nationwide rail strike that the text never
  names. We tightened the check: a state is kept only if the text names it.
- News tagging: the model expected strikes and heat to LOWER sales. In the data, sales in those
  weeks came in ABOVE our forecast. The AI's guess is a hypothesis, the data decides.
- qwen3:8b needs about 6 GB of memory: close other programs, and run it on its own.
