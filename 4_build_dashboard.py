# =============================================================================
# AI FOR FINANCE - Group project - Team 10
# Step 4: the treasurer's cash screen (final version)
#
# Builds ONE html file from the outputs of steps 3 and 5. Open it in any browser:
# no server, no install. Charts use Chart.js (loaded from the internet).
#
# What the screen shows:
#   1. Cash in for the last weeks + the 6-week forecast (best model, Model 4)
#   2. Backtest Jan-Jul 2015: actual vs. forecast, with a toggle
#      "without external factors" (Model 1) / "with external factors" (Model 4)
#   3. The results table: what each layer of external factors adds, in % and EUR
#   4. What drives the forecast (feature importance, plain names)
#   5. Stores to check (more than 20% off forecast) and the AI cash note
#   6. News events (unstructured data, from 5b_news_events.py) next to the forecast miss
#
# Run:  python3 4_build_dashboard.py         (after 5_model.py and 3_llm_explain.py)
# Input:  output/model_results.json, output/forecast_by_state_week.csv,
#         output/forecast_next_6w.csv, output/store_alerts.csv,
#         output/feature_importance.csv, output/llm_note.md,
#         data/train.csv, data/test.csv, data/store_states.csv
# Output: cash_dashboard.html
# =============================================================================

import html
import json
import os
import pandas as pd

BEST, NO_EXT = "Model 4", "Model 1"
CITY = {"BE": "Berlin", "BW": "Stuttgart", "BY": "Munich", "HB,NI": "Hanover",
        "HE": "Frankfurt", "HH": "Hamburg", "NW": "Cologne", "RP": "Mainz", "SH": "Kiel",
        "SN": "Dresden", "ST": "Magdeburg", "TH": "Erfurt"}
PLAIN = {"SalesLevelLag6w": "Recent sales level of the store", "Store": "The store itself",
         "Promo": "Promotion calendar", "DayOfWeek": "Weekday", "WeekOfYear": "Time of year",
         "StoreType": "Store type", "DaysToHoliday": "Days to next public holiday",
         "DaysToMonthEnd": "Days to month end (payday)", "Month": "Month",
         "DayOfMonth": "Day of month", "DaysSinceHoliday": "Days since last public holiday",
         "HolidaysInWeek": "Holidays in the same week", "State": "Federal state",
         "CompetitionDistance": "Distance to competitor", "Promo2Active": "Coupon campaign"}

# --- 1. Load ---------------------------------------------------------------------------
with open("output/model_results.json") as f:
    res = json.load(f)
backtest = pd.read_csv("output/forecast_by_state_week.csv")
nxt = pd.read_csv("output/forecast_next_6w.csv")
alerts = pd.read_csv("output/store_alerts.csv")
importance = pd.read_csv("output/feature_importance.csv")
states = pd.read_csv("data/store_states.csv")

# History of cash in for the SAME stores as the forecast (the 856 stores in test.csv),
# so the forecast bars compare like with like.
plan_stores = pd.read_csv("data/test.csv", usecols=["Store"])["Store"].unique()
train = pd.read_csv("data/train.csv", usecols=["Store", "Date", "Sales"], parse_dates=["Date"])
train = train[train["Store"].isin(plan_stores)].merge(states, on="Store")
train["WeekStart"] = train["Date"].dt.to_period("W-SUN").dt.start_time
days = train.groupby("WeekStart")["Date"].nunique()
full_weeks = days[days == 7].index                     # drop the part weeks at both ends
hist = (train[train["WeekStart"].isin(full_weeks)]
        .groupby(["State", "WeekStart"])["Sales"].sum().unstack(0))
hist.index = hist.index.strftime("%Y-%m-%d")
hist = hist.where(hist > 0)                            # Bavaria Jul-Dec 2014: no data -> empty

news = []
if os.path.exists("output/news_events.csv"):         # unstructured data, from 5b_news_events.py
    nw = pd.read_csv("output/news_events.csv")
    news = [{"date": r.published, "type": r.event_type, "region": r.region, "headline": r.headline,
             "source": r.source, "url": r.url, "effect": r.effect_on_store_sales,
             "gap": None if pd.isna(r.forecast_gap_pct) else r.forecast_gap_pct,
             "usual": None if pd.isna(r.usual_abs_gap_pct) else r.usual_abs_gap_pct,
             "by": r.tagged_by}
            for r in nw.itertuples()]

note_md = "_Run 3_llm_explain.py to add the cash note._"
if os.path.exists("output/llm_note.md"):
    with open("output/llm_note.md") as f:
        note_md = f.read()


def markdown_to_html(text):
    """Very small converter: titles, bullets, bold, quotes. Enough for the note."""
    out, in_list = [], False
    for line in text.splitlines():
        line = line.rstrip()
        safe = html.escape(line.lstrip("#>- ").strip())
        while "**" in safe:
            safe = safe.replace("**", "<b>", 1).replace("**", "</b>", 1)
        if line.startswith("- ") or line.startswith("* "):
            if not in_list:
                out.append("<ul>"); in_list = True
            out.append(f"<li>{safe}</li>"); continue
        if in_list:
            out.append("</ul>"); in_list = False
        if line.startswith("# "):
            out.append(f"<h3>{safe}</h3>")
        elif line.startswith("## "):
            out.append(f"<h4>{safe}</h4>")
        elif line.startswith(">"):
            out.append(f"<p class='warn'>{safe}</p>")
        elif line.strip() and line.strip() != "---":
            out.append(f"<p>{safe}</p>")
    if in_list:
        out.append("</ul>")
    return "\n".join(out)


# --- 2. Data for the page ------------------------------------------------------------------------
codes = sorted(states["State"].unique())
store_count = states[states["Store"].isin(plan_stores)].groupby("State")["Store"].nunique()
data = {
    "states": {s: {"city": CITY.get(s, s), "stores": int(store_count.get(s, 0))} for s in codes},
    "hist_weeks": list(hist.index),
    "hist": {s: [None if pd.isna(v) else round(v) for v in hist.get(s, pd.Series(index=hist.index))]
             for s in codes},
    "bt_weeks": sorted(backtest["WeekStart"].unique()),
    "bt": {s: {c: [round(v) for v in g.sort_values("WeekStart")[c]]
               for c in ["Sales", "Baseline", NO_EXT, BEST]}
           for s, g in backtest.groupby("State")},
    "nx_weeks": sorted(nxt["WeekStart"].unique()),
    "nx": {s: [round(v) for v in g.sort_values("WeekStart")["forecast_eur"]]
           for s, g in nxt.groupby("State")},
    "alerts": alerts.to_dict(orient="records"),
    "results": res["results"],
    "groups": res["feature_importance_by_group_pct"],
    "top": [{"name": PLAIN.get(r.feature, r.feature), "group": r.group, "pct": round(r.gain_pct, 1)}
            for r in importance.head(8).itertuples()],
    "weeks_tested": res["test"]["weeks_tested"],
    "best": BEST, "no_ext": NO_EXT, "news": news,
}

page = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Cash-In Monitor</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<style>
:root{--navy:#1F3A5F;--red:#C8102E;--grey:#8A8F98;--line:#D9DEE5;--bg:#F5F7FA;--ink:#1B1F24;--card:#fff;--green:#2E7D4F}
*{box-sizing:border-box} body{margin:0;font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;background:var(--bg);color:var(--ink)}
header{background:var(--navy);color:#fff;padding:18px 28px}
header h1{margin:0;font-size:22px} header p{margin:4px 0 0;opacity:.8;font-size:13px}
main{max-width:1240px;margin:0 auto;padding:20px 16px}
.controls{display:flex;gap:16px;flex-wrap:wrap;align-items:end;margin-bottom:16px}
label{font-size:12px;color:#555;display:block;margin-bottom:4px}
select{font-size:14px;padding:6px 10px;border:1px solid var(--line);border-radius:6px;background:#fff}
.toggle{display:inline-flex;border:1px solid var(--line);border-radius:6px;overflow:hidden;background:#fff}
.toggle button{border:0;background:#fff;padding:7px 12px;font-size:13px;cursor:pointer;color:var(--ink)}
.toggle button.on{background:var(--navy);color:#fff}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px;margin-bottom:16px}
.kpi,.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.kpi .v{font-size:26px;font-weight:700;color:var(--navy)} .kpi .l{font-size:12px;color:#555;margin-top:2px}
.kpi .v.good{color:var(--green)}
.grid{display:grid;grid-template-columns:2fr 1fr;gap:12px;align-items:start;margin-top:12px}
.grid>*{min-width:0} @media(max-width:900px){.grid{grid-template-columns:1fr}}
.card h2{font-size:15px;margin:0 0 4px} .card .sub{font-size:12px;color:#666;margin:0 0 10px}
.tag{display:inline-block;font-size:11px;padding:2px 8px;border-radius:10px;background:#EEF2F7;color:var(--navy);margin-right:6px;font-weight:600}
.tag.ai{background:#FDECEF;color:var(--red)}
table{width:100%;border-collapse:collapse;font-size:13px} th{font-size:11px;color:#666;text-align:left;font-weight:600;padding:4px;border-bottom:1px solid var(--line)}
td{padding:6px 4px;border-bottom:1px solid var(--line)} td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
tr.best td{background:#EEF6F1;font-weight:600} tr.base td{color:#666}
.bar{height:8px;border-radius:4px;background:var(--navy)} .bar.ext{background:var(--red)}
.note h3{font-size:14px;margin:6px 0} .note h4{font-size:13px;margin:12px 0 4px;color:var(--navy)}
.note ul{margin:0;padding-left:18px;font-size:13px} .note p{font-size:13px}
.warn{background:#FFF6E5;border-left:3px solid #E0A100;padding:6px 10px}
.chartbox{position:relative;height:300px} .scroll{max-height:300px;overflow:auto}
footer{font-size:11px;color:#777;text-align:center;padding:16px}
</style></head><body>
<header><h1>Cash-In Monitor</h1>
<p>Team 10 · AI for Finance · 6-week cash in forecast for the treasurer · Rossmann data (Germany, 2013-2015) with holidays, events and payday as external factors</p></header>
<main>
<div class="controls">
  <div><label for="state">Region</label><select id="state"></select></div>
  <div><label>Forecast model</label><div class="toggle" id="tog">
    <button data-m="no_ext">Without external factors</button><button data-m="best" class="on">With external factors</button></div></div>
</div>
<div class="kpis">
  <div class="kpi"><div class="v" id="k1">-</div><div class="l" id="k1l">Next 6 weeks, forecast</div></div>
  <div class="kpi"><div class="v" id="k2">-</div><div class="l" id="k2l">Forecast miss per week, test 2015</div></div>
  <div class="kpi"><div class="v" id="k3">-</div><div class="l">Old method miss per week (same week last year)</div></div>
  <div class="kpi"><div class="v good" id="k4">-</div><div class="l">Less uncertainty per week than the old method</div></div>
</div>

<div class="grid">
  <div class="card"><span class="tag">Forecast</span>
    <h2>Weekly cash in and the next 6 weeks</h2>
    <p class="sub" id="s1"></p>
    <div class="chartbox"><canvas id="c1"></canvas></div></div>
  <div class="card"><span class="tag">Test</span>
    <h2>What each layer adds</h2>
    <p class="sub">All Germany, __WT__ weeks of 2015, each forecast made 6 weeks ahead. Miss = average weekly gap between forecast and actual.</p>
    <table id="results"></table></div>
</div>

<div class="grid">
  <div class="card"><span class="tag">Test</span>
    <h2>Backtest: forecast vs. actual, Jan-Jul 2015</h2>
    <p class="sub">Bars: actual cash in of the tested store-weeks. Navy line: model chosen above. Grey line: same week last year. Each forecast was made 6 weeks ahead with no knowledge of the actual weeks.</p>
    <div class="chartbox"><canvas id="c2"></canvas></div></div>
  <div class="card"><span class="tag">Explain</span>
    <h2>What drives the forecast</h2>
    <p class="sub">Share of the model's decisions. Red: external factors.</p>
    <table id="drivers"></table>
    <p class="sub" style="margin-top:10px" id="groups"></p></div>
</div>

<div class="grid">
  <div class="card"><span class="tag">Act</span>
    <h2>Stores to check</h2>
    <p class="sub">Store-weeks more than 20% off the forecast, last 6 weeks with known sales. The data does not say why: the store network checks (reopening, local event).</p>
    <div class="scroll"><table id="alerts"></table></div></div>
  <div class="card note"><span class="tag">Report</span><span class="tag ai">Draft by local AI</span>
    __NOTE__</div>
</div>
<div class="card" style="margin-top:12px" id="newscard"><span class="tag">Unstructured data</span><span class="tag ai" id="newsby">Tagged by local AI</span>
  <h2>News events and the forecast</h2>
  <p class="sub">Each headline was turned into an event (type, dates, region, expected effect) by a local LLM, checked by Python. Gap: forecast vs. actual in the event weeks (negative = forecast too low), next to the usual weekly miss in that region.</p>
  <div class="scroll"><table id="news"></table></div></div>
</main>
<footer>Every number comes from Python (5_model.py). The AI only writes the text, Python checks its numbers, and a person signs off before it is shared.</footer>
<script>
const D = __DATA__;
const S = D.states, codes = Object.keys(S).sort();
let model = "best";
const eur = (v, d=1) => v==null ? "n/a" : (Math.abs(v)>=1e6 ? "EUR " + (v/1e6).toFixed(d) + " m" : "EUR " + Math.round(v/1e3) + " k");
const sel = document.getElementById("state");
const total = codes.reduce((a,k)=>a+S[k].stores,0);
sel.innerHTML = `<option value="ALL">All stores in the Aug-Sep plan (${total} stores)</option>` +
  codes.map(k => `<option value="${k}">${k} - ${S[k].city} (${S[k].stores ? S[k].stores + " stores in plan" : "backtest only, not in plan"})</option>`).join("");

const keysOf = c => c==="ALL" ? codes : [c];
function sumArr(get, keys, n){
  return Array.from({length:n}, (_,i) => { let t=0, any=false;
    keys.forEach(k => { const a=get(k); const v = a ? a[i] : null; if(v!=null){t+=v; any=true;} });
    return any ? t : null; });
}
function miss(actual, fc){        // average weekly absolute gap, in % and EUR
  let p=0, e=0, n=0; actual.forEach((a,i)=>{ if(a && fc[i]!=null){ p+=Math.abs(fc[i]-a)/a; e+=Math.abs(fc[i]-a); n++; }});
  return n ? {pct:100*p/n, eur:e/n} : null;
}
let c1, c2;
function draw(){
  const keys = keysOf(sel.value), m = D[model];
  const hw = D.hist_weeks.slice(-26), off = D.hist_weeks.length - 26;
  const hist = sumArr(k => D.hist[k] ? D.hist[k].slice(off) : null, keys, hw.length);
  const nx = sumArr(k => D.nx[k], keys, D.nx_weeks.length);
  const nb = D.bt_weeks.length;
  const act = sumArr(k => D.bt[k] && D.bt[k].Sales, keys, nb);
  const base = sumArr(k => D.bt[k] && D.bt[k].Baseline, keys, nb);
  const fc = sumArr(k => D.bt[k] && D.bt[k][m], keys, nb);
  const mm = miss(act, fc), mb = miss(act, base);
  const stores = keys.reduce((a,k)=>a+S[k].stores,0);

  document.getElementById("k1").textContent = eur(nx.reduce((a,b)=>a+(b||0),0));
  const end = new Date(D.nx_weeks[D.nx_weeks.length-1]); end.setDate(end.getDate()+6);
  document.getElementById("k1l").textContent = stores ? `Next 6 weeks forecast (${D.nx_weeks[0]} to ${end.toISOString().slice(0,10)}), ${stores} stores with a known opening plan`
    : "No forecast: this region is not in the Aug-Sep 2015 plan file";
  document.getElementById("k2").textContent = mm ? mm.pct.toFixed(1) + "% · " + eur(mm.eur, 2) : "n/a";
  document.getElementById("k2l").textContent = "Forecast miss per week, test Jan-Jul 2015, all tested stores (" + (model==="best" ? "with" : "without") + " external factors)";
  document.getElementById("k3").textContent = mb ? mb.pct.toFixed(1) + "% · " + eur(mb.eur, 2) : "n/a";
  document.getElementById("k4").textContent = (mm && mb) ? eur(mb.eur - mm.eur, 2) : "n/a";
  document.getElementById("s1").textContent = "Bars: actual cash in, last 26 weeks. Red: forecast for the next 6 weeks. Same " + stores +
    " stores in both, the stores in the plan for Aug-Sep 2015." + (keys.includes("BY") ? " Bavaria has no data for Jul-Dec 2014." : "");

  if (c1) c1.destroy();
  c1 = new Chart(document.getElementById("c1"), {type:"bar", data:{labels: hw.concat(D.nx_weeks), datasets:[
    {label:"Actual", data: hist.concat(Array(D.nx_weeks.length).fill(null)), backgroundColor:"#1F3A5F"},
    {label:"Forecast (with external factors)", data: Array(hw.length).fill(null).concat(nx), backgroundColor:"rgba(200,16,46,.18)", borderColor:"#C8102E", borderWidth:1.5}]},
    options:{maintainAspectRatio:false, plugins:{legend:{position:"bottom"}, tooltip:{callbacks:{label:c=>c.dataset.label+": "+eur(c.raw)}}},
      scales:{x:{stacked:true, ticks:{maxTicksLimit:9}}, y:{ticks:{callback:v=>eur(v,0)}}}}});

  if (c2) c2.destroy();
  c2 = new Chart(document.getElementById("c2"), {data:{labels: D.bt_weeks, datasets:[
    {type:"bar", label:"Actual", data: act, backgroundColor:"#D9DEE5"},
    {type:"line", label: model==="best" ? "Forecast with external factors" : "Forecast without external factors", data: fc, borderColor:"#1F3A5F", pointRadius:2, borderWidth:2},
    {type:"line", label:"Same week last year", data: base, borderColor:"#8A8F98", pointRadius:0, borderWidth:1.5, borderDash:[4,3]}]},
    options:{maintainAspectRatio:false, plugins:{legend:{position:"bottom"}, tooltip:{callbacks:{label:c=>c.dataset.label+": "+eur(c.raw)}}},
      scales:{x:{ticks:{maxTicksLimit:8}}, y:{ticks:{callback:v=>eur(v,0)}}}}});

  const rows = D.alerts.filter(a => sel.value==="ALL" || a.State===sel.value);
  document.getElementById("alerts").innerHTML = rows.length ?
    "<tr><th>Store</th><th>State</th><th>Week of</th><th class='n'>Actual</th><th class='n'>Forecast</th><th class='n'>Gap</th></tr>" +
    rows.map(a => `<tr><td>${a.Store}</td><td>${a.State}</td><td>${a.WeekStart}</td><td class="n">${eur(a.actual_eur)}</td><td class="n">${eur(a.forecast_eur)}</td>` +
      `<td class="n" style="color:${a.gap_pct<0?'#C8102E':'#1F3A5F'};font-weight:600">${a.gap_pct>0?"+":""}${Math.round(a.gap_pct)}%</td></tr>`).join("")
    : "<tr><td>No store more than 20% off in this region.</td></tr>";
}

document.getElementById("results").innerHTML =
  "<tr><th></th><th class='n'>Miss %</th><th class='n'>EUR m / week</th></tr>" +
  D.results.map(r => `<tr class="${r.model===D.best?'best':(r.model==='Baseline'?'base':'')}"><td>${r.model==="Baseline"?"Same week last year":r.model+": "+r.description.replace("LightGBM, ","")}</td>` +
    `<td class="n">${r.chain_error_per_week_pct}%</td><td class="n">${r.chain_error_per_week_eur_m.toFixed(2)}</td></tr>`).join("");
const maxp = Math.max(...D.top.map(t=>t.pct));
document.getElementById("drivers").innerHTML = D.top.map(t =>
  `<tr><td style="width:55%">${t.name}</td><td style="width:35%"><div class="bar ${t.group==='internal'?'':'ext'}" style="width:${100*t.pct/maxp}%"></div></td><td class="n">${t.pct}%</td></tr>`).join("");
const g = D.groups, ext = Object.entries(g).filter(([k])=>k!=="internal").reduce((a,[,v])=>a+v,0);
document.getElementById("groups").innerHTML = `External factors: <b>${ext.toFixed(1)}%</b> of decisions (` +
  Object.entries(g).filter(([k])=>k!=="internal").map(([k,v])=>`${k} ${v}%`).join(", ") + "). Weather is not in the model: in our test it gave no meaningful gain.";
document.querySelectorAll("#tog button").forEach(b => b.onclick = () => {
  model = b.dataset.m; document.querySelectorAll("#tog button").forEach(x => x.classList.toggle("on", x===b)); draw(); });
if (D.news.length) {
  if (D.news.every(n => n.by === "rules")) document.getElementById("newsby").textContent = "Tagged by keyword rules (AI was off)";
  document.getElementById("news").innerHTML =
    "<tr><th>Published</th><th>Event</th><th>Region</th><th>Headline</th><th>Effect (AI)</th><th class='n'>Gap in event weeks</th><th class='n'>Usual miss</th></tr>" +
    D.news.map(n => `<tr><td>${n.date}</td><td>${n.type}</td><td>${n.region}</td><td><a href="${n.url}" target="_blank" rel="noopener">${n.headline}</a> <span style="color:#888">(${n.source})</span></td>` +
      `<td>${n.effect}</td><td class="n">${n.gap==null?"outside test":(n.gap>0?"+":"")+n.gap+"%"}</td><td class="n">${n.usual==null?"":n.usual+"%"}</td></tr>`).join("");
} else { document.getElementById("newscard").style.display = "none"; }
sel.onchange = draw; draw();
</script></body></html>"""

page = (page.replace("__DATA__", json.dumps(data)).replace("__NOTE__", markdown_to_html(note_md))
        .replace("__WT__", str(data["weeks_tested"])))
with open("cash_dashboard.html", "w") as f:
    f.write(page)
print("Saved cash_dashboard.html - open it in a browser")
