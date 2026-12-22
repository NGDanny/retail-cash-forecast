# =============================================================================
# AI FOR FINANCE - Group project - Team 10
# Automation: runs the whole pipeline in order and logs every step.
# Schedule it once a week, so the treasurer finds a fresh note and dashboard
# every Monday morning (Class 5: automation with Python and a scheduler).
#
# Run by hand:   python3 run_pipeline.py              (LLM model qwen3:1.7b)
#                python3 run_pipeline.py qwen3:8b     (another local model)
#                python3 run_pipeline.py --skip-weather   (no internet call for weather)
#
# Schedule every Monday at 06:30:
#   Mac / Linux:  crontab -e, then add this line (one line, with your folder):
#     30 6 * * 1 cd /path/to/project && /usr/bin/python3 run_pipeline.py >> output/pipeline.log 2>&1
#   Windows:      Task Scheduler > Create Basic Task > Weekly, Monday 06:30 >
#                 Start a program: python  Arguments: run_pipeline.py  Start in: your project folder
#
# In real use, step 0 would download the week's sales from the till system.
# In our demo the sales file is fixed (Rossmann 2013-2015), so each run gives the same numbers.
# =============================================================================

import subprocess
import sys
import time
from datetime import datetime

args = [a for a in sys.argv[1:] if not a.startswith("--")]
MODEL = args[0] if args else "qwen3:1.7b"
STEPS = [
    ("Weather from Open-Meteo", ["1_weather_api.py"]),
    ("External factors", ["1b_external_factors.py"]),
    ("Exploratory analysis", ["2_eda.py"]),
    ("Gen AI review of the EDA", ["2b_llm_eda.py", MODEL]),
    ("Forecast model", ["5_model.py"]),
    ("Gen AI news events", ["5b_news_events.py", MODEL]),
    ("Gen AI cash note", ["3_llm_explain.py", MODEL]),
    ("Dashboard", ["4_build_dashboard.py"]),
]
if "--skip-weather" in sys.argv:
    STEPS = STEPS[1:]

print(f"Pipeline started {datetime.now():%Y-%m-%d %H:%M}")
start = time.time()
for name, cmd in STEPS:
    t = time.time()
    result = subprocess.run([sys.executable] + cmd, capture_output=True, text=True)
    status = "OK" if result.returncode == 0 else "FAILED"
    print(f"  {status:6} {name:28} {round(time.time() - t):>5} s")
    if result.returncode != 0:
        print(f"  exit code {result.returncode}"
              + (" (killed: out of memory? close other programs or unload the LLM)" if result.returncode < 0 else ""))
        print(result.stdout[-2000:], result.stderr[-2000:])
        sys.exit(f"Stopped at '{name}'. Fix it, then run again.")
print(f"Pipeline finished in {round((time.time() - start) / 60, 1)} min. "
      "Open cash_dashboard.html for the new note and forecast.")
