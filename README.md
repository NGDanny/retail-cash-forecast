# Six-week cash forecast for a retail chain

A treasurer needs to know how much cash the stores bring in over the next six weeks. This project forecasts weekly cash in for 1,115 Rossmann stores in Germany and measures how much external factors improve the forecast, in percent and in euros.

**Result:** the average weekly error for the whole chain falls from EUR 3.15m to EUR 1.22m, compared with using the same week last year.

![Cash-In Monitor dashboard](dashboard.png)

## Results

Five rolling six-week forecasts, January to July 2015. Each model trains only on days before the forecast starts.

| Model | Error per store-week | Chain error per week | Chain error, EUR m |
|---|---|---|---|
| Baseline: same week last year | 10.6% | 7.2% | 3.15 |
| 1. LightGBM, internal data only | 6.3% | 3.8% | 1.73 |
| 2. + holidays and events | 5.3% | 2.9% | 1.28 |
| 3. + improved holiday calendar | 5.3% | 2.8% | 1.27 |
| **4. + payday** | **5.3%** | **2.7%** | **1.22** |
| 5. + weather, as known in advance | 5.3% | 2.7% | 1.21 |
| 6. + weather, perfect foresight | 5.3% | 2.8% | 1.27 |

What the table shows:

- **Internal data does most of the work.** Recent sales level, store and promotions cut the chain error from 7.2% to 3.8%.
- **Holidays, events and payday add a further EUR 0.51m per week.** The chain error falls from 3.8% to 2.7%.
- **Weather adds no meaningful improvement.** Even perfect weather foresight does not beat Model 4, so Model 4 is the final model.

### Robustness check

I chose the features after looking at the 2015 errors. To test for overfitting, I ran the same test on January to July 2014, trained on 2013 only. The chain error fell from 12.6% to 4.0%, and Model 4 again gave the lowest error.

## How the pipeline works

| Step | Script | Output |
|---|---|---|
| 1 | `1_weather_api.py` | Daily weather per state from Open-Meteo |
| 1b | `1b_external_factors.py` | Holidays, bridge days, Carnival, World Cup 2014, normal weather |
| 2 | `2_eda.py` | Exploratory analysis and the baseline |
| 2b | `2b_llm_eda.py` | Local LLM review of the analysis |
| 5 | `5_model.py` | Models, backtest, store alerts and next six weeks |
| 5b | `5b_news_events.py` | News headlines turned into structured events |
| 3 | `3_llm_explain.py` | Weekly cash note for the treasurer |
| 4 | `4_build_dashboard.py` | `cash_dashboard.html` |

`run_pipeline.py` runs every step in this order.

**Python computes, the LLM explains.** The language model runs locally through Ollama. For the cash note, it receives finished facts, never raw sales data. For the news step, it reads headlines, and Python validates the fields it extracts. A Python check compares every number in the cash note with those facts and flags any number not found there. The check does not catch wrong reasoning, so a person reads the note before sharing.

## Run the project

1. Install the packages:

   ```bash
   pip install -r requirements.txt
   ```

2. Download the [Rossmann Store Sales](https://www.kaggle.com/c/rossmann-store-sales) data from Kaggle. Place `train.csv`, `test.csv` and `store.csv` in a `data/` folder.

3. Add these files to `data/`:
   - `store_states.csv`: the state of each store, shared on the Kaggle forum
   - `googletrend.csv` (optional): Google Trends per state, same source
   - `news_headlines.csv`: columns `date`, `source`, `headline`, `summary`, `url`

4. Optional: install [Ollama](https://ollama.com) and run `ollama pull qwen3:1.7b`. Without Ollama, the scripts write the notes from the facts or use keyword rules.

5. Run the pipeline:

   ```bash
   python3 run_pipeline.py
   ```

The model step takes 15 to 25 minutes on a laptop. For the 2014 check, run `python3 5_model.py 2014`.

## Limitations

- Cash in equals sales. Card payments settle one to two days later, and the model ignores this delay.
- The model assumes a known opening and promotion calendar for the next six weeks.
- Model 4 forecasts 1.9% too low on average in the 2015 test.
- The data covers Germany from 2013 to 2015. The project demonstrates a method, not a current forecast.
- The forecast for August and September 2015 covers 856 stores, because the Kaggle test file holds only those.

## About

Danny Nguyen, BSc Finance, BI Norwegian Business School. [LinkedIn](https://www.linkedin.com/in/ngdanny03)

I built this pipeline for a group project in Artificial Intelligence for Finance at ESSEC Business School, autumn 2026. I used Gen AI to help write the code.
