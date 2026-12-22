# EDA review, draft by qwen3:1.7b (80 s)

> Written from facts computed in Python (output/eda_facts.txt). A person checks it.

## Mission 1: what matters for the forecast  
- **Store size and sales performance** are critical, with average sales per open store-day at EUR 6,956.  
- **Promotion days** significantly boost sales, with a 38.8% increase compared to non-promotion days.  
- **Regional differences** are important, as 3 stores with no competitor distance may have higher sales.  
- **Seasonality** plays a role, with December selling 20.6% more than average months.  

## Mission 2: what moves cash  
- **Promotions** are a major driver, with a 38.8% increase in sales on promotion days.  
- **Competitor proximity** affects sales, with stores within 1 km seeing a 7.4% increase.  
- **Weather** has a small impact, with heavy rain reducing sales by 0.4% and frost days reducing sales by 3.2%.  
- **Weekdays** also influence sales, with Monday showing a 22.4% increase.  

## Mission 3: what the treasurer needs to see  
- A **weekly cash forecast** for each store and state, including the impact of promotions and competitor proximity.  
- A **breakdown** of sales drivers, such as promotion days, competitor proximity, and weather effects.  
- A **list of stores with no competitor data** and their potential impact on sales.  
- A **summary** of **closed days** and **data errors** to ensure accuracy in the forecast.  

## Open questions for the model  
- The **impact of the promotion calendar** differing from last year is not fully captured in the model.  
- The **effect of weather** on sales is small but could be better quantified with more detailed weather data.  
- The **role of holidays** and **school holidays** in sales is not fully accounted for in the model.  
- The **impact of store size** and **sales performance** on cash flow is not fully captured in the forecast.  
- Additional data on **store location** and **local market conditions** could improve the model's accuracy.

---
Number check (Python): PASS: every number in the note is in the facts.
