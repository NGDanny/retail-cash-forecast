# Weekly cash note, 03 Aug to 13 Sep 2015

> Built from the facts computed in Python, without AI (output/cash_facts.txt). A person checks it before it is shared.

## Cash outlook
- Cash in for the next 6 weeks (03 Aug to 13 Sep 2015): EUR 206.0 m for 856 stores.
- Week of 03 Aug: EUR 39.3 m; week of 10 Aug: EUR 29.6 m; week of 17 Aug: EUR 37.6 m; week of 24 Aug: EUR 29.5 m; week of 31 Aug: EUR 40.6 m; week of 07 Sep: EUR 29.4 m.
- Without Bavaria (no 2014 data), the forecast is EUR 164.5 m against EUR 162.8 m in the same weeks of 2014, a change of +1.0%.
- Promotions run in the weeks of 03 Aug, 17 Aug, 31 Aug. A promotion week brings EUR 39.2 m on average, other weeks EUR 29.5 m.
- Public holiday on 15 Aug (BY). Stores in that state close that day.

## What drives it
- Each store's recent sales level (43%); the store itself, meaning its location, size and customers (23%); the promotion calendar (16%).
- Holidays, events and payday make 6% of the model's decisions. Weather is not in the model: in our test it did not improve the forecast.

## Stores to check
- 35 store-weeks missed the forecast by more than 20% in the last 6 weeks with known sales (from 22 Jun 2015). Largest: store 876 (ST), week of 06 Jul: actual EUR 100,142, forecast EUR 40,139, +150%; store 909 (BY), week of 22 Jun: actual EUR 118,573, forecast EUR 48,174, +146%; store 292 (BE), week of 29 Jun: actual EUR 83,012, forecast EUR 43,280, +92%; store 292 (BE), week of 06 Jul: actual EUR 15,026, forecast EUR 26,593, -44%; store 274 (HE), week of 29 Jun: actual EUR 46,828, forecast EUR 32,571, +44%. The data does not say why: the store network must check (reopening, local event).

## How far to trust it
- Tested on 29 weeks of 2015, the chain forecast missed by 2.7% per week on average (EUR 1.22 m per week). The old method (same week last year) missed by 7.2% (EUR 3.15 m per week).
- In the test the forecast came out 1.9% too low on average, because sales grew in 2015. Treat the forecast as a low estimate.
- Cash in is taken as equal to sales (card payments settle 1-2 days later). Sales data ends on 31 Jul 2015. The forecast assumes the planned openings and promotions.

## Recommended actions
- Plan liquidity by week: promotion weeks bring EUR 39.2 m on average, other weeks EUR 29.5 m.
- Keep a weekly buffer of about EUR 1.22 m, the average weekly miss in the test, and lean towards the upper side: the forecast tends to be low.
- Send the list of stores to check to the store network before the next cash meeting.

---
Number check (Python): PASS: every number in the note is in the facts.
