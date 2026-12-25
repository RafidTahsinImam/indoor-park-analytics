# Indoor park analytics

A simulated dataset, analysis and forecast for an illustrative indoor amusement park in central Dhaka.

> **All footfall and revenue figures are simulated.** They are not data from any real park. The findings follow from the assumptions below and need testing against real gate and sales records.

## Main findings (December 2025 to November 2026)

| Measure | Result |
|---|---|
| Visitors | 346,906 |
| Revenue | Tk 26.5 crore, up 9.2% on the year before |
| Revenue per visitor | Tk 764, up from Tk 725 |
| Share of growth from higher spend per visitor | 60%, driven by the entry price rising from Tk 100 to Tk 150 |
| Peak days (Fri, Sat, Eid weeks, holidays) | 35% of open days, 53% of revenue |
| Weekday ride capacity used | 22% to 50%, depending on the ride type |
| Lowest month | March 2025 (Ramadan), 15,239 visitors |
| Highest month | April 2025 (Eid-ul-Fitr), 35,272 visitors |

![Monthly footfall](charts/monthly_footfall.png)

## Recommendations and estimated value

Extra revenue per year, before costs. The effect sizes are assumptions to test in a pilot.

| Priority | Assumed effect | Value per year |
|---|---|---|
| 1. Weekday partnerships with companies, schools and colleges | 20% more weekday visits at Tk 450 each | Tk 1.33 crore |
| 2. Cinema vouchers: free weekday entry with a same-day film ticket | 100 vouchers used per regular weekday, 30% truly new visitors | Tk 18 lakh |
| 3. A calendar for both Eids, Durga Puja and Christmas | 20% more visits in each festival window | Tk 44 lakh |
| 4. Referral reward, 5% off for both friends | 3% of visits referred, half of them truly new | Tk 32 lakh |
| 5. Timed ride slots sold with online tickets | Recover 40% of plays lost to full rides | Tk 16 lakh |

Festival windows are 7 days for each Eid, 5 for Durga Puja and 9 for Christmas to New Year. The festival value only counts extra rides while there is space for them. The cinema voucher breaks even when about 1 in 6 users is truly new, and the referral scheme when 1 in 10 referred visitors is truly new.

## Do the findings survive different assumptions?

I rebuilt the park 1,000 times with different values for demand, seasonality, prices and capacity.

- Weekday partnerships were the most valuable option in 99.8% of versions.
- March 2025 was the lowest month of the first year in 97% of versions.
- Eid visitors spent less each than regular weekday visitors in 96% of versions.
- Rides ran below half capacity on weekdays in 89% of versions.

This shows the ranking doesn't hinge on one exact number. It doesn't prove that a real park behaves this way.

## Forecast

A log-linear regression on daily visitors, using only features known in advance: weekday, Ramadan, the days of each Eid, public holidays, season, entry price and trend.

It was trained on December 2024 to February 2026 and tested on March to November 2026:

| Method | Average monthly error |
|---|---|
| Calendar model | 1.7% |
| Same month last year | 10.9% |

The model error is flattering, because the data was generated from similar calendar rules. Expect a larger error on real data. The useful lesson is that Eid and Ramadan move earlier each year, so comparing with the same month last year misleads.

![Forecast test](charts/forecast_test.png)

## Assumptions

| Assumption | Value | Basis |
|---|---|---|
| Entry price | Tk 100, then Tk 150 from January 2026 | Published prices for an indoor park in Dhaka |
| Closed day | Tuesday, except Eid weeks and holidays | Published opening days |
| Eid and Ramadan dates | Actual 2025 and 2026 dates, official 2027 list | Public calendar; 2027 depends on moon sighting |
| Base demand | 880 visitors a day before adjustments | Judgement |
| Friday and Saturday | 1.90 and 1.68 times base | Judgement |
| Eid days | 1.0 to 3.2 times base | Judgement, guided by press reports of Eid crowds |
| Ramadan | 0.42 times the usual level | Judgement |
| Winter holidays, exams, monsoon | 1.22, 0.86 and 0.93 times the usual level | Judgement |
| Growth | 7% a year, less 3% after the price rise | Judgement |
| Ride demand, capacity and price | Listed in `src/model.py` | Judgement |
| Food, and group bookings | Tk 75 and Tk 35 per visitor | Judgement |

Revenue is gross of VAT. Costs are not modelled.

## Files

| Path | Contents |
|---|---|
| `data/daily.csv` | Daily visitors and revenue by source, 24 months |
| `data/monthly.csv` | Monthly totals and revenue per visitor |
| `data/ride_plays_monthly.csv` | Monthly plays by ride type |
| `data/forecast.csv` | Forecast for December 2026 to November 2027, with 80% ranges |
| `data/results.json` | Every figure used in the analysis |
| `src/model.py` | Builds the dataset, analysis, stress test and forecast |
| `src/charts.py` | Draws the charts |

## Run it

```bash
pip install -r requirements.txt
python src/model.py
python src/charts.py
```

## Tools

Python (NumPy, pandas, Matplotlib), with code and analysis built using Claude Code.
