# drop-cause-bench

How big does a drop have to be before a small site's daily alert can see it, and when conversion falls, which simple method names the segment that actually caused it?

## Why this exists

[Databuddy](https://www.databuddy.cc) (YC F26, San Francisco) is product analytics with an AI analyst that watches each metric against its own normal baseline and posts changes to Slack, with what changed and who is affected ([site](https://www.databuddy.cc), [YC page](https://www.ycombinator.com/companies/databuddy)). Its free plan covers 10,000 events a month, so many users are small sites with a few hundred visitors a day.

At that size two questions decide whether an alert is useful.

1. Detection. How many alerts fire on a normal month, and what share of real drops get caught?
2. Attribution. Once conversion falls, does the "why" point at the right segment?

This repo measures both on public data. It does not use or test Databuddy's product. The numbers are meant for calibrating any alerting setup at small volume.

## Data

- **Traffic shapes.** Daily human pageviews for 50 English Wikipedia articles, 2024-01-01 to 2025-12-31, from the [Wikimedia Pageviews API](https://wikimedia.org/api/rest_v1/) (data released under CC0). 49 series had a full two years. Each one is thinned with a binomial draw to 100, 333, or 1,000 visitors a day, so the noise matches a site that size while the real weekly cycle, trends, and spikes stay in. A series is only used at a volume if its own median is at least 1.5 times that volume.
- **Sessions and purchases.** [UCI Online Shoppers Purchasing Intention](https://archive.ics.uci.edu/dataset/468) (CC BY 4.0), 12,330 real e-commerce sessions with traffic source, visitor type, region, browser, OS, and whether the session bought. Base conversion is 15.5%.

## What I built

`src/alerts.py` scores four alert rules on the untouched series ("quiet" alerts per 30 days) and on injected drops of 10%, 20%, 30%, and 50%.

| rule | fires when |
|---|---|
| dod | today is under 80% of yesterday |
| wow | today is under 80% of the same weekday last week |
| baseline | today's log ratio to the median of the last 4 same weekdays is more than 3 robust SDs below normal (MAD over the prior 8 weeks) |
| weekly | the same baseline test on 7-day totals, checked once a week, against a drop lasting the whole week |

`src/rootcause.py` draws two weeks of sessions (A and B) by bootstrap at 333, 3,333, or 33,333 sessions a day. In week B one segment loses half its purchases. The segment is picked at random from the 29 segments with at least 2% of sessions. Three methods then name a cause, and I score whether it is the right segment (600 runs per volume).

| method | picks the segment with |
|---|---|
| rate_drop | the biggest relative drop in conversion rate (30+ sessions in both weeks) |
| z_score | the most negative two-proportion z statistic |
| lost_orders | the most purchases lost to the rate change, n_B x (rate_A minus rate_B) |

A second scenario has no rate change at all. Week B doubles the traffic weight of TrafficType=13, a source with 6.0% of sessions that converts at 5.8%. A mix/rate split (`mix_rate_split`) says how much of the overall drop is mix.

## Results

### Detection at 333 visitors a day (36 series)

| rule | quiet alerts per 30 days | catches 10% drop | 20% | 30% | 50% |
|---|---|---|---|---|---|
| dod | 3.95 | 27.1% | 54.9% | 79.4% | 94.2% |
| wow | 3.07 | 23.5% | 53.1% | 82.3% | 97.4% |
| baseline | 0.62 | 5.8% | 19.3% | 46.7% | 84.5% |
| weekly (week-long drop) | 0.15 | 15.1% | 42.9% | 66.0% | 87.4% |

At 100 a day (42 series) the dod rule fires 5.50 times a month and the baseline rule 0.46 times, and the baseline rule catches 10.0% of one-day 20% drops. At 1,000 a day (12 series) the baseline rule catches 26.9% of them.

Simple percent rules catch about half of 20% drops but fire every week or so on normal traffic. The baseline rule is quiet but only reliably sees one-day drops of 50%. Nothing here sees a 10% drop in a day or a week at this volume.

### Attribution

| sessions a day | overall drop significant | rate_drop right | z_score right | lost_orders right |
|---|---|---|---|---|
| 333 | 33.7% | 38.7% | 62.2% | 34.7% |
| 3,333 | 60.2% | 45.3% | 98.7% | 60.8% |
| 33,333 | 93.3% | 66.5% | 100.0% | 77.5% |

Split by the size of the broken segment at 333 a day, z_score is right 42.8% of the time for small segments (2 to 10% of traffic) and 87.6% for large ones (10%+). Ranking by biggest percent drop gets large segments right only 26.3% of the time, because some small segment almost always shows a bigger percent swing from noise alone. Ranking by lost orders has the opposite problem with small segments (11.4%), since noise in big segments swamps them.

At 333 a day the overall conversion drop is not even significant two thirds of the time, yet z_score still names the broken segment 62.2% of the time. The segment view can find a problem the topline misses.

### Mix shift with no rate change

With traffic moving to a low-converting source and no segment converting worse, overall conversion still falls by about 0.54 points at 333 a day. The rate_drop method still finds some segment "down" 20% or more in 99.0% of runs at 333 a day and 95.5% at 3,333. The mix/rate split puts a median 56.5% of the drop on mix at 333 a day and 95.3% at 3,333, so at small volume even this split is noisy.

## How to run

```bash
python3.12 -m venv .venv && .venv/bin/pip install numpy pandas pytest
.venv/bin/python src/fetch_pageviews.py      # pulls Wikimedia series into data/raw/pageviews (skips files already there)
.venv/bin/python src/alerts.py               # results/alerts.json
.venv/bin/python src/rootcause.py            # results/rootcause.json (about a minute)
.venv/bin/python src/headline.py             # results/headline.json, the strings this README quotes
.venv/bin/python -m pytest -q                # unit tests plus the README number check
```

The UCI file is in `data/raw/online_shoppers_intention.csv`. Seeds are fixed, so reruns match.

## Limits

- Wikipedia attention is spikier than most product traffic (news, homework seasons), so the quiet alert rates are likely on the high side for a steady SaaS site. Thinning gives the right counting noise for a small site but keeps Wikipedia's shape.
- The UCI sessions come from one retailer over one year with no dates, so "weeks" are bootstrap draws, not real calendar weeks.
- Segments overlap across dimensions (a traffic source and a visitor type can be mostly the same people), which is realistic but means a "wrong" pick can be a close cousin of the right one.
- Only one injected cause at a time, and only rule-based methods. Real incidents can hit several segments at once.

## License

Code is MIT. Wikimedia pageview data is CC0. The UCI Online Shoppers dataset is CC BY 4.0 (Sakar, Polat, Katircioglu, and Kastro, 2018) and is included with attribution.
