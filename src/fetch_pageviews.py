"""Pull real daily traffic series from the Wikimedia Pageviews API (CC0 data).

Each article stands in for one small website's daily visitor count. We keep
only human traffic (agent=user) for 2024-01-01 to 2025-12-31.
"""
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ARTICLES = [
    # mixed topics, picked to span roughly 100 to 50,000 views a day
    "Poisson_distribution", "Bayes'_theorem", "Simpson's_paradox", "Central_limit_theorem",
    "Linear_regression", "Kalman_filter", "Markov_chain", "Bootstrapping_(statistics)",
    "Control_chart", "Statistical_process_control", "Median_absolute_deviation",
    "Funnel_chart", "Conversion_rate_optimization", "Web_analytics", "Churn_rate",
    "A/B_testing", "Cohort_analysis", "Customer_lifetime_value", "Net_promoter_score",
    "Google_Analytics", "Cookie_consent", "Product_management", "Software_as_a_service",
    "PostgreSQL", "SQLite", "ClickHouse", "Apache_Kafka", "Redis", "Docker_(software)",
    "Kubernetes", "TypeScript", "Python_(programming_language)", "JavaScript", "React_(software)",
    "Stripe,_Inc.", "Shopify", "Y_Combinator", "Sam_Altman", "OpenAI", "ChatGPT",
    "Gainesville,_Florida", "University_of_Florida", "Florida_Gators_football",
    "Sourdough", "Espresso", "Bicycle", "Chess", "Sudoku", "Origami", "Tide",
]

START, END = "20240101", "20251231"
UA = "drop-cause-bench/0.1 (research script)"


def fetch(article: str) -> list[dict]:
    a = urllib.parse.quote(article, safe="")
    url = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
           f"en.wikipedia/all-access/user/{a}/daily/{START}/{END}")
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)["items"]


def main(out_dir: str = "data/raw/pageviews") -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for art in ARTICLES:
        dest = out / (art.replace("/", "_") + ".json")
        if dest.exists():
            continue
        items = None
        for attempt in range(4):  # the API rate-limits bursts, so back off
            try:
                items = fetch(art)
                break
            except Exception as e:
                print("retry", art, e, file=sys.stderr)
                time.sleep(20 * (attempt + 1))
        if items is None:
            print("FAILED", art, file=sys.stderr)
            continue
        dest.write_text(json.dumps([{"date": i["timestamp"][:8], "views": i["views"]} for i in items]))
        print(art, len(items))
        time.sleep(3)


if __name__ == "__main__":
    main(*sys.argv[1:])
