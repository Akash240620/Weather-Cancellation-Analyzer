#!/usr/bin/env python3
"""Weather-Cancellation Analyzer.

Fetches ERA5 daily weather (Open-Meteo, no API key) for Goa and Manali, joins it to
2024 check-ins in hotel_bookings.csv, and tests whether heavy-rain / extreme-temperature
check-in days are associated with cancellation or no-show outcomes.

Usage:
    python weather_cancellation.py --csv hotel_bookings.csv
    python weather_cancellation.py --csv hotel_bookings.csv --demo   # SYNTHETIC weather, pipeline test only
"""
import argparse
import json
import logging
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

API_URL = "https://archive-api.open-meteo.com/v1/era5"
# City -> (lat, lon). Panaji for Goa, Manali town for Manali.
CITY_COORDS = {"Goa": (15.4909, 73.8278), "Manali": (32.2396, 77.1887)}
YEAR = 2024

log = logging.getLogger("weather")


# --------------------------------------------------------------------------- loading
def load_bookings(path: str) -> tuple[pd.DataFrame, dict]:
    """Load CSV and apply the dataset footnotes. Returns (clean_sample, audit_counts)."""
    # Footnote 7: 'None' loyalty tier must survive parsing. Only empty strings become NaN.
    df = pd.read_csv(path, keep_default_na=False, na_values=[""])
    for c in ["customer_signup_date", "booking_date", "checkin_date", "checkout_date", "review_date"]:
        df[c] = pd.to_datetime(df[c], errors="coerce")

    # Footnote 4: always key on property_id, never property_name (we group by city+date here anyway).
    sample = df[df["property_city"].isin(CITY_COORDS) & (
        df["checkin_date"].dt.year == YEAR)].copy()

    audit = {"sample_before_cleaning": len(sample)}
    # Footnote 1
    bad_stay = sample["checkout_date"] <= sample["checkin_date"]
    # Footnote 2
    bad_signup = sample["booking_date"] < sample["customer_signup_date"]
    # Footnote 3
    zero_rooms = sample["num_rooms"] == 0
    cancelled_review = (sample["booking_status"] ==
                        # Footnote 5
                        "Cancelled") & sample["review_rating"].notna()
    audit.update(
        invalid_stay=int(bad_stay.sum()),
        booking_before_signup=int(bad_signup.sum()),
        zero_rooms=int(zero_rooms.sum()),
        cancelled_with_review_flagged=int(cancelled_review.sum()),
    )
    # flagged, not dropped: status itself is usable
    sample["flag_cancelled_review"] = cancelled_review

    drop = bad_stay | bad_signup | zero_rooms
    sample = sample[~drop].copy()
    audit["sample_after_cleaning"] = len(sample)

    sample["cancelled"] = (sample["booking_status"] == "Cancelled").astype(int)
    sample["no_show"] = (sample["booking_status"] == "No-Show").astype(int)
    sample["not_completed"] = (
        sample["booking_status"] != "Completed").astype(int)
    sample["lead_days"] = (sample["checkin_date"] -
                           sample["booking_date"]).dt.days
    sample["checkin_date"] = sample["checkin_date"].dt.normalize()
    # Footnote 8: only Completed is realized revenue; the rest is revenue lost to disruption.
    sample["lost_amount"] = np.where(
        sample["not_completed"] == 1, sample["total_amount"], 0.0)
    return sample, audit


# --------------------------------------------------------------------------- API
def fetch_city_weather(city, start, end, cache_dir: Path, session, retries=3, timeout=20):
    """ONE request per city covering the whole date range (not one per row/date).

    Never raises: returns None on failure so the run continues with missing weather.
    Responses are cached to disk so reruns don't hit the API again.
    """
    lat, lon = CITY_COORDS[city]
    cache = cache_dir / f"{city}_{start}_{end}.json"
    payload = None
    if cache.exists():
        try:
            payload = json.loads(cache.read_text())
            log.info("%s: loaded from cache", city)
        except (OSError, ValueError):
            payload = None

    if payload is None:
        params = {
            "latitude": lat, "longitude": lon, "start_date": start, "end_date": end,
            "daily": "precipitation_sum,temperature_2m_max",
            # daily buckets = local calendar day, matching check-in dates
            "timezone": "Asia/Kolkata",
        }
        for attempt in range(1, retries + 1):
            try:
                r = session.get(API_URL, params=params, timeout=timeout)
                if r.status_code == 429 or r.status_code >= 500:
                    raise requests.HTTPError(f"HTTP {r.status_code}")
                r.raise_for_status()
                candidate = r.json()
                daily = candidate["daily"]
                n = len(daily["time"])
                if not (len(daily["precipitation_sum"]) == len(daily["temperature_2m_max"]) == n > 0):
                    raise ValueError(
                        "daily arrays missing or different lengths")
                payload = candidate
                cache_dir.mkdir(parents=True, exist_ok=True)
                cache.write_text(json.dumps(payload))
                log.info("%s: fetched %d days", city, n)
                break
            except (requests.RequestException, ValueError, KeyError) as exc:
                wait = 2 ** attempt
                log.warning("%s: attempt %d/%d failed (%s)%s", city, attempt, retries, exc,
                            f"; retrying in {wait}s" if attempt < retries else "")
                if attempt < retries:
                    time.sleep(wait)
        if payload is None:
            log.error(
                "%s: giving up, weather will be missing for this city", city)
            return None

    daily = payload["daily"]
    out = pd.DataFrame({
        "date": pd.to_datetime(daily["time"]),
        "precip_mm": pd.to_numeric(pd.Series(daily["precipitation_sum"]), errors="coerce"),
        "tmax_c": pd.to_numeric(pd.Series(daily["temperature_2m_max"]), errors="coerce"),
    })
    out["property_city"] = city
    return out


def synthetic_weather(city, start, end, seed=0):
    """SYNTHETIC data to test the pipeline offline. Never use for real conclusions."""
    rng = np.random.default_rng(seed + len(city))
    dates = pd.date_range(start, end)
    monsoon = ((dates.month >= 6) & (dates.month <= 9)).astype(float)
    precip = rng.exponential(2 + 12 * monsoon)
    base = 31 if city == "Goa" else 18
    tmax = base + 6 * np.sin((dates.dayofyear - 80) /
                             365 * 2 * np.pi) + rng.normal(0, 2, len(dates))
    return pd.DataFrame({"date": dates, "precip_mm": precip, "tmax_c": tmax, "property_city": city})


# --------------------------------------------------------------------------- stats
def two_prop_test(x1, n1, x2, n2):
    """Rate(group1) - rate(group2), 95% CI and two-sided p-value (pooled z-test)."""
    if min(n1, n2) == 0:
        return {"diff": float("nan"), "ci": (float("nan"),) * 2, "p": float("nan")}
    p1, p2 = x1 / n1, x2 / n2
    pooled = (x1 + x2) / (n1 + n2)
    se0 = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    z = (p1 - p2) / se0 if se0 > 0 else 0.0
    se = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    return {"diff": p1 - p2, "ci": (p1 - p2 - 1.96 * se, p1 - p2 + 1.96 * se), "p": math.erfc(abs(z) / math.sqrt(2))}


def compare(df, flag, outcome="not_completed"):
    # baseline = normal days (neither condition)
    a, b = df[df[flag]], df[~df["bad_weather"]]
    res = two_prop_test(a[outcome].sum(), len(a), b[outcome].sum(), len(b))
    res.update(n_flag=len(a), n_base=len(b),
               rate_flag=a[outcome].mean() if len(a) else float("nan"),
               rate_base=b[outcome].mean() if len(b) else float("nan"))
    return res


def stratified_rd(df, flag, outcome="not_completed", strata=("property_city", "month")):
    """Mantel-Haenszel-style risk difference: compare flagged vs unflagged days only WITHIN each
    city-month, then pool. Removes the confound that rain days cluster in monsoon months, which
    may have their own seasonal cancellation pattern regardless of the weather that day."""
    num = den = var_num = 0.0
    used = 0
    for _, g in df.groupby(list(strata)):
        a, b = g[g[flag]], g[~g["bad_weather"]]
        n1, n0 = len(a), len(b)
        if n1 < 5 or n0 < 5:  # skip strata without enough of both groups
            continue
        p1, p0 = a[outcome].mean(), b[outcome].mean()
        w = n1 * n0 / (n1 + n0)
        num += w * (p1 - p0)
        den += w
        var_num += w ** 2 * (p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)
        used += n1 + n0
    if den == 0:
        return {"diff": float("nan"), "ci": (float("nan"),) * 2, "p": float("nan"), "n_used": 0}
    rd, se = num / den, math.sqrt(var_num) / den
    z = rd / se if se > 0 else 0.0
    return {"diff": rd, "ci": (rd - 1.96 * se, rd + 1.96 * se), "p": math.erfc(abs(z) / math.sqrt(2)), "n_used": used}


def fmt(res):
    return (f"{res['rate_flag']:.1%} (n={res['n_flag']}) vs {res['rate_base']:.1%} (n={res['n_base']}) "
            f"| diff {res['diff']*100:+.1f} pp, 95% CI [{res['ci'][0]*100:+.1f}, {res['ci'][1]*100:+.1f}], p={res['p']:.3f}")


# --------------------------------------------------------------------------- dashboard
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9a9a9a"
INK, INK2, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def verdict(res, label):
    """One plain-English line: higher / lower / no clear difference vs normal days."""
    d = res["diff"] * 100
    if math.isnan(d):
        return f"{label}: not enough data"
    head = f"{label}: {res['rate_flag']:.1%} cancelled or no-show vs {res['rate_base']:.1%} on normal days"
    if res["p"] < 0.05:
        word = "HIGHER" if d > 0 else "LOWER"
        return f"{head}  ->  {abs(d):.1f} points {word} (statistically significant at the 5% level; might be the cause)"
    return f"{head}  ->  {d:+.1f} points (no clear difference; could be chance)"


def build_dashboard(analysed, results, args, out_path=None):
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.edgecolor": BASE,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})

    def rate(g, col="not_completed"):
        return g[col].mean() * 100 if len(g) else float("nan")

    def style(ax):
        for s_ in ("top", "right", "left"):
            ax.spines[s_].set_visible(False)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)

    # Mutually exclusive display groups: each booking appears in exactly one category.
    # The statistical comparisons below still assess heavy rain and extreme temperature
    # separately, including bookings exposed to both conditions.
    both_conditions = analysed.heavy_rain & analysed.extreme_temp
    heavy_only = analysed.heavy_rain & ~analysed.extreme_temp
    extreme_only = analysed.extreme_temp & ~analysed.heavy_rain
    normal_only = ~analysed.bad_weather
    groups = [
        ("Normal days", normal_only, GRAY),
        ("Heavy rain only", heavy_only, BLUE),
        ("Extreme temp only", extreme_only, ORANGE),
        ("Both conditions", both_conditions, "#7b61a8"),
    ]

    fig = plt.figure(figsize=(12, 7), facecolor="white")
    gs = GridSpec(1, 2, figure=fig, width_ratios=[
                  1, 1.15], left=0.07, right=0.97, top=0.76, bottom=0.30, wspace=0.22)
    fig.text(0.07, 0.945, "Do heavy rain and extreme temperature mean more cancellations?" +
             ("  [SYNTHETIC DEMO]" if args.demo else ""), fontsize=16, fontweight="bold", color=ORANGE if args.demo else INK)
    fig.text(
        0.07, 0.905, f"Goa and Manali bookings checking in during 2024 ({len(analysed)} bookings).", fontsize=9.5, color=INK2)
    fig.text(
        0.07, 0.872, f"Heavy rain = {args.rain_mm} mm or more that day.  Extreme temperature = a city's hottest or coldest {args.extreme_pct:.0f}% of days.", fontsize=9.5, color=INK2)

    # Left: mutually exclusive weather categories; counts sum to all analysed bookings.
    ax = fig.add_subplot(gs[0, 0])
    for i, (name, mask, col) in enumerate(groups):
        g = analysed[mask]
        v = rate(g)
        ax.bar(i, 0 if np.isnan(v) else v, 0.6, color=col)
        ax.text(i, (0 if np.isnan(v) else v) + 0.8, "n/a" if np.isnan(v)
                else f"{v:.1f}%", ha="center", fontsize=10, fontweight="bold")
        ax.text(i, -4.2, f"({len(g)} bookings)",
                ha="center", fontsize=8, color=INK2)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[0] for g in groups], fontsize=8.5, color=INK)
    ax.tick_params(axis="x", pad=2)
    ax.set_ylabel("Cancelled or no-show (%)")
    valid_rates = [rate(analysed[m]) for _, m, _ in groups if len(analysed[m])]
    ax.set_ylim(0, max(valid_rates) * 1.25 if valid_rates else 1)
    ax.set_title("All bookings", loc="left", fontsize=11, fontweight="bold")
    style(ax)

    # Right: mutually exclusive weather categories, split by city.
    ax = fig.add_subplot(gs[0, 1])
    w = 0.17
    tops = []
    for j, (name, mask, col) in enumerate(groups):
        for k, city in enumerate(CITY_COORDS):
            g = analysed[mask & (analysed.property_city == city)]
            v = rate(g)
            tops.append(0 if np.isnan(v) else v)
            x = k + (j - (len(groups) - 1) / 2) * (w + 0.025)
            ax.bar(x, 0 if np.isnan(v) else v, w, color=col,
                   label=name if k == 0 else None)
            ax.text(x, (0 if np.isnan(v) else v) + 0.8, "n/a" if np.isnan(v)
                    else f"{v:.0f}%", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(range(len(CITY_COORDS)))
    ax.set_xticklabels(list(CITY_COORDS), fontsize=11, color=INK)
    ax.set_ylim(0, max(tops) * 1.3 if tops else 1)
    ax.set_title("By city", loc="left", fontsize=11, fontweight="bold")
    ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=2)
    style(ax)

    # Plain-English verdict
    fig.text(0.07, 0.19, "What the data shows", fontsize=12, fontweight="bold")
    fig.text(0.07, 0.125, verdict(
        results["ALL|heavy_rain|not_completed"], "Heavy rain days"), fontsize=10.5)
    fig.text(0.07, 0.075, verdict(
        results["ALL|extreme_temp|not_completed"], "Extreme temperature days"), fontsize=10.5)

    if args.save and out_path is not None:
        fig.savefig(out_path, dpi=150, facecolor="white")
        log.info("Dashboard also saved to %s", out_path)
    if args.no_show:
        plt.close(fig)
        return
    if matplotlib.get_backend().lower() in ("agg", "pdf", "svg", "ps", "cairo", "template"):
        fallback = out_path or Path("dashboard.png")
        fig.savefig(fallback, dpi=150, facecolor="white")
        log.warning(
            "No interactive display found; dashboard saved to %s instead", fallback)
        plt.close(fig)
        return
    plt.show()  # opens the dashboard in a window; the script finishes when you close it


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="hotel_bookings.csv")
    ap.add_argument("--out", default="output")
    ap.add_argument("--rain-mm", type=float, default=15.6,
                    help="heavy-rain threshold (IMD 'heavy' starts at 64.5; ERA5 smooths extremes so 15.6 = IMD moderate+)")
    ap.add_argument("--extreme-pct", type=float, default=10,
                    help="extreme temperature = a city's hottest or coldest N%% of 2024 days (by daily max temp)")
    ap.add_argument("--short-lead", type=int, default=7,
                    help="days; bookings made <= this far ahead could see a forecast")
    ap.add_argument("--save", action="store_true",
                    help="also save the dashboard as a PNG in the output folder")
    ap.add_argument("--no-show", action="store_true",
                    help="do not open the dashboard window (tables still print)")
    ap.add_argument("--demo", action="store_true",
                    help="use SYNTHETIC weather (for offline pipeline testing only)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = "DEMO_" if args.demo else ""

    bookings, audit = load_bookings(args.csv)
    log.info("Data audit: %s", audit)
    start, end = f"{YEAR}-01-01", f"{YEAR}-12-31"

    session = requests.Session()
    frames = []
    for city in CITY_COORDS:
        w = synthetic_weather(city, start, end) if args.demo else fetch_city_weather(
            city, start, end, out_dir / "weather_cache", session)
        if w is not None:
            frames.append(w)
    weather = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["date", "precip_mm", "tmax_c", "property_city"])

    # Merge on (city, calendar date). Left join keeps every booking even if weather is missing.
    merged = bookings.merge(weather, left_on=["property_city", "checkin_date"], right_on=[
                            "property_city", "date"], how="left", validate="m:1")
    missing = int(merged["precip_mm"].isna().sum())
    log.info("Weather matched for %d/%d bookings (%d missing)",
             len(merged) - missing, len(merged), missing)
    analysed = merged.dropna(subset=["precip_mm", "tmax_c"]).copy()
    if analysed.empty:
        log.error(
            "No bookings have weather data; nothing to analyse. Check network access and rerun.")
        merged.to_csv(
            out_dir / f"{prefix}bookings_with_weather.csv", index=False)
        return

    hot_cut = weather.groupby("property_city")[
        "tmax_c"].quantile(1 - args.extreme_pct / 100)
    cold_cut = weather.groupby("property_city")[
        "tmax_c"].quantile(args.extreme_pct / 100)
    analysed["heavy_rain"] = analysed["precip_mm"] >= args.rain_mm
    analysed["extreme_temp"] = ((analysed["tmax_c"] >= analysed["property_city"].map(hot_cut)) |
                                (analysed["tmax_c"] <= analysed["property_city"].map(cold_cut)))
    analysed["short_lead"] = analysed["lead_days"] <= args.short_lead
    analysed["bad_weather"] = analysed["heavy_rain"] | analysed["extreme_temp"]
    analysed["month"] = analysed["checkin_date"].dt.month

    results = {"audit": audit, "weather_missing_rows": missing, "hot_cutoffs_c": hot_cut.round(
        1).to_dict(), "cold_cutoffs_c": cold_cut.round(1).to_dict(), "demo": args.demo}
    lines = []
    for name, sub in [("ALL", analysed)] + [(c, analysed[analysed.property_city == c]) for c in CITY_COORDS]:
        for flag in ["heavy_rain", "extreme_temp"]:
            for outcome in ["not_completed", "cancelled", "no_show"]:
                r = compare(sub, flag, outcome)
                results[f"{name}|{flag}|{outcome}"] = r
            lines.append(
                f"{name:7s} {flag:12s} not-completed: {fmt(results[f'{name}|{flag}|not_completed'])}")

    # Season-adjusted effect (within city-month), the check that separates weather from seasonality.
    adj = {}
    for flag in ["heavy_rain", "extreme_temp"]:
        adj[flag] = stratified_rd(analysed, flag)
        results[f"ALL|{flag}|season_adjusted"] = adj[flag]
        lines.append(f"ALL     {flag:12s} SEASON-ADJUSTED (within city-month): diff {adj[flag]['diff']*100:+.1f} pp, "
                     f"95% CI [{adj[flag]['ci'][0]*100:+.1f}, {adj[flag]['ci'][1]*100:+.1f}], p={adj[flag]['p']:.3f}, n={adj[flag]['n_used']}")

    # Non-obvious cut: does the weather effect depend on whether a forecast was knowable at booking time?
    short = analysed[analysed.short_lead]
    long_ = analysed[~analysed.short_lead]
    r_short, r_long = compare(
        short, "heavy_rain"), compare(long_, "heavy_rain")
    results["rain_short_lead"], results["rain_long_lead"] = r_short, r_long
    lines.append(f"RAIN | short lead (<= {args.short_lead}d): {fmt(r_short)}")
    lines.append(f"RAIN | long lead  (> {args.short_lead}d): {fmt(r_long)}")

    # Money analysis: cancelled/no-show booking value is at-risk booked value,
    # not confirmed cash loss. Only Completed bookings count as realized revenue.
    rain = analysed[analysed.heavy_rain]
    dry = analysed[~analysed.bad_weather]

    def money_metrics(group):
        booked_value = group["total_amount"].sum()
        realized = group.loc[group["booking_status"]
                             == "Completed", "total_amount"].sum()
        at_risk = group.loc[group["booking_status"].isin(
            ["Cancelled", "No-Show"]), "total_amount"].sum()
        return {
            "booked_value_inr": float(booked_value),
            "realized_revenue_inr": float(realized),
            "non_completed_value_inr": float(at_risk),
            "non_completed_value_pct": float(at_risk / booked_value) if booked_value else float("nan"),
        }

    rain_money = money_metrics(rain)
    dry_money = money_metrics(dry)
    value_rate_gap = rain_money["non_completed_value_pct"] - \
        dry_money["non_completed_value_pct"]
    benchmark_excess = value_rate_gap * rain_money["booked_value_inr"]
    results.update(
        heavy_rain_money=rain_money,
        normal_weather_money=dry_money,
        non_completed_value_rate_gap=float(value_rate_gap),
        benchmark_excess_non_completed_value_inr=float(benchmark_excess),
    )
    lines.append(
        f"Money | heavy-rain days: booked INR {rain_money['booked_value_inr']:,.0f}; "
        f"realized INR {rain_money['realized_revenue_inr']:,.0f}; "
        f"cancelled/no-show booking value INR {rain_money['non_completed_value_inr']:,.0f} "
        f"({rain_money['non_completed_value_pct']:.1%} of booked value)"
    )
    lines.append(
        f"Money | normal days: booked INR {dry_money['booked_value_inr']:,.0f}; "
        f"realized INR {dry_money['realized_revenue_inr']:,.0f}; "
        f"cancelled/no-show booking value INR {dry_money['non_completed_value_inr']:,.0f} "
        f"({dry_money['non_completed_value_pct']:.1%} of booked value)"
    )
    lines.append(
        f"Money | benchmark comparison: heavy-rain non-completed-value rate is "
        f"{value_rate_gap * 100:+.1f} pp versus normal days. Applying the normal-day rate "
        f"to heavy-rain booked value gives a descriptive benchmark difference of INR {benchmark_excess:,.0f}; "
        f"this is not a causal estimate of recoverable revenue."
    )

    report = "\n".join(lines)
    print("\n" + ("*** SYNTHETIC WEATHER - DEMO ONLY, NOT REAL FINDINGS ***\n" if args.demo else "") + report)

    # 3-4 sentence insight written from the computed numbers.
    r_rain, r_temp = results["ALL|heavy_rain|not_completed"], results["ALL|extreme_temp|not_completed"]

    def plain(res):
        d = res["diff"] * 100
        return (f"{abs(d):.1f} points {'higher' if d > 0 else 'lower'}" if res["p"] < 0.05
                else f"{d:+.1f} points, not clearly different from chance")

    insight = (
        f"Across {len(analysed)} Goa/Manali bookings checking in during 2024, {r_rain['rate_flag']:.1%} of guests arriving on heavy-rain days "
        f"(>= {args.rain_mm} mm) cancelled or no-showed, versus {r_rain['rate_base']:.1%} on normal days ({plain(r_rain)}). "
        f"On extreme-temperature days (a city's hottest or coldest {args.extreme_pct:.0f}%) the rate was {r_temp['rate_flag']:.1%} "
        f"({plain(r_temp)}). "
        f"Rain mostly falls in certain months, so I also compared days within the same month, which gives a rain gap of "
        f"{adj['heavy_rain']['diff']*100:+.1f} points (p={adj['heavy_rain']['p']:.2f}), a check the bookings data alone could never make. "
        f"In money terms, cancelled/no-show bookings represented {rain_money['non_completed_value_pct']:.1%} of heavy-rain booked value "
        f"versus {dry_money['non_completed_value_pct']:.1%} on normal days. "
        f"Applying the normal-day rate to heavy-rain booked value gives a descriptive benchmark difference of "
        f"INR {benchmark_excess:,.0f}, not a causal estimate of recoverable revenue."
    )
    print("\nWHAT THE DATA SHOWS\n  " + verdict(r_rain, "Heavy rain days") +
          "\n  " + verdict(r_temp, "Extreme temperature days"))
    # Mutually exclusive summary groups; these counts must sum to len(analysed).
    both_conditions = analysed.heavy_rain & analysed.extreme_temp
    heavy_only = analysed.heavy_rain & ~analysed.extreme_temp
    extreme_only = analysed.extreme_temp & ~analysed.heavy_rain
    normal_only = ~analysed.bad_weather
    groups_ = [
        ("Normal days", normal_only),
        ("Heavy rain only", heavy_only),
        ("Extreme temperature only", extreme_only),
        ("Both conditions", both_conditions),
    ]
    table = pd.DataFrame({
        "Group": [n for n, _ in groups_],
        "Bookings": [int(m.sum()) for _, m in groups_],
        "Cancelled %": [
            analysed.loc[m, "cancelled"].mean(
            ) * 100 if m.sum() else float("nan")
            for _, m in groups_
        ],
        "No-show %": [
            analysed.loc[m, "no_show"].mean(
            ) * 100 if m.sum() else float("nan")
            for _, m in groups_
        ],
        "Booked value (INR)": [analysed.loc[m, "total_amount"].sum() for _, m in groups_],
        "Realized revenue (INR)": [analysed.loc[m & (analysed["booking_status"] == "Completed"), "total_amount"].sum() for _, m in groups_],
        "Cancelled/no-show value (INR)": [analysed.loc[m & (analysed["booking_status"].isin(["Cancelled", "No-Show"])), "total_amount"].sum() for _, m in groups_],
    }).round(1)
    group_total = sum(int(m.sum()) for _, m in groups_)
    both_count = int(both_conditions.sum())
    print(
        f"\nWeather-condition overlap: {both_count} bookings experienced both conditions.")
    print(
        f"Mutually exclusive category total: {group_total} / {len(analysed)} bookings.")
    print("\nSUMMARY TABLE\n" + table.to_string(index=False))
    print("\nINSIGHT DRAFT (edit wording; verify the claim matches the p-values):\n" + insight)

    # Outputs
    merged.to_csv(out_dir / f"{prefix}bookings_with_weather.csv", index=False)
    (out_dir / f"{prefix}results.json").write_text(
        json.dumps(results, indent=2, default=str))
    (out_dir / f"{prefix}insight.txt").write_text(
        ("SYNTHETIC DEMO - NOT REAL\n" if args.demo else "") + report + "\n\n" + insight + "\n")

    try:
        build_dashboard(analysed, results, args,
                        out_dir / f"{prefix}dashboard.png")
    except ImportError:
        log.warning("matplotlib not installed; skipping dashboard")


if __name__ == "__main__":
    main()
