#!/usr/bin/env python3
"""
Amsterdam Housing Value Forecast
---------------------------------
Given a pair of coordinates (latitude, longitude), this program:
  1. Identifies the area polygon that contains the point for each year (2020-2025)
  2. Extracts the mid-point of the housing value band (€/m²) for each year
  3. Fits a linear regression and forecasts future values
  4. Prints a summary table and saves a forecast chart

Usage:
    python3 forecast.py <lat> <lng> [--years 3]
    python3 forecast.py 52.3676 4.9041            # Amsterdam Centrum
    python3 forecast.py 52.3676 4.9041 --years 5  # Forecast 5 years ahead
"""

import csv
import sys
import argparse
from pathlib import Path
from typing import Optional

import numpy as np
from shapely.geometry import Point
from shapely.wkt import loads as wkt_loads
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

DATA_DIR = Path(__file__).parent / "prices"
HISTORICAL_YEARS = [2020, 2021, 2022, 2023, 2024, 2025]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def parse_price_midpoint(label: str) -> float:
    """Return the midpoint of a price band string like '4668-5334'."""
    lo_str, hi_str = label.strip().split("-")
    return (int(lo_str) + int(hi_str)) / 2.0


def load_year(year: int) -> list:
    """
    Load all area records for *year*.
    Each record: {polygon, price, label, lng, lat}
    """
    path = DATA_DIR / f"WONINGWAARDE_{year}.csv"
    if not path.exists():
        return []

    areas = []
    with open(path, encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh, delimiter=";")
        for row in reader:
            try:
                polygon = wkt_loads(row["WKT_LNG_LAT"])
                price = parse_price_midpoint(row["LABEL"])
                areas.append(
                    {
                        "polygon": polygon,
                        "price": price,
                        "label": row["LABEL"],
                        "lng": float(row["LNG"]),
                        "lat": float(row["LAT"]),
                    }
                )
            except (ValueError, KeyError):
                continue
    return areas


# ---------------------------------------------------------------------------
# Spatial matching
# ---------------------------------------------------------------------------

def find_area(areas: list, lng: float, lat: float) -> Optional[dict]:
    """
    Return the area record that contains (lng, lat).
    Falls back to the nearest centroid if no polygon contains the point.
    """
    if not areas:
        return None

    point = Point(lng, lat)

    # 1. Exact containment (preferred)
    for area in areas:
        if area["polygon"].contains(point):
            return area

    # 2. Nearest-centroid fallback (handles points on borders / tiny gaps)
    nearest = min(
        areas,
        key=lambda a: point.distance(Point(a["lng"], a["lat"])),
    )
    return nearest


# ---------------------------------------------------------------------------
# Forecasting
# ---------------------------------------------------------------------------

def build_forecast(
    lat: float,
    lng: float,
    n_forecast_years: int = 5,
    plot: bool = True,
    save_plot: bool = True,
    output_path: Optional[Path] = None,
) -> dict:
    """
    Main entry point.  Returns a dict with keys:
      historical   – {year: price}
      forecast     – {year: price}
      trend        – €/m² per year (slope)
      r2           – R² of fit
    """
    # --- collect historical prices ---
    historical = {}
    for year in HISTORICAL_YEARS:
        areas = load_year(year)
        match = find_area(areas, lng, lat)
        if match:
            historical[year] = match

    if not historical:
        print(
            "ERROR: No data found for the given coordinates.\n"
            "Are these coordinates inside Amsterdam? "
            "Expected range: lat 52.28–52.43, lng 4.73–5.08"
        )
        sys.exit(1)

    years_hist = sorted(historical.keys())
    prices_hist = [historical[y]["price"] for y in years_hist]

    # --- regression ---
    X = np.array(years_hist, dtype=float).reshape(-1, 1)
    y = np.array(prices_hist, dtype=float)

    model = LinearRegression()
    model.fit(X, y)

    last_year = max(years_hist)
    forecast_years = list(range(last_year + 1, last_year + n_forecast_years + 1))
    X_fc = np.array(forecast_years, dtype=float).reshape(-1, 1)
    prices_fc = model.predict(X_fc)

    slope = float(model.coef_[0])
    r2 = float(model.score(X, y))
    std_err = float(np.std(y - model.predict(X)))

    # --- print table ---
    _print_table(lat, lng, years_hist, prices_hist, historical,
                 forecast_years, prices_fc, slope, r2)

    # --- plot ---
    if plot:
        out = output_path or Path("forecast.png")
        _plot(
            lat, lng,
            years_hist, prices_hist,
            forecast_years, prices_fc,
            std_err, slope, r2,
            save_path=out if save_plot else None,
        )

    result = {
        "historical": {y: historical[y]["price"] for y in years_hist},
        "forecast": dict(zip(forecast_years, prices_fc.tolist())),
        "trend": slope,
        "r2": r2,
    }
    return result


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def _print_table(
    lat, lng,
    years_hist, prices_hist, historical,
    forecast_years, prices_fc,
    slope, r2,
):
    print(f"\n{'='*62}")
    print(f"  Amsterdam Housing Value Forecast")
    print(f"  Location : lat {lat}, lng {lng}")
    print(f"{'='*62}")
    print(f"  {'Year':<7} {'Value (€/m²)':>13}  {'Type':<12} Price Band")
    print(f"  {'-'*56}")

    for year, price in zip(years_hist, prices_hist):
        label = historical[year]["label"]
        print(f"  {year:<7} {price:>12,.0f}  {'Historical':<12} {label}")

    if forecast_years:
        print(f"  {'-'*56}")
        for year, price in zip(forecast_years, prices_fc):
            price_capped = max(0, price)  # prices can't go negative
            print(f"  {year:<7} {price_capped:>12,.0f}  {'Forecast'}")

    sign = "+" if slope >= 0 else ""
    print(f"\n  Trend : {sign}{slope:,.0f} €/m² per year")
    print(f"  R²    : {r2:.3f}  (fit quality on historical data)")
    print(f"{'='*62}\n")


def _plot(
    lat, lng,
    years_hist, prices_hist,
    forecast_years, prices_fc,
    std_err, slope, r2,
    save_path: Optional[Path],
):
    fig, ax = plt.subplots(figsize=(12, 6.5))

    fc_arr = np.maximum(prices_fc, 0)

    # Historical line
    ax.plot(
        years_hist, prices_hist,
        "o-", color="#2c7bb6", linewidth=2.5, markersize=9,
        label="Historical (€/m²)",
        zorder=3,
    )

    # Forecast line
    ax.plot(
        forecast_years, fc_arr,
        "s--", color="#d7191c", linewidth=2, markersize=8,
        label="Forecast (linear trend)",
        zorder=3,
    )

    # 95 % confidence band
    ax.fill_between(
        forecast_years,
        fc_arr - 1.96 * std_err,
        fc_arr + 1.96 * std_err,
        color="#d7191c", alpha=0.12,
        label="95 % confidence interval",
    )

    # --- Annual growth % labels ---
    all_years  = years_hist + forecast_years
    all_prices = list(prices_hist) + list(fc_arr)

    for i in range(1, len(all_years)):
        prev  = all_prices[i - 1]
        curr  = all_prices[i]
        if prev == 0:
            continue
        pct   = (curr - prev) / prev * 100
        sign  = "+" if pct >= 0 else ""
        label = f"{sign}{pct:.1f}%"

        is_forecast = all_years[i] in forecast_years
        color       = "#d7191c" if is_forecast else "#2c7bb6"

        # Place label above the data point with a small vertical offset
        y_mid = (prev + curr) / 2
        x_mid = (all_years[i - 1] + all_years[i]) / 2
        ax.annotate(
            label,
            xy=(x_mid, y_mid),
            xytext=(0, 14),
            textcoords="offset points",
            ha="center", va="bottom",
            fontsize=8.5,
            color=color,
            fontweight="bold",
        )

    # Trend annotation
    sign = "+" if slope >= 0 else ""
    ax.annotate(
        f"Trend: {sign}{slope:,.0f} €/m²/yr  |  R² = {r2:.3f}",
        xy=(0.03, 0.04),
        xycoords="axes fraction",
        fontsize=9.5,
        color="grey",
    )

    ax.set_xlabel("Year", fontsize=12)
    ax.set_ylabel("Housing Value (€/m²)", fontsize=12)
    ax.set_title(
        f"Amsterdam Housing Value Forecast\n"
        f"Coordinates: lat {lat}, lng {lng}",
        fontsize=13,
    )
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"€{v:,.0f}"))
    ax.set_xticks(years_hist + forecast_years)
    ax.tick_params(axis="x", rotation=30)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"  Chart saved → {save_path.resolve()}")

    plt.show()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Forecast Amsterdam housing values for a given location.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("lat", type=float, help="Latitude  (e.g. 52.3676)")
    parser.add_argument("lng", type=float, help="Longitude (e.g. 4.9041)")
    parser.add_argument(
        "--years",
        type=int,
        default=5,
        metavar="N",
        help="Number of years to forecast ahead (default: 5)",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip the chart (text output only)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("forecast.png"),
        metavar="FILE",
        help="Output path for the chart image (default: forecast.png)",
    )
    args = parser.parse_args()

    build_forecast(
        lat=args.lat,
        lng=args.lng,
        n_forecast_years=args.years,
        plot=not args.no_plot,
        save_plot=True,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
