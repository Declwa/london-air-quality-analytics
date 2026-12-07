
import pandas as pd

from analysis import (
    eligible_measurements,
    station_summary,
    HISTORY_DAYS,
)
from data import historical_data, live_data

WHO_GUIDELINES = {
    "PM25": 15,
    "PM10": 45,
    "NO2": 25,
}

MIN_DAILY_HOURS = 18


def daily_exceedances(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate valid daily means and WHO guideline exceedances."""
    daily = (
        df.assign(date=df["timestamp"].dt.floor("D"))
        .groupby([
            "site_code", "site_name", "site_type",
            "pollutant", "date"
        ])["concentration"]
        .agg(daily_mean="mean", valid_hours="count")
        .reset_index()
    )

    daily = daily[daily["valid_hours"] >= MIN_DAILY_HOURS].copy()

    daily["guideline"] = (
        daily["pollutant"].map(WHO_GUIDELINES).astype(float)
    )

    daily["exceeded"] = daily["daily_mean"] > daily["guideline"]

    daily["excess"] = (
        daily["daily_mean"] - daily["guideline"]
    ).clip(lower=0)

    daily["relative_excess"] = daily["excess"] / daily["guideline"]

    return daily


def health_summary(daily: pd.DataFrame) -> pd.DataFrame:
    """Summarise the frequency and severity of elevated pollution."""
    summary = (
        daily.groupby([
            "site_code", "site_name", "site_type", "pollutant"
        ])
        .agg(
            valid_days=("daily_mean", "count"),
            exceedance_days=("exceeded", "sum"),
            cumulative_excess=("excess", "sum"),
            normalised_burden=("relative_excess", "mean"),
        )
        .reset_index()
    )

    summary["exceedance_pct"] = (
        100 * summary["exceedance_days"] / summary["valid_days"]
    )

    summary["mean_excess"] = (
        summary["cumulative_excess"]
        / summary["exceedance_days"].where(
            summary["exceedance_days"] > 0
        )
    ).fillna(0)

    summary["normalised_burden"] *= 100

    return summary


def environment_comparison(summary: pd.DataFrame) -> pd.DataFrame:
    """Compare equally weighted station-level exceedance metrics."""
    return (
        summary.groupby(["pollutant", "site_type"])
        .agg(
            stations=("site_code", "nunique"),
            exceedance_pct=("exceedance_pct", "mean"),
            normalised_burden=("normalised_burden", "mean"),
        )
        .reset_index()
    )


def main():
    history = historical_data(live_data(), days=HISTORY_DAYS)
    stations = station_summary(history, days=HISTORY_DAYS)
    valid = eligible_measurements(history, stations)

    daily = daily_exceedances(valid)
    summary = health_summary(daily)

    print("PUBLIC HEALTH ASSESSMENT")
    print(f"Valid station-pollutant days: {len(daily):,}")
    print(f"WHO guideline exceedances: {daily['exceeded'].sum():,}")

    print("\nSTATION-LEVEL EXCEEDANCE ANALYSIS")
    columns = [
        "site_code", "pollutant", "valid_days",
        "exceedance_days", "exceedance_pct",
        "mean_excess", "normalised_burden"
    ]

    ranked = summary.sort_values(
        ["pollutant", "normalised_burden"],
        ascending=[True, False]
    )

    print(ranked[columns].round(2).to_string(index=False))

    print("\nROADSIDE VS URBAN BACKGROUND")
    comparison = environment_comparison(summary)
    print(comparison.round(2).to_string(index=False))

    print("\nHIGHEST POLLUTION BURDEN BY POLLUTANT")
    hotspots = ranked.groupby("pollutant").head(1)
    print(hotspots[[
        "pollutant", "site_name",
        "exceedance_pct", "normalised_burden"
    ]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
