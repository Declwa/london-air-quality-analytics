
import pandas as pd

from data import historical_data, live_data

HISTORY_DAYS = 90
MIN_COVERAGE = 0.75


def station_summary(df: pd.DataFrame, days: int = 90) -> pd.DataFrame:
    """Summarise pollution levels and measurement coverage by station."""
    summary = (
        df.groupby(["site_code", "site_name", "site_type", "pollutant"])
        ["concentration"]
        .agg(
            observations="count",
            mean="mean",
            median="median",
            p95=lambda x: x.quantile(0.95),
            maximum="max",
        )
        .reset_index()
    )

    summary["coverage_pct"] = 100 * summary["observations"] / (days * 24)
    summary["eligible"] = summary["coverage_pct"] >= 100 * MIN_COVERAGE

    return summary


def eligible_measurements(df: pd.DataFrame, summary: pd.DataFrame):
    """Retain valid observations from sufficiently monitored sites."""
    eligible = summary.loc[
        summary["eligible"], ["site_code", "pollutant"]
    ]

    return df.merge(eligible, on=["site_code", "pollutant"]).dropna(
        subset=["concentration"]
    )


def hourly_pattern(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate typical hourly pollution using London local time."""
    local_time = df["timestamp"].dt.tz_convert("Europe/London")

    return (
        df.assign(hour=local_time.dt.hour)
        .groupby(["site_code", "pollutant", "hour"])["concentration"]
        .mean()
        .groupby(["pollutant", "hour"])
        .mean()
        .rename("mean_concentration")
        .reset_index()
    )


def station_type_comparison(summary: pd.DataFrame) -> pd.DataFrame:
    """Compare equally weighted station means by monitoring environment."""
    return (
        summary[summary["eligible"]]
        .groupby(["pollutant", "site_type"])["mean"]
        .agg(stations="count", mean_concentration="mean")
        .reset_index()
    )


def main():
    live = live_data()

    print("LIVE AIR QUALITY")
    print(f"Latest bulletin (UTC): {live['timestamp'].max()}")
    print(f"Monitoring stations: {live['site_code'].nunique()}")
    print(f"Valid air quality indices: {live['aqi'].count()} / {len(live)}")

    print("\nRetrieving 90 days of historical measurements...")
    history = historical_data(live, days=HISTORY_DAYS)

    print("\nHISTORICAL DATA")
    print(f"Records: {len(history):,}")
    print(f"Stations: {history['site_code'].nunique()}")
    print(f"First observation: {history['timestamp'].min()}")
    print(f"Last observation: {history['timestamp'].max()}")
    print(f"Missing concentrations: {history['concentration'].isna().sum():,}")

    summary = station_summary(history, days=HISTORY_DAYS)
    valid = eligible_measurements(history, summary)

    print("\nSTATION SUMMARY")
    columns = [
        "site_code", "pollutant", "site_type",
        "mean", "median", "p95", "coverage_pct", "eligible"
    ]
    print(summary[columns].round(2).to_string(index=False))

    print("\nSTATION TYPE COMPARISON")
    print(station_type_comparison(summary).round(2).to_string(index=False))

    print("\nHIGHEST AVERAGE CONCENTRATIONS")
    hotspots = (
        summary[summary["eligible"]]
        .sort_values("mean", ascending=False)
        .groupby("pollutant")
        .head(3)
    )
    print(hotspots[[
        "pollutant", "site_name", "mean", "p95"
    ]].round(2).to_string(index=False))

    print("\nPEAK POLLUTION HOURS (LONDON TIME)")
    hourly = hourly_pattern(valid)
    peaks = (
        hourly.sort_values("mean_concentration", ascending=False)
        .groupby("pollutant")
        .head(1)
    )
    print(peaks.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
