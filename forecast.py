
import numpy as np
import pandas as pd

from data import station_history

SITE = "ME2"
POLLUTANT = "PM25"
HISTORY_DAYS = 90
TEST_HOURS = 14 * 24
FORECAST_HOURS = 24

FEATURES = ["lag_24", "lag_168", "hour_sin", "hour_cos"]


def load_series() -> pd.Series:
    """Retrieve recent hourly PM2.5 measurements directly from the API."""
    now = pd.Timestamp.now(tz="UTC").floor("h")
    start = (now - pd.Timedelta(days=HISTORY_DAYS)).date()
    end = (now + pd.Timedelta(days=1)).date()

    df = station_history(SITE, POLLUTANT, start, end)

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["concentration"] = pd.to_numeric(
        df["concentration"], errors="coerce"
    )

    series = (
        df.loc[df["timestamp"] < now]
        .drop_duplicates("timestamp")
        .set_index("timestamp")["concentration"]
        .sort_index()
        .dropna()
        .asfreq("h")
    )

    return series


def make_features(series: pd.Series) -> pd.DataFrame:
    """Construct features using only previous observations."""
    hour = series.index.tz_convert("Europe/London").hour
    angle = 2 * np.pi * hour / 24

    return pd.DataFrame({
        "actual": series,
        "lag_24": series.shift(24),
        "lag_168": series.shift(168),
        "hour_sin": np.sin(angle),
        "hour_cos": np.cos(angle),
    })


def design_matrix(df: pd.DataFrame) -> np.ndarray:
    """Return regression features with an intercept."""
    return np.column_stack([
        np.ones(len(df)),
        df[FEATURES].to_numpy(),
    ])


def fit_model(df: pd.DataFrame) -> np.ndarray:
    """Estimate regression coefficients using least squares."""
    train = df.dropna(subset=["actual", *FEATURES])

    return np.linalg.lstsq(
        design_matrix(train),
        train["actual"].to_numpy(),
        rcond=None,
    )[0]


def predict(df: pd.DataFrame, coefficients) -> np.ndarray:
    """Predict non-negative pollutant concentrations."""
    return np.clip(design_matrix(df) @ coefficients, 0, None)


def evaluate_model(series: pd.Series) -> pd.DataFrame:
    """Evaluate both models on the same chronological test observations."""
    features = make_features(series)
    train = features.iloc[:-TEST_HOURS]
    test = features.iloc[-TEST_HOURS:].dropna()

    coefficients = fit_model(train)

    predictions = {
        "Seasonal naive": test["lag_24"].to_numpy(),
        "Seasonal regression": predict(test, coefficients),
    }

    results = []

    for model, predicted in predictions.items():
        error = test["actual"].to_numpy() - predicted

        results.append({
            "model": model,
            "observations": len(test),
            "MAE": np.abs(error).mean(),
            "RMSE": np.sqrt(np.square(error).mean()),
        })

    return pd.DataFrame(results)


def forecast_next_day(series: pd.Series) -> pd.DataFrame:
    """Generate a 24-hour forecast from the latest available reading."""
    coefficients = fit_model(make_features(series))

    future_index = pd.date_range(
        start=series.index[-1] + pd.Timedelta(hours=1),
        periods=FORECAST_HOURS,
        freq="h",
    )

    extended = series.reindex(series.index.union(future_index))
    future = make_features(extended).loc[future_index]

    return pd.DataFrame({
        "baseline": future["lag_24"],
        "predicted": predict(future, coefficients),
    })


def main():
    series = load_series()

    print("PM2.5 TIME-SERIES FORECASTING")
    print("Station: Merton - Merton Road")
    print(f"Hourly records: {len(series):,}")
    print(f"Available measurements: {series.count():,}")
    print(f"Coverage: {100 * series.notna().mean():.2f}%")
    print(f"Latest measurement (UTC): {series.index[-1]}")

    print("\nMODEL EVALUATION — FINAL 14 DAYS")
    results = evaluate_model(series)
    print(results.round(3).to_string(index=False))

    baseline, regression = results["MAE"]
    improvement = 100 * (baseline - regression) / baseline
    print(f"\nMAE improvement over baseline: {improvement:.2f}%")

    print("\n24-HOUR FORECAST (UTC, µg/m³)")
    forecast = forecast_next_day(series)
    print(forecast.round(2).to_string())
    print(f"\nAvailable predictions: {forecast['predicted'].count()} / 24")


if __name__ == "__main__":
    main()
