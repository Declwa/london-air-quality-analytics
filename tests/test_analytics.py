
import numpy as np
import pandas as pd
import pytest

from data import as_list
from analysis import station_summary, eligible_measurements
from health import daily_exceedances, health_summary
from forecast import make_features, evaluate_model, forecast_next_day


@pytest.fixture
def measurements():
    return pd.DataFrame({
        "timestamp": pd.date_range(
            "2026-01-01", periods=24, freq="h", tz="UTC"
        ),
        "site_code": "TEST",
        "site_name": "Test Station",
        "site_type": "Roadside",
        "pollutant": "PM25",
        "concentration": 20.0,
    })


@pytest.fixture
def series():
    hours = np.arange(90 * 24)

    return pd.Series(
        20 + 5 * np.sin(2 * np.pi * hours / 24),
        index=pd.date_range(
            "2026-01-01", periods=len(hours), freq="h", tz="UTC"
        ),
    )


def test_api_object_normalisation():
    assert as_list({"value": 1}) == [{"value": 1}]
    assert as_list(None) == []


def test_station_mean(measurements):
    result = station_summary(measurements, days=1)
    assert result["mean"].iloc[0] == pytest.approx(20)


def test_complete_station_coverage(measurements):
    result = station_summary(measurements, days=1)
    assert result["coverage_pct"].iloc[0] == pytest.approx(100)


def test_insufficient_station_coverage(measurements):
    measurements.loc[:6, "concentration"] = np.nan
    result = station_summary(measurements, days=1)
    assert not result["eligible"].iloc[0]


def test_ineligible_measurements_excluded(measurements):
    measurements.loc[:6, "concentration"] = np.nan
    summary = station_summary(measurements, days=1)
    assert eligible_measurements(measurements, summary).empty


def test_daily_guideline_exceedance(measurements):
    daily = daily_exceedances(measurements)
    assert daily["exceeded"].iloc[0]
    assert daily["excess"].iloc[0] == pytest.approx(5)


def test_guideline_boundary(measurements):
    measurements["concentration"] = 15.0
    daily = daily_exceedances(measurements)
    assert not daily["exceeded"].iloc[0]


def test_incomplete_day_excluded(measurements):
    measurements.loc[:6, "concentration"] = np.nan
    assert daily_exceedances(measurements).empty


def test_normalised_pollution_burden(measurements):
    result = health_summary(daily_exceedances(measurements))
    assert result["normalised_burden"].iloc[0] == pytest.approx(
        100 * 5 / 15
    )


def test_forecast_lag_alignment(series):
    features = make_features(series)
    assert features["lag_24"].iloc[24] == pytest.approx(series.iloc[0])
    assert features["lag_168"].iloc[168] == pytest.approx(series.iloc[0])


def test_model_evaluation(series):
    results = evaluate_model(series)
    assert len(results) == 2
    assert results["observations"].nunique() == 1
    assert (results[["MAE", "RMSE"]] >= 0).all().all()


def test_forecast_horizon(series):
    result = forecast_next_day(series)
    assert len(result) == 24
    assert result.index[0] == series.index[-1] + pd.Timedelta(hours=1)
    assert result["predicted"].notna().all()
    assert (result["predicted"] >= 0).all()
