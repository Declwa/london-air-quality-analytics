
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

BASE_URL = "https://api.erg.ic.ac.uk/AirQuality"
POLLUTANTS = ("PM25", "PM10", "NO2")
HISTORICAL_SITES = (
    "BT4", "CW3", "EN4", "GB6",
    "HP1", "ME2", "TH2", "TL5",
)


def fetch_data(endpoint: str) -> dict:
    """Retrieve JSON data from the air quality API."""
    response = requests.get(f"{BASE_URL}/{endpoint}", timeout=60)
    response.raise_for_status()
    return response.json()


def as_list(value):
    """Normalise single objects and lists returned by the API."""
    return value if isinstance(value, list) else [value] if value else []


def live_data() -> pd.DataFrame:
    """Return current air quality indices and station information."""
    payload = fetch_data("Hourly/MonitoringIndex/GroupName=London/Json")

    rows = [
        {
            "borough": authority["@LocalAuthorityName"],
            "site_code": site["@SiteCode"],
            "site_name": site["@SiteName"],
            "site_type": site["@SiteType"],
            "latitude": site["@Latitude"],
            "longitude": site["@Longitude"],
            "timestamp": site["@BulletinDate"],
            "pollutant": species["@SpeciesCode"],
            "aqi": species["@AirQualityIndex"],
            "band": species["@AirQualityBand"],
            "source": species.get("@IndexSource"),
        }
        for authority in as_list(
            payload["HourlyAirQualityIndex"]["LocalAuthority"]
        )
        for site in as_list(authority.get("Site"))
        for species in as_list(site.get("Species"))
    ]

    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    for column in ["latitude", "longitude", "aqi"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df["aqi"] = df["aqi"].where(df["aqi"].between(1, 10))
    return df


def select_stations(live: pd.DataFrame) -> pd.DataFrame:
    """Return the fixed historical monitoring cohort."""
    columns = ["site_code", "site_name", "site_type", "borough"]

    return (
        live.loc[live["site_code"].isin(HISTORICAL_SITES), columns]
        .drop_duplicates("site_code")
    )


def station_history(site: str, pollutant: str, start, end) -> pd.DataFrame:
    """Retrieve hourly concentrations for one station and pollutant."""
    endpoint = (
        f"Data/SiteSpecies/SiteCode={site}/SpeciesCode={pollutant}/"
        f"StartDate={start}/EndDate={end}/Json"
    )
    payload = fetch_data(endpoint)
    records = as_list(payload.get("RawAQData", {}).get("Data"))

    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records).rename(columns={
        "@MeasurementDateGMT": "timestamp",
        "@Value": "concentration",
    })

    return df.assign(site_code=site, pollutant=pollutant)[
        ["timestamp", "concentration", "site_code", "pollutant"]
    ]


def historical_data(live: pd.DataFrame, days: int = 90) -> pd.DataFrame:
    """Collect recent hourly measurements from the selected stations."""
    stations = select_stations(live)
    end = pd.Timestamp.now(tz="UTC").normalize()
    start = (end - pd.Timedelta(days=days)).date()
    end = end.date()

    pairs = live[
        live["site_code"].isin(stations["site_code"])
        & live["pollutant"].isin(POLLUTANTS)
    ][["site_code", "pollutant"]].drop_duplicates()

    jobs = [
        (site, pollutant, start, end)
        for site, pollutant in pairs.itertuples(index=False, name=None)
    ]

    with ThreadPoolExecutor(max_workers=3) as pool:
        frames = list(pool.map(lambda job: station_history(*job), jobs))

    available = [frame for frame in frames if not frame.empty]

    if not available:
        raise ValueError("No historical measurements were returned.")

    df = pd.concat(available, ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["concentration"] = pd.to_numeric(
        df["concentration"], errors="coerce"
    )

    dates = df["timestamp"].dt.date
    df = df[dates.ge(start) & dates.lt(end)]
    df = df.drop_duplicates(["site_code", "pollutant", "timestamp"])

    return df.merge(stations, on="site_code", validate="many_to_one")
