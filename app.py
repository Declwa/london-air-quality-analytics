
import pandas as pd
import plotly.express as px
import streamlit as st
import folium
from streamlit_folium import st_folium
import requests

from data import live_data, historical_data
from analysis import station_summary, eligible_measurements
from health import daily_exceedances, health_summary, environment_comparison
from forecast import load_series, evaluate_model, forecast_next_day

st.set_page_config(
    page_title="London Air Quality Observatory",
    page_icon="🌿",
    layout="wide",
)

LABELS = {"NO2": "NO₂", "PM10": "PM10", "PM25": "PM2.5"}
COLOURS = ["#187F80", "#D97757", "#4878A8"]
ENVIRONMENT_COLOURS = {
    "Roadside": "#D97757",
    "Urban Background": "#187F80",
}


@st.cache_data(ttl=900, show_spinner=False)
def get_live():
    return live_data()

@st.cache_data(ttl=86400, show_spinner=False)
def get_boundaries():
    """Retrieve London borough boundaries from the GLA."""
    url = (
        "https://gis.london.gov.uk/arcgis/rest/services/apps/"
        "Air_Quality_map_service_01/MapServer/0/query"
    )

    params = {
        "where": "1=1",
        "outFields": "*",
        "returnGeometry": "true",
        "outSR": 4326,
        "geometryPrecision": 5,
        "f": "geojson",
    }

    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()

    boundaries = response.json()

    if not boundaries.get("features"):
        raise ValueError("No London borough boundaries returned.")

    return boundaries


@st.cache_data(ttl=21600, show_spinner="Retrieving historical measurements...")
def get_analysis(day):
    history = historical_data(get_live(), days=90)
    summary = station_summary(history)
    valid = eligible_measurements(history, summary)
    daily = daily_exceedances(valid)
    return history, valid, daily, health_summary(daily)


@st.cache_data(ttl=900, show_spinner="Calculating forecasts...")
def get_forecast():
    series = load_series()
    return series, evaluate_model(series), forecast_next_day(series)


def chart(fig):
    fig.update_layout(
        margin=dict(l=10, r=10, t=45, b=10),
        font=dict(size=13),
        legend_title_text="",
    )
    st.plotly_chart(fig, use_container_width=True)



@st.fragment(run_every="15m")
def live_panel():
    live = get_live()

    st.subheader("Live air quality monitoring")

    pollutant = st.selectbox("Pollutant", LABELS, format_func=LABELS.get)
    selected = live[live["pollutant"].eq(pollutant)]
    valid = selected.dropna(subset=["aqi"])
    mapped = valid.dropna(subset=["latitude", "longitude"])

    a, b, c = st.columns(3)
    a.metric("Monitoring stations", selected["site_code"].nunique())
    b.metric("Available indices", len(valid))
    c.metric("Data availability", f"{len(valid) / max(len(selected), 1):.1%}")

    st.caption(f"Latest bulletin (UTC): {live['timestamp'].max()}")

    if mapped.empty:
        st.warning("No valid geographical observations available.")
        return

    colours = {
        "Low": "#27966F",
        "Moderate": "#E8B34D",
        "High": "#D97757",
        "Very High": "#9C273C",
    }

    london = folium.Map(
        location=[51.5074, -0.1278],
        zoom_start=10,
        tiles=None,
    )

    boundaries = folium.GeoJson(
        get_boundaries(),
        name="London boroughs",
        style_function=lambda _: {
            "fillColor": "#E8EEEE",
            "color": "#879BA3",
            "weight": 1,
            "fillOpacity": 0.7,
        },
    ).add_to(london)

    london.fit_bounds(boundaries.get_bounds())

    for row in mapped.itertuples():
        colour = colours.get(row.band, "#808080")

        folium.CircleMarker(
            location=[row.latitude, row.longitude],
            radius=7,
            color=colour,
            fill=True,
            fill_opacity=0.85,
            tooltip=f"{row.site_name} | AQI: {row.aqi:.0f} | {row.band}",
            popup=f"{row.borough} | {row.site_type} | {row.source}",
        ).add_to(london)

    st_folium(
        london,
        use_container_width=True,
        height=450,
        returned_objects=[],
    )

    st.caption("Geographical boundaries: Greater London Authority.")

    st.markdown(
        "🟢 Low　 🟡 Moderate　 🟠 High　 🔴 Very high"
    )

    with st.expander("View monitoring station data"):
        st.dataframe(
            selected[["site_name", "site_type", "aqi", "band", "source"]],
            hide_index=True,
        )

    st.caption(
        "UK Daily Air Quality Index: 1–10. Missing indices are "
        "excluded from the map. Some indices use trigger estimates."
    )



def health_panel():
    day = pd.Timestamp.now(tz="UTC").date().isoformat()
    history, valid, daily, summary = get_analysis(day)

    pollutant = st.selectbox(
        "Historical pollutant", LABELS, format_func=LABELS.get
    )
    selected = summary[summary["pollutant"].eq(pollutant)]
    days = daily[daily["pollutant"].eq(pollutant)]
    hourly = valid[valid["pollutant"].eq(pollutant)].copy()

    if selected.empty:
        st.warning("Insufficient historical coverage for this pollutant.")
        return

    a, b, c = st.columns(3)
    a.metric("Historical records", f"{len(history):,}")
    b.metric("Eligible stations", selected["site_code"].nunique())
    c.metric("Guideline exceedance days", f"{days['exceeded'].sum():,}")

    chart(px.bar(
        selected.sort_values("normalised_burden"),
        x="normalised_burden", y="site_name",
        color="site_type", orientation="h",
        color_discrete_map=ENVIRONMENT_COLOURS,
        hover_data=["valid_days", "exceedance_pct", "mean_excess"],
                category_orders={
            "site_name": selected.sort_values(
                "normalised_burden"
            )["site_name"].tolist()
        },

        title="Pollution severity by monitoring station",
        labels={"normalised_burden": "Normalised burden (%)",
                "site_name": "Station", "site_type": "Environment"},
    ))

    comparison = environment_comparison(selected)

    chart(px.bar(
        comparison, x="site_type", y="exceedance_pct",
        color="site_type", text_auto=".1f",
        color_discrete_map=ENVIRONMENT_COLOURS,
        title="WHO guideline exceedance by environment",
        labels={"site_type": "Environment",
                "exceedance_pct": "Mean exceedance rate (%)"},
    ))

    local = hourly["timestamp"].dt.tz_convert("Europe/London")
    hourly = hourly.assign(hour=local.dt.hour, weekday=local.dt.day_name())

    heatmap = (
        hourly.groupby(["site_code", "weekday", "hour"])["concentration"]
        .mean().groupby(["weekday", "hour"]).mean().unstack()
        .reindex(["Monday", "Tuesday", "Wednesday", "Thursday",
                  "Friday", "Saturday", "Sunday"])
    )

    chart(px.imshow(
        heatmap, aspect="auto", color_continuous_scale="YlOrRd",
        title="Typical pollution patterns by day and hour",
        labels={"x": "London local hour", "y": "Day",
                "color": "µg/m³"},
    ))

    site = st.selectbox("Monitoring station", selected["site_name"].unique())
    trend = days[days["site_name"].eq(site)]

    fig = px.line(
        trend, x="date", y="daily_mean",
        title=f"Daily concentrations — {site}",
        labels={"date": "Date (UTC)", "daily_mean": "µg/m³"},
        color_discrete_sequence=COLOURS,
    )
    fig.add_hline(
        y=trend["guideline"].iloc[0], line_dash="dash",
        line_color="#D97757", annotation_text="WHO daily guideline",
    )
    chart(fig)

    st.caption(
        "Rolling 90-day analysis of selected stations. Minimum 75% "
        "hourly coverage and 18 observations per valid day. "
        "Normalised burden is a descriptive severity indicator, "
        "not a clinical risk score or formal compliance measure."
    )


@st.fragment(run_every="15m")
def forecast_panel():
    series, results, forecast = get_forecast()
    improvement = 100 * (1 - results["MAE"].iloc[1] / results["MAE"].iloc[0])

    a, b, c = st.columns(3)
    a.metric("MAE improvement", f"{improvement:.1f}%")
    b.metric("Available predictions", f"{forecast['predicted'].count()}/24")
    c.metric("Predicted peak", f"{forecast['predicted'].max():.1f} µg/m³")

    observed = series.tail(72).rename("Observed").to_frame()
    predicted = forecast.rename(columns={
        "baseline": "Seasonal naive",
        "predicted": "Seasonal regression",
    })

    combined = pd.concat([observed, predicted])

    
    fig = px.line(
        combined,
        y=combined.columns,
        title="PM2.5 forecast — Merton, Merton Road",
        labels={"index": "Time (UTC)", "value": "µg/m³"},
        color_discrete_sequence=COLOURS,
        height=400,
    )

    fig.update_traces(
        line=dict(dash="dash"),
        selector=dict(name="Seasonal naive"),
    )

    fig.update_traces(
        line=dict(dash="dot", width=3),
        selector=dict(name="Seasonal regression"),
    )

    fig.add_shape(
        type="line",
        x0=series.index[-1],
        x1=series.index[-1],
        y0=0,
        y1=1,
        yref="paper",
        line=dict(color="#89949B", dash="dash"),
    )

    chart(fig)


    st.dataframe(results.round(3), hide_index=True)
    st.caption(f"Latest available measurement: {series.index[-1]}")
    st.caption(
        "Chronological 14-day evaluation on common available observations. "
        "Forecasts begin after the latest measurement and are estimates, "
        "not health advice. Weather predictors are not included."
    )


st.title("London Air Quality & Public Health Observatory")
st.markdown(
    "Independent environmental health analytics combining live monitoring, "
    "public health assessment and time-series forecasting."
)

section = st.sidebar.radio(
    "Analytical section",
    ["Live monitoring", "Public health analytics", "24-hour forecast"],
)

st.sidebar.markdown("---")
st.sidebar.caption("Data: Imperial College London — London Air Quality Network")
st.sidebar.caption("Health benchmarks: WHO Global Air Quality Guidelines, 2021")
st.sidebar.caption("Live sections refresh every 15 minutes during active sessions.")

try:
    if section == "Live monitoring":
        live_panel()
    elif section == "Public health analytics":
        health_panel()
    else:
        forecast_panel()
except Exception as error:
    st.error(f"Data or analysis currently unavailable: {error}")

st.divider()
st.caption("Independent portfolio project | github.com/Declwa")
