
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
POLLUTANT_SYMBOLS = {
    "PM25": "●",
    "PM10": "■",
    "NO2": "▲",
}

POLLUTANT_HELP = {
    "PM25": (
        "Fine particulate matter up to 2.5 micrometres in diameter. "
        "Associated with respiratory and cardiovascular disease."
    ),
    "PM10": (
        "Particulate matter up to 10 micrometres in diameter. "
        "Can irritate the respiratory system."
    ),
    "NO2": (
        "Nitrogen dioxide, commonly produced by combustion and "
        "road traffic. Associated with respiratory health effects."
    ),
}

POLLUTANT_OPTIONS = "\n\n".join(
    f"**{LABELS[p]}:** {description}"
    for p, description in POLLUTANT_HELP.items()
)

DISPLAY_LABELS = {
    "site_name": "Site",
    "site_type": "Type",
    "aqi": "AQI",
    "band": "Band",
    "source": "Source",
    "borough": "Borough",
    "normalised_burden": "Normalised burden (%)",
    "valid_days": "Valid days",
    "exceedance_pct": "Exceedance rate (%)",
    "mean_excess": "Mean excess (µg/m³)",
    "daily_mean": "Concentration (µg/m³)",
    "date": "Date (UTC)",
    "index": "Time (UTC)",
    "value": "Concentration (µg/m³)",
    "variable": "Forecasting method",
    "stations": "Monitoring stations",
}

TYPE_HELP = {
    "Roadside": "Measures pollution near roads.",
    "Urban Background": "Measures general urban pollution.",
    "Suburban": "Measures pollution in less densely developed areas.",
    "Kerbside": "Measures pollution very close to road traffic.",
    "Industrial": "Measures pollution near industrial activity.",
    "Rural": "Measures pollution away from major urban areas.",
}

SOURCE_HELP = {
    "Measurement": "Index based on monitoring observations.",
    "Trigger": "Predictive indicator of pollution levels.",
}

BAND_HELP = {
    "Low": "AQI 1–3.",
    "Moderate": "AQI 4–6.",
    "High": "AQI 7–9.",
    "Very High": "AQI 10.",
    "No data": "No valid index available.",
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

    pollutant = st.selectbox(
        "Pollutant",
        LABELS,
        format_func=lambda p: f"{POLLUTANT_SYMBOLS[p]} {LABELS[p]}",
        help=POLLUTANT_OPTIONS,
    )
    selected = live[live["pollutant"].eq(pollutant)]
    valid = selected.dropna(subset=["aqi"])
    mapped = valid.dropna(subset=["latitude", "longitude"])

    a, b, c = st.columns(3)

    a.metric(
        "Monitoring stations",
        selected["site_code"].nunique(),
        help="Number of stations listed for the selected pollutant.",
    )

    b.metric(
        "Available indices",
        len(valid),
        help="Number of available air quality indices between 1 and 10.",
    )

    c.metric(
        "Data availability",
        f"{len(valid) / max(len(selected), 1):.1%}",
        help=(
            "Percentage of reported entries with a valid air quality "
            "index. Missing data does not mean zero pollution."
        ),
    )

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

    st.caption(
        "Pollutant symbols: ● PM2.5 | ■ PM10 | ▲ NO₂"
    )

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
        options = {
            "location": [row.latitude, row.longitude],
            "radius": 8,
            "color": colour,
            "weight": 1.5,
            "fill": True,
            "fill_opacity": 0.85,
            "tooltip": (
                f"<b>{row.site_name}</b><br><br>"
                f"<b>Pollutant:</b> {LABELS[pollutant]}<br>"
                f"<b>Type:</b> {row.site_type}<br>"
                f"{TYPE_HELP.get(row.site_type, '')}<br><br>"
                f"<b>AQI:</b> {row.aqi:.0f}/10<br>"
                f"<b>Band:</b> {row.band} "
                f"({BAND_HELP.get(row.band, '')})<br><br>"
                f"<b>Source:</b> {row.source}<br>"
                f"{SOURCE_HELP.get(row.source, '')}<br><br>"
                f"<b>Bulletin:</b> "
                f"{row.timestamp:%d %b %Y %H:%M} UTC"
            ),


            "popup": POLLUTANT_HELP[pollutant],
        }

        if pollutant == "PM25":
            marker = folium.CircleMarker(**options)
        else:
            marker = folium.RegularPolygonMarker(
                number_of_sides=4 if pollutant == "PM10" else 3,
                rotation=45 if pollutant == "PM10" else 0,
                **options,
            )

        marker.add_to(london)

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
            column_config={
                "site_name": st.column_config.TextColumn("Site"),
                "site_type": st.column_config.TextColumn(
                    "Type",
                    help="\n\n".join(
                        f"**{k}:** {v}" for k, v in TYPE_HELP.items()
                    ),
                ),
                "aqi": st.column_config.NumberColumn(
                    "AQI",
                    help="Air Quality Index: pollution severity from 1 to 10.",
                    format="%d",
                ),
                "band": st.column_config.TextColumn(
                    "Band",
                    help="\n\n".join(
                        f"**{k}:** {v}" for k, v in BAND_HELP.items()
                    ),
                ),
                "source": st.column_config.TextColumn(
                    "Source",
                    help="\n\n".join(
                        f"**{k}:** {v}" for k, v in SOURCE_HELP.items()
                    ),
                ),
            },
        )

    st.caption(
        "UK Daily Air Quality Index: 1–10. Missing indices are "
        "excluded from the map. Some indices use trigger estimates."
    )



def health_panel():
    day = pd.Timestamp.now(tz="UTC").date().isoformat()
    history, valid, daily, summary = get_analysis(day)

    pollutant = st.selectbox(
        "Historical pollutant",
        LABELS,
        format_func=lambda p: f"{POLLUTANT_SYMBOLS[p]} {LABELS[p]}",
        help=POLLUTANT_OPTIONS,
    )
    selected = summary[summary["pollutant"].eq(pollutant)]
    days = daily[daily["pollutant"].eq(pollutant)]
    hourly = valid[valid["pollutant"].eq(pollutant)].copy()

    if selected.empty:
        st.warning("Insufficient historical coverage for this pollutant.")
        return

    a, b, c = st.columns(3)

    a.metric(
        "Historical records",
        f"{len(history):,}",
        help="Total hourly records retrieved across all selected pollutants.",
    )

    b.metric(
        "Eligible stations",
        selected["site_code"].nunique(),
        help=(
            "Stations meeting the minimum 75% hourly coverage criterion "
            "and contributing valid daily averages."
        ),
    )

    c.metric(
        "Guideline exceedance days",
        f"{days['exceeded'].sum():,}",
        help=(
            "Total station-days exceeding the WHO 24-hour guideline. "
            "Multiple stations may exceed the guideline on the same day."
        ),
    )

    st.subheader(
        "Pollution severity",
        help=(
            "Normalised burden combines the frequency and magnitude "
            "of daily WHO guideline exceedances. Higher values indicate "
            "greater pollution burden, not greater proven disease risk."
        ),
    )

    severity = selected.sort_values("normalised_burden").assign(
        type_description=lambda df: df["site_type"].map(TYPE_HELP)
    )

    chart(px.bar(
        severity,
        x="normalised_burden",
        y="site_name",
        color="site_type",
        orientation="h",
        color_discrete_map=ENVIRONMENT_COLOURS,
        hover_name="site_name",
        hover_data={
            "valid_days": True,
            "exceedance_pct": ":.1f",
            "mean_excess": ":.2f",
            "normalised_burden": ":.2f",
            "type_description": True,
        },
        category_orders={
            "site_name": severity["site_name"].tolist()
        },
        title="Pollution severity by monitoring station",
        labels={
            **DISPLAY_LABELS,
            "type_description": "Type description",
        },
    ))

    comparison = environment_comparison(selected)


    st.subheader(
        "Monitoring environment comparison",
        help=(
            "Compares roadside and urban background stations using "
            "equally weighted station-level exceedance rates. "
            "Differences do not establish causation."
        ),
    )

    chart(px.bar(
        comparison.assign(
            type_description=comparison["site_type"].map(TYPE_HELP)
        ),
        x="site_type",
        y="exceedance_pct",
        color="site_type",
        text_auto=".1f",
        color_discrete_map=ENVIRONMENT_COLOURS,
        hover_data={
            "stations": True,
            "exceedance_pct": ":.2f",
            "normalised_burden": ":.2f",
            "type_description": True,
        },
        title="WHO guideline exceedance by environment",
        labels={
            **DISPLAY_LABELS,
            "exceedance_pct": "Mean exceedance rate (%)",
            "type_description": "Type description",
        },
    ))

    local = hourly["timestamp"].dt.tz_convert("Europe/London")
    hourly = hourly.assign(
        hour=local.dt.hour,
        weekday=local.dt.day_name(),
    )

    st.subheader(
        "Temporal pollution patterns",
        help=(
            "Average pollution concentration by weekday and hour. "
            "Darker colours indicate higher typical concentrations. "
            "Hours are expressed in London local time."
        ),
    )

    heatmap = (
        hourly.groupby(["site_code", "weekday", "hour"])["concentration"]
        .mean().groupby(["weekday", "hour"]).mean().unstack()
        .reindex(["Monday", "Tuesday", "Wednesday", "Thursday",
                  "Friday", "Saturday", "Sunday"])
    )

    fig = px.imshow(
        heatmap,
        aspect="auto",
        color_continuous_scale="YlOrRd",
        title="Typical pollution patterns by day and hour",
        labels={
            "x": "London local hour",
            "y": "Day",
            "color": "µg/m³",
        },
    )

    fig.update_traces(
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Hour: %{x}:00<br>"
            "Average concentration: %{z:.2f} µg/m³"
            "<extra></extra>"
        )
    )

    chart(fig)

    site = st.selectbox("Monitoring station", selected["site_name"].unique())
    trend = days[days["site_name"].eq(site)]

    st.subheader(
        "Daily pollution trends",
        help=(
            "Daily average concentrations compared with the WHO "
            "24-hour guideline. Days require at least 18 valid "
            "hourly measurements."
        ),
    )

    fig = px.line(
        trend,
        x="date",
        y="daily_mean",
        title=f"Daily concentrations — {site}",
        labels=DISPLAY_LABELS,
        color_discrete_sequence=COLOURS,
    )

    fig.update_traces(
        hovertemplate=(
            "Date: %{x|%d %b %Y}<br>"
            "Daily mean: %{y:.2f} µg/m³<br>"
            f"WHO guideline: {trend['guideline'].iloc[0]} µg/m³"
            "<extra></extra>"
        )
    )

    fig.add_hline(
        y=trend["guideline"].iloc[0],
        line_dash="dash",
        line_color="#D97757",
        annotation_text="WHO daily guideline",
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

    a.metric(
        "MAE improvement",
        f"{improvement:.1f}%",
        help=(
            "Percentage reduction in mean absolute prediction error "
            "compared with the seasonal naive baseline. Positive "
            "values indicate better forecasting performance."
        ),
    )

    b.metric(
        "Available predictions",
        f"{forecast['predicted'].count()}/24",
        help=(
            "Number of forecast hours with sufficient historical "
            "measurements to generate a prediction."
        ),
    )

    c.metric(
        "Predicted peak",
        f"{forecast['predicted'].max():.1f} µg/m³",
        help=(
            "Highest predicted hourly PM2.5 concentration within "
            "the forecast window. This is a model estimate."
        ),
    )

    st.subheader(
        "24-hour predictive analysis",
        help=(
            "The seasonal naive model repeats concentrations from "
            "24 hours earlier. The regression model learns from "
            "previous-day and previous-week concentrations and "
            "daily pollution cycles."
        ),
    )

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
        labels=DISPLAY_LABELS,
        color_discrete_sequence=COLOURS,
        height=400,
    )

    fig.update_traces(
        hovertemplate=(
            "<b>%{fullData.name}</b><br>"
            "Time: %{x|%d %b %Y %H:%M} UTC<br>"
            "Concentration: %{y:.2f} µg/m³"
            "<extra></extra>"
        )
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


    st.subheader(
        "Model evaluation",
        help=(
            "Both models are evaluated on identical available "
            "observations from the final 14 days."
        ),
    )

    st.dataframe(
        results.round(3),
        hide_index=True,
        column_config={
            "model": st.column_config.TextColumn(
                "Forecasting model",
                help="Statistical prediction method.",
            ),
            "observations": st.column_config.NumberColumn(
                "Test observations",
                help="Number of hourly observations used for evaluation.",
            ),
            "MAE": st.column_config.NumberColumn(
                "MAE",
                help=(
                    "Mean absolute error in µg/m³. Average absolute "
                    "difference between predicted and observed values. "
                    "Lower is better."
                ),
            ),
            "RMSE": st.column_config.NumberColumn(
                "RMSE",
                help=(
                    "Root mean squared error in µg/m³. Penalises "
                    "larger prediction errors more heavily. "
                    "Lower is better."
                ),
            ),
        },
    )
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
    help=(
        "**Live monitoring:** Latest reported air quality indices "
        "and geographical pollution patterns.\n\n"
        "**Public health analytics:** Historical pollution trends, "
        "monitoring environment comparisons and WHO guideline "
        "exceedances.\n\n"
        "**24-hour forecast:** Predicted PM2.5 concentrations "
        "and statistical model performance."
    ),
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
