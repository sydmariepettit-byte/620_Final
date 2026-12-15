
from pathlib import Path

import re
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy.io import loadmat
import streamlit as st
import base64

from bridge_model import create_bridge_figure


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Dowling Hall Footbridge Monitoring",
    page_icon="🌉",
    layout="wide"
)

PROJECT_DIR = Path(__file__).parent

# Accept the usual project/data location, but also allow files placed beside
# streamlit_app.py. The alternate CSV name is useful for the uploaded copy.
def first_existing_path(*candidates):
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]

DATA_PATH = first_existing_path(
    PROJECT_DIR / "data" / "features_all.csv",
    PROJECT_DIR / "features_all.csv",
    PROJECT_DIR / "features_all(3).csv",
)
PSD_PATH = first_existing_path(
    PROJECT_DIR / "data" / "psd_all.mat",
    PROJECT_DIR / "psd_all.mat",
)
TEMPERATURE_MODEL_PATH = PROJECT_DIR / "trainedModel.mat"
MATLAB_PREDICTOR_PATH = PROJECT_DIR / "predict_temperature.m"

# ==================================================
# TUFTS UNIVERSITY WEBSITE STYLING
# ==================================================

# Tufts chart palette
TUFTS_CHART_COLORS = [
    "#002E6D",
    "#3E8EDE",
    "#3F5EAB",
    "#63493A",
    "#98D5C7",
    "#F37121",
    "#8C4799",
    "#FFC72C",
]

px.defaults.color_discrete_sequence = TUFTS_CHART_COLORS

st.markdown("""
<style>

/* Main website background */
[data-testid="stAppViewContainer"] {
    background-color: #F7F9FC;
}

/* Main content width and spacing */
.block-container {
    padding-top: 2.75rem;   /* clears Streamlit's fixed toolbar */
    padding-left: 2rem;
    padding-right: 2rem;
    padding-bottom: 3rem;
    max-width: 100%;
}

/* Make Streamlit's top toolbar match the header so they read as one bar */
[data-testid="stHeader"] {
    background-color: #002E6D;
}

[data-testid="stHeader"] button,
[data-testid="stHeader"] svg {
    color: #FFFFFF !important;
    fill: #FFFFFF !important;
}

/* Typography */
html, body, [class*="css"] {
    font-family: "Proxima Nova", "Source Sans 3", Arial, sans-serif;
    color: #002E6D;
}

h1, h2, h3 {
    font-family: "IvyMode", Georgia, serif !important;
    color: #002E6D !important;
    font-weight: 600;
}

p, label, .stMarkdown {
    color: #263746;
}

/* Metric cards */
[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #DCE5EF;
    border-radius: 10px;
    padding: 16px;
}

[data-testid="stMetricValue"] {
    color: #002E6D;
}

/* ==================================================
   WEBSITE-STYLE NAVIGATION TABS
   ================================================== */

.stTabs {
    margin-top: 0px;
}

.stTabs [data-baseweb="tab-list"] {
    display: flex;
    gap: 0px;
    background-color: #FFFFFF;
    padding: 0px 18px;
    border-bottom: 1px solid #DCE5EF;
    border-radius: 0px;
}

.stTabs [data-baseweb="tab"] {
    height: 58px;
    background-color: transparent;
    color: #526477 !important;
    font-size: 14px;
    font-weight: 600;
    padding: 0px 18px;
    border: none;
    border-radius: 0px;
}

.stTabs [data-baseweb="tab"]:hover {
    color: #002E6D !important;
    background-color: #F2F6FA;
}

.stTabs [aria-selected="true"] {
    color: #002E6D !important;
    background-color: #FFFFFF !important;
    border-bottom: 3px solid #3E8EDE !important;
}

.stTabs [data-baseweb="tab-highlight"] {
    background-color: #3E8EDE !important;
}

.stTabs [data-baseweb="tab-panel"] {
    padding-top: 25px;
}

.stTabs [data-baseweb="tab"] {
    color: #002E6D;
    font-weight: 600;
    font-size: 14px;
    border-radius: 7px 7px 0px 0px;
    padding: 12px 16px;
}

.stTabs [data-baseweb="tab"]:hover {
    background-color: #E8F1FA;
    color: #002E6D;
}

.stTabs [aria-selected="true"] {
    background-color: #E8F1FA;
    border-bottom: 3px solid #3E8EDE;
    color: #002E6D;
}

/* Buttons */
.stButton > button {
    background-color: #002E6D;
    color: #FFFFFF;
    border: none;
    border-radius: 6px;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #3F5EAB;
    color: #FFFFFF;
    border: none;
}

/* Collapse arrow inside the sidebar: dark blue */
[data-testid="stSidebarCollapseButton"] button,
[data-testid="stSidebarCollapseButton"] span,
[data-testid="stSidebarCollapseButton"] svg {
    color: #002E6D !important;
    fill: #002E6D !important;
}

/* Re-open arrow (shown when the sidebar is collapsed): light chip, dark blue icon,
   so it stays visible against the navy toolbar */
[data-testid="stExpandSidebarButton"],
[data-testid="stSidebarCollapsedControl"] button {
    background-color: #E8F1FA !important;
    border-radius: 6px !important;
}

[data-testid="stExpandSidebarButton"] *,
[data-testid="stSidebarCollapsedControl"] * {
    color: #002E6D !important;
    fill: #002E6D !important;
}

/* Input controls */
[data-baseweb="select"] > div {
    border-color: #B9C9DA;
    border-radius: 6px;
}

[data-testid="stMarkdownContainer"],
[data-testid="stElementContainer"],
[data-testid="stVerticalBlock"] {
    overflow: visible !important;
}

::-webkit-scrollbar {
    width: 12px;
}
::-webkit-scrollbar-track {
    background: #002E6D;
}
::-webkit-scrollbar-thumb {
    background: #3E8EDE;
    border-radius: 6px;
}

/* Expanders */
[data-testid="stExpander"] {
    border: 1px solid #DCE5EF;
    border-radius: 8px;
    background-color: #FFFFFF;
}

/* Dividers */
hr {
    border-color: #DCE5EF;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    border: 1px solid #DCE5EF;
    border-radius: 8px;
}


/* Hover effect */
button[data-testid="stSidebarCollapseButton"]:hover,
button[data-testid="stSidebarCollapsedControl"]:hover {
    background-color: #D2E4F5 !important;
}

</style>
""", unsafe_allow_html=True)



logo_path = Path(__file__).parent / "assets" / "tufts-logo-white.png"

if logo_path.exists():
    logo_base64 = base64.b64encode(logo_path.read_bytes()).decode("utf-8")
    logo_html = (
        f'<img src="data:image/png;base64,{logo_base64}" '
        'style="width:190px;max-height:150px;object-fit:contain;display:block;">'
)
else:
    logo_html = (
        '<div style="color:white;font-size:25px;font-weight:bold;">'
        'TUFTS UNIVERSITY</div>'
    )

header_html = (
  '<div style="margin-left:-2rem;width:calc(100% + 4rem);background-color:#002E6D;padding:24px 3%;'
    'display:flex;align-items:center;gap:38px;min-height:150px;box-sizing:border-box;">'
    f'<div style="flex-shrink:0;display:flex;align-items:center;">{logo_html}</div>'
    '<div style="border-left:1px solid rgba(255,255,255,0.4);padding-left:35px;'
    'display:flex;flex-direction:column;justify-content:center;">'
    '<div style="color:#FFFFFF;font-family:Georgia,serif;font-size:40px;'
    'font-weight:600;line-height:1.3;">Dowling Hall Footbridge</div>'
    '<div style="color:#D8E9F8;font-size:12px;font-weight:600;'
    'letter-spacing:2px;margin-top:15px;">STRUCTURAL HEALTH MONITORING</div>'
    '</div>'
    '</div>'
)

st.markdown(header_html, unsafe_allow_html=True)

# ==================================================
# 2. LOAD DATA
# ==================================================

@st.cache_data
def load_data(path, modified_time):
    return pd.read_csv(path)

if not DATA_PATH.exists():
    st.error("Cannot find data/features_all.csv")
    st.stop()

df = load_data(DATA_PATH, DATA_PATH.stat().st_mtime_ns).copy()

# Preserve each row's original CSV position so PSD records remain aligned
# even after date, week, and quality-control filters are applied.
csv_row_count = len(df)
df["_source_row"] = np.arange(len(df))

# Keep all records through March 14, 2010; exclude March 15 onward.
if "time" in df.columns:
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df = df[
        df["time"] < pd.Timestamp("2010-03-15")
    ].copy()

@st.cache_data
def load_psd_data(path, modified_time):
    return loadmat(path)

psd_data = None
if PSD_PATH.exists():
    psd_data = load_psd_data(PSD_PATH, PSD_PATH.stat().st_mtime_ns)


# ==================================================
# 3. IDENTIFY DATA COLUMNS
# ==================================================

frequency_cols = [
    col for col in df.columns
    if re.fullmatch(r"f\d+", str(col).lower())
]

# Confirmed physical thermocouple IDs and sensor locations.
THERMOCOUPLE_INFO = {
    "C1": "Concrete Support",
    "C2": "Heated Concrete Deck",
    "C3": "Heated Concrete Deck",
    "C4": "Concrete Support",
    "A1": "Air",
    "A2": "Air",
    "S2": "Steel",
    "S4": "Steel",
    "S1": "Steel",
    "S3": "Steel",
}

# Confirmed mapping for datasets that retain the original Col1-Col10 names.
# This mapping is also used to label legacy temperature standard-deviation columns.
LEGACY_COLUMN_MAP = {
    "T_Col1": "C1", "T_Col2": "C2", "T_Col3": "C3",
    "T_Col4": "C4", "T_Col5": "A1", "T_Col6": "A2",
    "T_Col7": "S2", "T_Col8": "S4", "T_Col9": "S1",
    "T_Col10": "S3",
}

temperature_cols = [
    f"T_{sensor}" for sensor in THERMOCOUPLE_INFO
    if f"T_{sensor}" in df.columns
]
if not temperature_cols:
    temperature_cols = [
        col for col in LEGACY_COLUMN_MAP if col in df.columns
    ]

temperature_std_cols = [
    f"Tstd_{sensor}" for sensor in THERMOCOUPLE_INFO
    if f"Tstd_{sensor}" in df.columns
]
if not temperature_std_cols:
    temperature_std_cols = [
        col for col in df.columns
        if re.fullmatch(r"Tstd_Col\d+", str(col))
    ]

thermocouple_labels = {}
for col in temperature_cols:
    sensor = LEGACY_COLUMN_MAP.get(col, col.replace("T_", ""))
    material = THERMOCOUPLE_INFO.get(sensor, "Thermocouple")
    thermocouple_labels[col] = f"{sensor} — {material}"

temperature_std_labels = {}
for col in temperature_std_cols:
    sensor = col.replace("Tstd_", "")
    if sensor.startswith("Col"):
        sensor = LEGACY_COLUMN_MAP.get("T_" + sensor, sensor)
    material = THERMOCOUPLE_INFO.get(sensor, "Thermocouple")
    temperature_std_labels[col] = f"{sensor} — {material}"


rms_cols = [
    col for col in df.columns
    if "rms" in str(col).lower()
]

date_cols = [
    col for col in df.columns
    if any(
        term in str(col).lower()
        for term in ["timestamp", "datetime", "date", "time"]
    )
]


# ==================================================
# 4. SIDEBAR FILTERS
# ==================================================

st.sidebar.title("Monitoring Filters")

exclude_qc = st.sidebar.checkbox(
    "Exclude QC-flagged records",
    value=True
)

# Start with a fresh copy of the dataset
plot_df = df.copy()

# Apply quality-control filtering
if "qc_flag" in plot_df.columns and exclude_qc:

    flags = pd.to_numeric(
        plot_df["qc_flag"],
        errors="coerce"
    ).fillna(0)

    plot_df = plot_df[flags == 0].copy()


# ==================================================
# 5. TIME CONTROLS
# ==================================================

if not date_cols:
    plot_df["_record"] = range(len(plot_df))

with st.sidebar.expander("Time Controls", expanded=False):

    st.subheader("Time Selection")

    # Select time variable
    if date_cols:

        x_col = st.selectbox(
            "Select time variable",
            date_cols,
            key="time_variable"
        )

    else:

        x_col = "_record"

        st.info(
            "No date/time column found. "
            "Using record number instead."
        )

    # Filter by monitoring week
    if "week" in plot_df.columns:

        weeks = sorted(
            plot_df["week"].dropna().unique().tolist()
        )

        selected_weeks = st.multiselect(
            "Select monitoring weeks",
            options=weeks,
            default=weeks,
            key="selected_weeks"
        )

        plot_df = plot_df[
            plot_df["week"].isin(selected_weeks)
        ].copy()

    # Determine whether selected time variable is numeric or datetime
    is_datetime = False

    if x_col == "_record":

        plot_df = plot_df.sort_values("_record")

    elif pd.api.types.is_numeric_dtype(plot_df[x_col]):

        # Keep numeric time values numeric
        plot_df = plot_df.sort_values(x_col)

    else:

        # Attempt to interpret the column as dates
        parsed_time = pd.to_datetime(
            plot_df[x_col],
            errors="coerce"
        )

        if parsed_time.notna().any():

            plot_df[x_col] = parsed_time
            plot_df = plot_df.dropna(subset=[x_col])
            plot_df = plot_df.sort_values(x_col)

            is_datetime = True

        else:

            # Preserve the original values if they are not dates
            plot_df = plot_df.sort_values(x_col)

    # Date selection only when actual dates are available
    if is_datetime and not plot_df.empty:

        min_date = plot_df[x_col].min().date()
        max_date = plot_df[x_col].max().date()

        selected_dates = st.date_input(
            "Select date range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
            key="selected_date_range"
        )

        if isinstance(selected_dates, tuple) and len(selected_dates) == 2:

            start_date, end_date = selected_dates

            plot_df = plot_df[
                (plot_df[x_col].dt.date >= start_date)
                & (plot_df[x_col].dt.date <= end_date)
            ].copy()

    st.caption(
        f"Records displayed: {len(plot_df):,}"
    )


# ==================================================
# 6. TOP NAVIGATION
# ==================================================

(
    tab_overview,
    tab_temperature,
    tab_modes,
    tab_history,
    tab_environment,
    tab_psd,
    tab_weather,
    tab_data
) = st.tabs([
    "Overview",
    "Thermocouples",
    "Natural and Modal Frequencies",
    "Temperature Variation",
    "Environmental Effects",
    "PSD Spectra",
    "Weather Predictor",
    "Data Explorer"
])


# ==================================================
# 7. OVERVIEW DASHBOARD
# ==================================================

with tab_overview:

    st.header("Monitoring Overview")

    # Bridge sensor layout figures
    layout_col1, layout_col2 = st.columns(2)

    with layout_col1:
        st.image(
            Path(__file__).parent / "assets" / "figure5_accelerometer_layout.png",
            caption="Accelerometer layout.",
            use_container_width=True
        )

    with layout_col2:
        st.image(
            Path(__file__).parent / "assets" / "figure7_thermocouple_layout.png",
            caption="Thermocouple layout.",
            use_container_width=True
        )

    st.divider()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Records", f"{len(df):,}")
    col2.metric("Frequency Modes", len(frequency_cols))
    col3.metric("Temperature Channels", len(temperature_cols))
    col4.metric("Accelerometer RMS Channels", len(rms_cols))

    st.divider()

    

# ==================================================
# 9. THERMOCOUPLE MONITORING
# ==================================================

with tab_temperature:

    st.header("Thermocouple Monitoring")

    st.info(
        "Temperature channels are labeled using the confirmed "
        "thermocouple IDs and their bridge locations."
    )
    left, center, right = st.columns([1, 2, 1])

    with center:
        st.image(
            Path(__file__).parent / "assets" / "figure7_thermocouple_layout.png",
            caption="Thermocouple layout.",
            width=600
        )

    if temperature_cols and not plot_df.empty:

        selected_sensors = st.multiselect(
            "Select thermocouples",
            temperature_cols,
            default=temperature_cols,
            format_func=lambda x: thermocouple_labels.get(x, x),
            key="thermocouple_selection"
        )

        if selected_sensors:

            fig = px.line(
                plot_df,
                x=x_col,
                y=selected_sensors,
                title="Temperature History",
                labels={
                    **thermocouple_labels,
                    "value": "Temperature (°C)",
                    "variable": "Thermocouple"
                }
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
                key="thermocouple_history_chart"
            )

            st.subheader("Temperature Statistics")

            sensor_stats = plot_df[selected_sensors].describe().T
            sensor_stats.index = [
                thermocouple_labels.get(col, col)
                for col in sensor_stats.index
            ]

            st.dataframe(
                sensor_stats,
                use_container_width=True
            )

            selected_std_cols = []
            for col in selected_sensors:
                sensor = LEGACY_COLUMN_MAP.get(col, col.replace("T_", ""))
                std_col = "Tstd_" + sensor
                if std_col in plot_df.columns:
                    selected_std_cols.append(std_col)

            if selected_std_cols:
                st.subheader("Within-Record Temperature Standard Deviation")

                fig_std = px.line(
                    plot_df,
                    x=x_col,
                    y=selected_std_cols,
                    title="Temperature Variability by Thermocouple",
                    labels={
                        **temperature_std_labels,
                        "value": "Standard Deviation (°C)",
                        "variable": "Thermocouple"
                    }
                )

                st.plotly_chart(
                    fig_std,
                    use_container_width=True,
                    key="thermocouple_std_chart"
                )
            else:
                st.info("No matching Tstd_ sensor columns were found.")

        else:
            st.info("Select at least one thermocouple.")

    elif not temperature_cols:
        st.warning(
            "No thermocouple columns found. Check that the CSV contains "
            "T_C1, T_A1, T_A2, T_C4, T_C2, T_C3, T_S2, T_S4, T_S1, and T_S3."
        )

    else:
        st.warning("No temperature records available.")


# 10. MODAL SHAPES / TRACKED MODE FREQUENCIES
# ==================================================

with tab_modes:

    st.header("Tracked Modal Frequencies")

    st.write(
        "Explore the six identified vibration modes over the monitoring period. "
        "Select one mode or multiple modes to overlay their tracked frequencies."
    )

    st.caption(
        "These plots show how each mode's natural frequency changes over time; "
        "they are not spatial bridge-deformation shapes or animated vibration amplitudes."
    )

    available_modes = [
        col for col in [f"f{i}" for i in range(1, 7)]
        if col in plot_df.columns
    ]

    if plot_df.empty:
        st.warning("No records are available with the current filters.")

    elif not available_modes:
        st.warning(
            "No tracked mode-frequency columns (f1–f6) were found. "
            "Check that features_all.csv was exported by eda_all_weeks.m."
        )

    else:
        mode_labels = {
            "f1": "Mode 1 (paper 4.68 Hz)",
            "f2": "Mode 2 (paper 5.99 Hz)",
            "f3": "Mode 3 (paper 7.16 Hz)",
            "f4": "Mode 4 (paper 8.94 Hz)",
            "f5": "Mode 5 (paper 13.19 Hz)",
            "f6": "Mode 6 (paper 13.73 Hz)",
        }

        selected_modes = st.multiselect(
            "Select modes to display",
            options=available_modes,
            default=available_modes,
            format_func=lambda col: mode_labels.get(col, col),
            key="tracked_modal_mode_selection"
        )

        if selected_modes:
            modal_plot_df = plot_df.copy()

            for col in selected_modes:
                modal_plot_df[col] = pd.to_numeric(
                    modal_plot_df[col], errors="coerce"
                )

            modal_plot_df = modal_plot_df.dropna(
                subset=selected_modes, how="all"
            )

            if not modal_plot_df.empty:
                fig = go.Figure()

                paper_frequencies = {
                    "f1": 4.68,
                    "f2": 5.99,
                    "f3": 7.16,
                    "f4": 8.94,
                    "f5": 13.19,
                    "f6": 13.73,
                }

                for col in selected_modes:
                    fig.add_trace(go.Scatter(
                        x=modal_plot_df[x_col],
                        y=modal_plot_df[col],
                        mode="lines+markers",
                        name=mode_labels.get(col, col),
                        connectgaps=False,
                        line={"width": 1.5},
                        marker={"size": 4},
                        hovertemplate=(
                            "%{x}<br>" + mode_labels.get(col, col) +
                            ": %{y:.3f} Hz<extra></extra>"
                        )
                    ))

                    fig.add_hline(
                        y=paper_frequencies[col],
                        line_dash="dot",
                        line_width=1,
                        opacity=0.55,
                        annotation_text=f"Paper {paper_frequencies[col]:.2f} Hz",
                        annotation_position="top right"
                    )

                fig.update_layout(
                    title="Tracked Natural Frequencies by Mode",
                    xaxis_title="Date / Record",
                    yaxis_title="Natural Frequency (Hz)",
                    hovermode="x unified",
                    legend_title="Selected Modes",
                    height=620
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True,
                    key="tracked_modal_frequency_chart"
                )

                st.caption(
                    "Solid traces show the cleaned frequency tracks (Fc) exported "
                    "by the MATLAB workflow. Dotted horizontal lines show the "
                    "reference mean frequencies reported in the paper."
                )
            else:
                st.warning("The selected modes have no valid frequency values in the current date range.")
        else:
            st.info("Select at least one mode to display its frequency track.")


# 11. Vibration Variation
# ==================================================

with tab_history:

    st.header("Accelerometer RMS Variation")

    st.write(
        "Explore how accelerometer RMS vibration levels change throughout the monitoring period."
    )

    if plot_df.empty:

        st.warning("No records available with the current filters.")

    else:

        # This tab displays accelerometer RMS only.
        available_history_cols = rms_cols

        chart_title = "Accelerometer RMS History"
        y_axis_title = "RMS Acceleration"
        description = (
            "RMS values represent the overall vibration level "
            "recorded by each accelerometer."
        )

        st.caption(description)

        if not available_history_cols:

            st.warning("No measurements found for this selection.")

        else:

            selected_history_cols = st.multiselect(
                "Select channels or modes",
                available_history_cols,
                default=available_history_cols,
                key="history_channel_selection"
            )

            if selected_history_cols:

                history_plot_df = plot_df.copy()

                # Ensure selected measurements are numeric
                for col in selected_history_cols:
                    history_plot_df[col] = pd.to_numeric(
                        history_plot_df[col],
                        errors="coerce"
                    )

                # Remove rows without measurement values
                history_plot_df = history_plot_df.dropna(
                    subset=selected_history_cols,
                    how="all"
                )

                if not history_plot_df.empty:

                    fig = px.line(
                        history_plot_df,
                        x=x_col,
                        y=selected_history_cols,
                        title=chart_title,
                        markers=True,
                        labels={
                            "value": y_axis_title,
                            "variable": "Measurement",
                            x_col: "Time / Record"
                        }
                    )

                    fig.update_layout(
                        hovermode="x unified",
                        legend_title="Channel / Mode"
                    )

                    fig.update_yaxes(
                        title=y_axis_title
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True,
                        key="time_history_measurement_chart"
                    )

                    # Summary statistics
                    st.subheader("Accelerometer RMS Statistics")

                    stats = history_plot_df[
                        selected_history_cols
                    ].describe().T[["count", "mean", "max"]]

                    stats = stats.rename(
                        columns={
                            "count": "Count",
                            "mean": "Mean",
                            "max": "Maximum"
                        }
                    )

                    st.dataframe(
                        stats,
                        use_container_width=True
                    )

                else:

                    st.warning(
                        "The selected measurements do not contain "
                        "valid numeric values."
                    )

            else:

                st.info("Select at least one channel or mode.")



# ==================================================
# 12. ENVIRONMENTAL EFFECTS
# ==================================================

with tab_environment:

    st.header("Environmental Effects")

    st.write(
        "Investigate how temperature changes relate to "
        "the natural frequencies of the footbridge."
    )

    st.caption(
        "Correlation indicates an association between measurements; "
        "it does not by itself establish causation."
    )

    if not temperature_cols:

        st.warning("No thermocouple columns were found.")

    elif not frequency_cols:

        st.warning("No natural frequency columns were found.")

    elif plot_df.empty:

        st.warning("No records available with the current filters.")

    else:

        # Prepare numeric environmental data
        env_df = plot_df.copy()

        for col in temperature_cols + frequency_cols:
            env_df[col] = pd.to_numeric(
                env_df[col],
                errors="coerce"
            )

        st.subheader("Temperature and Frequency Relationship")

        col1, col2 = st.columns(2)

        with col1:

            selected_temperature = st.selectbox(
                "Select thermocouple",
                temperature_cols,
                format_func=lambda x: thermocouple_labels.get(x, x),
                key="environment_temperature_selection"
            )

        with col2:

            selected_frequency = st.selectbox(
                "Select natural frequency",
                frequency_cols,
                key="environment_frequency_selection"
            )

        # Keep only valid paired measurements
        scatter_df = env_df[
            [selected_temperature, selected_frequency]
        ].dropna().copy()

        if len(scatter_df) >= 2:

            # Calculate Pearson correlation
            correlation = scatter_df[
                selected_temperature
            ].corr(
                scatter_df[selected_frequency]
            )

            metric_col1, metric_col2 = st.columns(2)

            metric_col1.metric(
                "Pearson Correlation",
                f"{correlation:.3f}"
                if pd.notna(correlation)
                else "Unavailable"
            )

            metric_col2.metric(
                "Paired Records",
                f"{len(scatter_df):,}"
            )

            # Scatter plot
            fig = px.scatter(
                scatter_df,
                x=selected_temperature,
                y=selected_frequency,
                title=(
                    f"{thermocouple_labels.get(selected_temperature, selected_temperature)} vs "
                    f"{selected_frequency}"
                ),
                labels={
                    selected_temperature: "Temperature (°C)",
                    selected_frequency: "Natural Frequency (Hz)"
                },
                opacity=0.7
            )

            fig.update_layout(
                hovermode="closest"
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
                key="environment_scatter_chart"
            )

        else:

            st.warning(
                "Not enough paired measurements to calculate "
                "a temperature-frequency relationship."
            )

        st.divider()

        # ==================================================
        # TEMPERATURE-FREQUENCY CORRELATION MATRIX
        # ==================================================

        st.subheader("All Temperature and Frequency Correlations")

        correlation_data = env_df[
            temperature_cols + frequency_cols
        ].corr(method="pearson")

        correlation_matrix = correlation_data.loc[
            temperature_cols,
            frequency_cols
        ]

        fig = px.imshow(
            correlation_matrix,
            x=frequency_cols,
            y=[
                thermocouple_labels.get(col, col)
                for col in temperature_cols
            ],
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            color_continuous_midpoint=0,
            text_auto=".2f",
            aspect="auto",
            title="Temperature vs Natural Frequency Correlation"
        )

        fig.update_layout(
            xaxis_title="Natural Frequency Mode",
            yaxis_title="Thermocouple"
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            key="environment_correlation_heatmap"
        )

        st.caption(
            "Red and blue represent opposite directions of correlation. "
            "Values near +1 or -1 indicate stronger linear relationships; "
            "values near 0 indicate weaker linear relationships."
        )



# ==================================================
# 13. POWER SPECTRAL DENSITY (PSD)
# ==================================================

with tab_psd:

    st.header("Power Spectral Density (PSD)")

    st.write(
        "Explore the frequency spectrum for an individual monitoring record. "
       
    )

    if psd_data is None or "PrefOut" not in psd_data or "f" not in psd_data:
        st.warning(
            "PSD data are unavailable. Confirm that data/psd_all.mat "
            "exists and contains the variables 'f' and 'PrefOut'."
        )
    elif plot_df.empty:
        st.warning("No records are available with the current filters.")
    else:
        psd_frequency = np.asarray(psd_data["f"]).squeeze()
        psd_matrix = np.asarray(psd_data["PrefOut"])

        if psd_matrix.ndim != 2:
            st.error("The PrefOut variable is not a two-dimensional PSD matrix.")
        elif len(psd_frequency) != psd_matrix.shape[1]:
            st.error(
                "The PSD frequency vector does not match the number "
                "of frequency bins in PrefOut."
            )
        elif psd_matrix.shape[0] != csv_row_count:
            st.error(
                f"PSD/CSV row mismatch: PrefOut has {psd_matrix.shape[0]:,} "
                f"records, while the original CSV has {csv_row_count:,}. "
                "The PSD plot cannot safely align the files."
            )
        else:
            # Make record selection easier by choosing a date range first,
            # then selecting a specific timestamp from a searchable dropdown.
            psd_selection_df = plot_df.copy()

            if "time" in psd_selection_df.columns:
                psd_selection_df["time"] = pd.to_datetime(
                    psd_selection_df["time"], errors="coerce"
                )
                psd_selection_df = psd_selection_df.dropna(subset=["time"])

            if psd_selection_df.empty:
                st.warning("No dated monitoring records are available.")
            else:
                if "time" in psd_selection_df.columns:
                    min_psd_date = psd_selection_df["time"].min().date()
                    max_psd_date = psd_selection_df["time"].max().date()

                    st.subheader("Choose a monitoring date range")
                    selected_psd_dates = st.date_input(
                        "Show records between",
                        value=(min_psd_date, max_psd_date),
                        min_value=min_psd_date,
                        max_value=max_psd_date,
                        key="psd_date_range"
                    )

                    if (
                        isinstance(selected_psd_dates, (tuple, list))
                        and len(selected_psd_dates) == 2
                    ):
                        psd_start_date, psd_end_date = selected_psd_dates
                    elif isinstance(selected_psd_dates, (tuple, list)) and len(selected_psd_dates) == 1:
                        psd_start_date = selected_psd_dates[0]
                        psd_end_date = selected_psd_dates[0]
                    else:
                        psd_start_date = min_psd_date
                        psd_end_date = max_psd_date

                    # First apply the calendar date-range filter.
                    psd_selection_df = psd_selection_df[
                        (psd_selection_df["time"].dt.date >= psd_start_date)
                        & (psd_selection_df["time"].dt.date <= psd_end_date)
                    ].copy()

                    # Optionally narrow the range to one particular date.
                    # The user can leave this unchecked to browse every record
                    # in the selected calendar range.
                    if not psd_selection_df.empty:
                        use_single_psd_date = st.checkbox(
                            "Narrow selection to one specific date",
                            value=False,
                            key="psd_use_single_date"
                        )

                        if use_single_psd_date:
                            available_psd_dates = sorted(
                                psd_selection_df["time"].dt.date.unique().tolist()
                            )
                            chosen_psd_date = st.selectbox(
                                "Choose a date within the selected range",
                                options=available_psd_dates,
                                format_func=lambda d: d.strftime("%A, %d %B %Y"),
                                key="psd_single_date"
                            )
                            psd_selection_df = psd_selection_df[
                                psd_selection_df["time"].dt.date == chosen_psd_date
                            ].copy()

                    st.caption(
                        f"Available records: {len(psd_selection_df):,} "
                        f"| Calendar range: {psd_start_date:%d %b %Y} "
                        f"to {psd_end_date:%d %b %Y}"
                    )

                if psd_selection_df.empty:
                    st.warning("No monitoring records fall within that date range.")
                else:
                    # Use original CSV row numbers as option values so each
                    # PSD spectrum remains aligned with the correct CSV record.
                    record_rows = psd_selection_df["_source_row"].astype(int).tolist()

                    if "time" in psd_selection_df.columns:
                        record_labels = {
                            int(row["_source_row"]): (
                                f"{row['time']:%d %b %Y, %H:%M:%S} "
                                f"(record {int(row['_source_row']) + 1:,})"
                            )
                            for _, row in psd_selection_df.iterrows()
                        }
                    else:
                        record_labels = {
                            row: f"Record {row + 1:,}" for row in record_rows
                        }

                    st.subheader("Select monitoring records")
                    selection_mode = st.radio(
                        "Records to display",
                        options=["One record", "Multiple adjacent records", "All records"],
                        horizontal=True,
                        key="psd_record_selection_mode"
                    )

                    selected_record_rows = []

                    if selection_mode == "One record":
                        selected_source_row = st.selectbox(
                            "Available records in the selected range",
                            options=record_rows,
                            format_func=lambda row: record_labels[row],
                            key="psd_record_selection"
                        )
                        selected_record_rows = [selected_source_row]

                    elif selection_mode == "Multiple adjacent records":
                        start_col, end_col = st.columns(2)
                        with start_col:
                            first_source_row = st.selectbox(
                                "First record",
                                options=record_rows,
                                index=0,
                                format_func=lambda row: record_labels[row],
                                key="psd_record_start"
                            )
                        first_index = record_rows.index(first_source_row)
                        with end_col:
                            last_source_row = st.selectbox(
                                "Last record (inclusive)",
                                options=record_rows[first_index:],
                                index=min(1, len(record_rows[first_index:]) - 1),
                                format_func=lambda row: record_labels[row],
                                key="psd_record_end"
                            )
                        last_index = record_rows.index(last_source_row)
                        selected_record_rows = record_rows[first_index:last_index + 1]

                    else:
                        selected_record_rows = record_rows

                    selected_records = psd_selection_df[
                        psd_selection_df["_source_row"].isin(selected_record_rows)
                    ].sort_values("_source_row")

                    fig_psd = go.Figure()
                    valid_spectra = 0
                    for _, selected_record in selected_records.iterrows():
                        source_row = int(selected_record["_source_row"])
                        spectrum = np.asarray(psd_matrix[source_row, :], dtype=float)
                        psd_plot_df = pd.DataFrame({
                            "Frequency (Hz)": psd_frequency,
                            "PSD": spectrum
                        }).replace([np.inf, -np.inf], np.nan).dropna()
                        psd_plot_df = psd_plot_df[psd_plot_df["PSD"] > 0]

                        if psd_plot_df.empty:
                            continue

                        valid_spectra += 1
                        fig_psd.add_trace(go.Scatter(
                            x=psd_plot_df["Frequency (Hz)"],
                            y=psd_plot_df["PSD"],
                            mode="lines",
                            name=record_labels[source_row],
                            line={"width": 1.5},
                            opacity=0.65
                        ))

                    if len(selected_record_rows) == 1:
                        selected_label = record_labels[selected_record_rows[0]]
                        st.info(f"**Selected record:** {selected_label}")
                        chart_title = f"PSD Spectrum — {selected_label}"
                    elif selection_mode == "All records":
                        st.info(f"**Selected:** All {len(selected_record_rows):,} records in the filtered date range")
                        chart_title = f"PSD Spectra — All {len(selected_record_rows):,} records"
                    else:
                        first_label = record_labels[selected_record_rows[0]]
                        last_label = record_labels[selected_record_rows[-1]]
                        st.info(
                            f"**Selected:** {len(selected_record_rows):,} adjacent records, "
                            f"from {first_label} through {last_label}"
                        )
                        chart_title = f"PSD Spectra — {len(selected_record_rows):,} Adjacent Records"

                    if valid_spectra:
                        fig_psd.update_layout(
                            title=chart_title,
                            xaxis_title="Frequency (Hz)",
                            yaxis_title="PSD (log scale)",
                            showlegend=(valid_spectra <= 15),
                            legend_title_text="Monitoring record"
                        )
                        fig_psd.update_yaxes(type="log")
                        fig_psd.update_xaxes(
                            range=[
                                float(np.nanmin(psd_frequency)),
                                float(np.nanmax(psd_frequency))
                            ]
                        )
                        st.plotly_chart(
                            fig_psd,
                            use_container_width=True,
                            key="selected_record_psd_chart"
                        )
                    else:
                        st.warning("The selected records do not contain positive PSD values.")

                    st.caption(
                        "This spectrum is taken from PrefOut for the selected record. "
                        "The horizontal axis uses the frequency vector stored in psd_all.mat."
                    )


# 14. WEATHER / TEMPERATURE PREDICTOR
# ==================================================

with tab_weather:

    st.header("Average A1/A2 Temperature Predictor")
    st.write(
        "Select a date and hour to predict the average air temperature measured "
        "by thermocouples A1 and A2. Predictions and measured values are displayed "
        "in degrees Fahrenheit."
    )

    MODEL_PREDICTORS = [
        "logRMS_ch1", "logNF_ch1", "logRMS_ch2", "logNF_ch2",
        "logRMS_ch3", "logNF_ch3", "logRMS_ch4", "logNF_ch4",
        "logRMS_ch5", "logNF_ch5", "logRMS_ch6", "logNF_ch6",
        "logRMS_ch7", "logNF_ch7", "logRMS_ch8", "logNF_ch8",
        "f1", "f1_found", "f1_avg2h", "f1_avg6h", "f1_avg24h",
        "f2", "f2_found", "f2_avg2h", "f2_avg6h", "f2_avg24h",
        "f3", "f3_found", "f3_avg2h", "f3_avg6h", "f3_avg24h",
        "f4", "f4_found", "f4_avg2h", "f4_avg6h", "f4_avg24h",
        "f5", "f5_found", "f5_avg2h", "f5_avg6h", "f5_avg24h",
        "f6", "f6_found", "f6_avg2h", "f6_avg6h", "f6_avg24h",
        "hourSin", "hourCos",
    ]

    TRAINING_FEATURES_PATH = PROJECT_DIR / "temperature_training_data.csv"

    @st.cache_data
    def load_training_feature_reference(path, modified_time):
        return pd.read_csv(path)

    def build_model_features(source_df, reference_df):
        """
        Recreate the predictor calculations in make_ml_tables.m:
        base-10 logs, found flags, trailing 2/6/24-hour moving means,
        training-reference median fills, and cyclical hour encoding.
        """
        work = source_df.copy()
        work["time"] = pd.to_datetime(work["time"], errors="coerce")
        work = work.dropna(subset=["time"]).sort_values("time").copy()

        ref = reference_df.copy()
        feature_frame = pd.DataFrame(index=work.index)

        # The MATLAB script uses log10 of the raw RMS and noise-floor values.
        for channel in range(1, 9):
            rms_col = f"rms_ch{channel}"
            nf_col = f"noisefloor_ch{channel}"
            if rms_col not in work.columns or nf_col not in work.columns:
                raise KeyError(
                    f"Required raw columns '{rms_col}' and/or '{nf_col}' "
                    "are missing from features_all.csv."
                )

            rms = pd.to_numeric(work[rms_col], errors="coerce")
            nf = pd.to_numeric(work[nf_col], errors="coerce")
            feature_frame[f"logRMS_ch{channel}"] = np.log10(rms.where(rms > 0))
            feature_frame[f"logNF_ch{channel}"] = np.log10(nf.where(nf > 0))

        # MATLAB uses the median of observed training frequencies to fill gaps.
        time_index = pd.DatetimeIndex(work["time"])
        for mode in range(1, 7):
            frequency_col = f"f{mode}"
            if frequency_col not in work.columns:
                raise KeyError(f"Required frequency column '{frequency_col}' is missing.")

            raw_frequency = pd.to_numeric(work[frequency_col], errors="coerce")
            found = raw_frequency.notna()
            ref_found_col = f"f{mode}_found"
            if ref_found_col in ref.columns and frequency_col in ref.columns:
                ref_values = pd.to_numeric(
                    ref.loc[pd.to_numeric(ref[ref_found_col], errors="coerce") == 1,
                            frequency_col],
                    errors="coerce",
                ).dropna()
            else:
                ref_values = pd.to_numeric(ref.get(frequency_col), errors="coerce").dropna()

            if ref_values.empty:
                raise ValueError(
                    f"Cannot determine the training median for {frequency_col}. "
                    "Check temperature_training_data.csv."
                )

            frequency_median = float(ref_values.median())
            feature_frame[frequency_col] = raw_frequency.fillna(frequency_median)
            feature_frame[ref_found_col] = found.astype(float)

            # MATLAB movmean(...,[hours(h) 0],SamplePoints,T.time):
            # trailing time windows include the selected record and its past.
            timed = pd.Series(raw_frequency.to_numpy(), index=time_index)
            for hours in (2, 6, 24):
                rolling = timed.rolling(
                    f"{hours}h", closed="both", min_periods=1
                ).mean()
                avg_name = f"f{mode}_avg{hours}h"
                avg_values = rolling.to_numpy()

                if avg_name in ref.columns:
                    reference_median = pd.to_numeric(
                        ref[avg_name], errors="coerce"
                    ).median()
                else:
                    reference_median = np.nanmedian(avg_values)

                if not np.isfinite(reference_median):
                    raise ValueError(
                        f"Cannot determine the training median for {avg_name}."
                    )
                feature_frame[avg_name] = pd.Series(
                    avg_values, index=work.index
                ).fillna(float(reference_median))

        hour = work["time"].dt.hour.astype(float)
        feature_frame["hourSin"] = np.sin(2 * np.pi * hour / 24)
        feature_frame["hourCos"] = np.cos(2 * np.pi * hour / 24)

        # Match the exact predictor order exported by Regression Learner.
        return work, feature_frame[MODEL_PREDICTORS]

    if "time" not in df.columns:
        st.error("The dataset must contain a 'time' column.")
    elif not TRAINING_FEATURES_PATH.exists():
        st.error(
            "Cannot find temperature_training_data.csv. Put the original "
            "1,163-row MATLAB training feature table in the project root "
            "(beside streamlit_app.py). It is needed for training-reference "
            "median values."
        )
    else:
        weather_df = df.copy()
        weather_df["time"] = pd.to_datetime(weather_df["time"], errors="coerce")
        weather_df = weather_df.dropna(subset=["time"]).sort_values("time")

        if weather_df.empty:
            st.warning("No valid timestamps were found in features_all.csv.")
        else:
            available_dates = sorted(weather_df["time"].dt.date.unique().tolist())
            date_col, hour_col = st.columns([1, 2])

            with date_col:
                selected_weather_date = st.selectbox(
                    "Select date",
                    options=available_dates,
                    index=len(available_dates) - 1,
                    format_func=lambda value: value.strftime("%B %d"),
                    key="weather_predictor_date",
                )

            with hour_col:
                selected_hour = st.slider(
                    "Select hour of day",
                    min_value=0,
                    max_value=23,
                    value=12,
                    step=1,
                    key="weather_predictor_hour",
                )
                hour_label = pd.Timestamp(
                    year=2000, month=1, day=1, hour=int(selected_hour)
                ).strftime("%I %p").lstrip("0")
                st.caption(f"Selected hour: **{hour_label}**")

            rows_for_date = weather_df[
                weather_df["time"].dt.date == selected_weather_date
            ].copy()

            requested_time = pd.Timestamp.combine(
                selected_weather_date,
                pd.Timestamp(
                    year=2000, month=1, day=1, hour=int(selected_hour)
                ).time(),
            )
            rows_for_date["_hour_distance"] = (
                rows_for_date["time"] - requested_time
            ).abs()
            selected_record = rows_for_date.nsmallest(
                1, "_hour_distance"
            ).drop(columns=["_hour_distance"])

            if selected_record.empty:
                st.warning("No records are available for the selected date.")
            else:
                selected_timestamp = selected_record["time"].iloc[0]
                st.caption(
                    f"Requested: **{requested_time.strftime('%B %d, %I %p').lstrip('0')}**"
                    f"  | Matched record: **{selected_timestamp.strftime('%B %d, %Y at %I:%M %p').lstrip('0')}**"
                )
                st.info(
                    "The dataset is sampled approximately every three hours. "
                    "The selected hour is matched to the nearest recorded time "
                    "on that date; no unrecorded hourly measurement is invented."
                )

                # Actual target: average A1/A2 in Celsius, converted to Fahrenheit
                # using the same conversion as make_ml_tables.m.
                actual_f = np.nan
                if {"T_A1", "T_A2"}.issubset(selected_record.columns):
                    a1 = pd.to_numeric(
                        selected_record["T_A1"], errors="coerce"
                    ).iloc[0]
                    a2 = pd.to_numeric(
                        selected_record["T_A2"], errors="coerce"
                    ).iloc[0]
                    if pd.notna(a1) and pd.notna(a2):
                        actual_f = (9.0 / 5.0) * ((a1 + a2) / 2.0) + 32.0

                measured_col, timestamp_col = st.columns(2)
                with measured_col:
                    st.metric(
                        "Measured Average A1/A2 Temperature",
                        f"{actual_f:.2f} °F" if np.isfinite(actual_f) else "Unavailable",
                    )
                with timestamp_col:
                    st.metric(
                        "Matched Dataset Time",
                        selected_timestamp.strftime("%I:%M %p").lstrip("0"),
                    )

                try:
                    training_reference = load_training_feature_reference(
                        str(TRAINING_FEATURES_PATH),
                        TRAINING_FEATURES_PATH.stat().st_mtime_ns,
                    )
                    engineered_work, engineered_features = build_model_features(
                        weather_df, training_reference
                    )

                    # Locate the engineered row corresponding to the selected timestamp.
                    matches = engineered_work.index[
                        engineered_work["time"] == selected_timestamp
                    ]
                    if len(matches) == 0:
                        st.error("Could not match the selected timestamp to engineered predictors.")
                    else:
                        predictor_row = engineered_features.loc[[matches[0]]]
                        numeric_row = predictor_row.apply(
                            pd.to_numeric, errors="coerce"
                        )
                        if numeric_row.isna().any().any() or not np.isfinite(
                            numeric_row.to_numpy(dtype=float)
                        ).all():
                            bad = numeric_row.columns[
                                numeric_row.isna().any()
                            ].tolist()
                            st.error(
                                "The selected record still has invalid model inputs: "
                                + ", ".join(bad)
                            )
                        elif not TEMPERATURE_MODEL_PATH.exists():
                            st.error(
                                "Cannot find trainedModel.mat beside streamlit_app.py."
                            )
                        elif not MATLAB_PREDICTOR_PATH.exists():
                            st.error(
                                "Cannot find predict_temperature.m beside streamlit_app.py."
                            )
                        else:
                            try:
                                import matlab
                                import matlab.engine

                                @st.cache_resource
                                def get_matlab_engine(project_path):
                                    engine = matlab.engine.start_matlab()
                                    engine.addpath(project_path, nargout=0)
                                    return engine

                                matlab_engine = get_matlab_engine(str(PROJECT_DIR))
                                input_matrix = matlab.double(
                                    numeric_row.to_numpy(dtype=float).tolist()
                                )
                                prediction = matlab_engine.predict_temperature(
                                    input_matrix, nargout=1
                                )
                                predicted_f = float(
                                    np.asarray(prediction).reshape(-1)[0]
                                )

                                result_col1, result_col2 = st.columns(2)
                                with result_col1:
                                    st.metric(
                                        "Predicted Average A1/A2 Temperature",
                                        f"{predicted_f:.2f} °F",
                                    )
                                with result_col2:
                                    if np.isfinite(actual_f):
                                        st.metric(
                                            "Prediction Error",
                                            f"{predicted_f - actual_f:+.2f} °F",
                                        )
                                    else:
                                        st.metric("Measured Temperature", "Unavailable")

                                if np.isfinite(actual_f):
                                    comparison = pd.DataFrame({
                                        "Temperature type": ["Predicted", "Measured"],
                                        "Temperature (°F)": [predicted_f, actual_f],
                                    })
                                    fig_prediction = px.bar(
                                        comparison,
                                        x="Temperature type",
                                        y="Temperature (°F)",
                                        title="Predicted vs. Measured Average A1/A2 Temperature",
                                        color="Temperature type",
                                        color_discrete_sequence=["#3E8EDE", "#002E6D"],
                                    )
                                    fig_prediction.update_layout(
                                        yaxis_title="Temperature (°F)"
                                    )
                                    st.plotly_chart(
                                        fig_prediction,
                                        use_container_width=True,
                                        key="weather_prediction_comparison",
                                    )
                            except ImportError:
                                st.error(
                                    "MATLAB Engine for Python is not installed. "
                                    "The feature engineering is prepared, but the "
                                    "saved MATLAB model cannot execute in this Python environment."
                                )
                            except Exception as exc:
                                st.error(f"MATLAB prediction failed: {exc}")

                except Exception as exc:
                    st.error(f"Could not generate the 48 MATLAB predictors: {exc}")


# 15. DATA EXPLORER
# ==================================================

with tab_data:

    st.header("Dataset Explorer")

    st.subheader("Complete Dataset Column List")

    for col in df.columns:

        if col == "_source_row":
            continue

        st.write(
            f"**{col}** — {df[col].dtype}"
        )

    st.divider()

    st.subheader("Data Preview")

    st.dataframe(
        df.drop(columns=["_source_row"], errors="ignore").head(100),
        use_container_width=True
    )

    st.subheader("Missing Data")

    missing = df.drop(columns=["_source_row"], errors="ignore").isna().sum()

    st.dataframe(
        missing[missing > 0].rename("Missing Values"),
        use_container_width=True
    )


# ==================================================
# 16. FOOTER
# ==================================================

st.divider()

st.caption(
    "Dowling Hall Footbridge | "
    "Structural Health Monitoring Research Dashboard"
)
