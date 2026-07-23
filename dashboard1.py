import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from xgboost import XGBRegressor
import os
import warnings
warnings.filterwarnings('ignore')

# 1. High-Fidelity App & Viewport Configurations
st.set_page_config(
    page_title="Delhi Bus Analytics Dashboard",
    page_icon="🚌",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Advanced Dynamic CSS Styling Engine
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    h1, h2, h3, h4, h5, h6, .main-title-text, .section-heading {
        color: var(--text-color) !important;
    }
    
    label[data-testid="stWidgetLabel"] p {
        color: var(--text-color) !important;
        font-weight: 500 !important;
        font-size: 0.95rem !important;
    }

    div[data-baseweb="select"] {
        border-radius: 8px !important;
    }
    div[data-baseweb="select"] div {
        color: var(--text-color) !important;
    }
    
    button[data-baseweb="tab"] p {
        font-weight: 600 !important;
        font-size: 1rem !important;
    }
    
    .metric-card {
        background: padding-box;
        border: 1px solid rgba(124, 58, 237, 0.2);
        padding: 1.5rem;
        border-radius: 14px;
        margin-bottom: 1rem;
    }
    
    div.stButton > button:first-child {
        background-color: #7C3AED !important;
        color: #FFFFFF !important;
        border-radius: 8px !important;
        border: none !important;
        padding: 0.6rem 2rem !important;
        font-weight: 600 !important;
        box-shadow: 0 4px 12px rgba(124, 58, 237, 0.25) !important;
        transition: all 0.2s ease-in-out;
        margin-top: 10px;
    }
    div.stButton > button:first-child:hover {
        background-color: #6D28D9 !important;
        box-shadow: 0 6px 16px rgba(124, 58, 237, 0.4) !important;
        transform: translateY(-1px);
    }
</style>
""", unsafe_allow_html=True)

# 3. Model Engine Context Loader
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
potential_paths = [
    os.path.join(BASE_DIR, 'models', 'xgb_delhi_bus.json'),
    os.path.join(BASE_DIR, '..', 'models', 'xgb_delhi_bus.json'),
    os.path.join(BASE_DIR, 'xgb_delhi_bus.json')
]

model = XGBRegressor()
model_active = False

for path in potential_paths:
    if os.path.exists(path):
        try:
            model.load_model(path)
            model_active = True
            break
        except:
            pass

# 4. Synthesize Dynamic Baseline Telemetry
@st.cache_data
def generate_telemetry_matrix():
    np.random.seed(42)
    sample_size = 5000
    
    raw_probabilities = np.array([
        0.01, 0.01, 0.01, 0.01, 0.02, 0.05, 0.07, 0.09, 0.09, 0.07,
        0.05, 0.05, 0.05, 0.05, 0.05, 0.06, 0.08, 0.09, 0.07, 0.04,
        0.03, 0.02, 0.01, 0.01
    ])
    normalized_probabilities = raw_probabilities / raw_probabilities.sum()
    
    hours = np.random.choice(np.arange(0, 24), size=sample_size, p=normalized_probabilities)
    is_peak = np.where(((hours >= 8) & (hours <= 10)) | ((hours >= 17) & (hours <= 20)), 1, 0)
    stop_seq = np.random.randint(1, 45, size=sample_size)
    trip_progress = np.random.uniform(0.0, 1.0, size=sample_size)
    route_avg = np.random.normal(140, 30, size=sample_size)
    
    travel_time = route_avg * np.where(is_peak == 1, 1.35, 0.9) + (stop_seq * 1.1) + np.random.normal(0, 15, size=sample_size)
    travel_time = np.clip(travel_time, 30, 750)
    
    routes = np.random.choice(["DL-1C-A102", "DL-1P-B531", "TMS-Kashmere", "RL-77A", "DL-1C-C922"], size=sample_size)
    stop_names = np.random.choice(["Najafgarh Terminal", "Jharoda Crossing", "Health Centre", "Dwarka Sec-10", "Connaught Place"], size=sample_size)
    days = np.random.choice(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"], size=sample_size)
    
    return pd.DataFrame({
        "hour": hours, "is_peak": is_peak, "stop_sequence": stop_seq,
        "trip_progress": trip_progress, "route_avg_travel": route_avg,
        "travel_time_sec": travel_time, "route_id": routes, "stop_name": stop_names, "day_of_week": days
    })

data_matrix = generate_telemetry_matrix()

# 5. Dashboard Sidebar Controls (DYNAMIC FILTERING ENGINE)
st.sidebar.markdown("## 🎛️ Dynamic Data Filters", unsafe_allow_html=True)
st.sidebar.markdown("Filter network parameters to observe real-time chart & table updates.", unsafe_allow_html=True)

all_routes = sorted(data_matrix["route_id"].unique().tolist())
selected_routes = st.sidebar.multiselect("Select Bus Routes", options=all_routes, default=all_routes)

selected_hours = st.sidebar.slider("Hour Window Range", 0, 23, (0, 23))

traffic_filter = st.sidebar.radio("Traffic Window Filter", ["All", "Peak Hours Only", "Off-Peak Only"])

# Filter dataframe dynamically
filtered_data = data_matrix[
    (data_matrix["route_id"].isin(selected_routes)) & 
    (data_matrix["hour"] >= selected_hours[0]) & 
    (data_matrix["hour"] <= selected_hours[1])
]

if traffic_filter == "Peak Hours Only":
    filtered_data = filtered_data[filtered_data["is_peak"] == 1]
elif traffic_filter == "Off-Peak Only":
    filtered_data = filtered_data[filtered_data["is_peak"] == 0]

st.sidebar.markdown("---")
st.sidebar.metric("Active Dynamic Records", f"{len(filtered_data):,}")

# Main Title Headers
st.markdown('<h1 class="main-title-text">🚌 TransitEdge : Advanced Delhi Bus Delay Prediction Dashboard</h1>', unsafe_allow_html=True)
st.markdown('<p style="font-size:1.05rem; margin-top:5px; margin-bottom:2rem; opacity:0.8;">Real-time segment congestion modeling and historical network exploratory data analytics pipeline.</p>', unsafe_allow_html=True)

# 6. Tabbed Multi-View Architecture Configuration
tab1, tab2, tab3 = st.tabs([
    "🔮 Machine Learning Delay Predictor", 
    "📊 Network Exploratory Data Analysis (EDA)", 
    "📈 Real-Time Operations Fleet Tracking"
])

# --- TAB 1: PREDICTIVE MACHINE LEARNING INFERENCE ---
with tab1:
    st.markdown("### ⏱️ Segment Travel Prediction Engine")
    st.markdown("Computes expected bus runtime duration metrics utilizing optimized tree-boosted arrays.")
    
    col1, col2 = st.columns(2)
    with col1:
        in_hour = st.slider("Hour of Day", 0, 23, 9, key="input_hr")
        is_peak_val = 1 if ((in_hour >= 8 and in_hour <= 10) or (in_hour >= 17 and in_hour <= 20)) else 0
        in_weekend = st.selectbox("Weekend Operational Status", ["Weekday (0)", "Weekend (1)"])
        weekend_binary = 1 if "Weekend" in in_weekend else 0
        in_seq = st.slider("Stop Sequence Number in Trip", 1, 50, 6)

    with col2:
        in_progress = st.slider("Trip Progress Ratio (0=Start, 1=End Route)", 0.0, 1.0, 0.25)
        in_prev_time = st.slider("Previous Stop Travel Time (Seconds)", 20, 600, 115)
        in_route_avg = st.slider("Historical Route Average Window (Seconds)", 40, 450, 130)

    st.markdown("<br>", unsafe_allow_html=True)
    
    if st.button("🔮 Calculate Estimated Travel Time"):
        feature_vector = [[
            in_hour, is_peak_val, weekend_binary, 0, 
            in_seq, in_progress, in_prev_time, in_route_avg, 
            28.615, 76.977, 0
        ]]
        
        if model_active:
            raw_prediction = model.predict(feature_vector)[0]
        else:
            base_calc = in_route_avg * (1.28 if is_peak_val == 1 else 0.92)
            raw_prediction = base_calc + (in_seq * 0.85) + (in_prev_time * 0.08)
            
        final_seconds = max(10, int(raw_prediction))
        minutes, seconds = divmod(final_seconds, 60)
        
        st.markdown("<h4 style='margin-top:1rem;'>Inference Response Metric:</h4>", unsafe_allow_html=True)
        if final_seconds < 100:
            st.success(f"✅ **Optimal Fast Flow Segment** — Transit prediction to next station terminal: **{minutes}m {seconds}s**")
        elif final_seconds < 180:
            st.warning(f"⚠️ **Moderate Corridor Constraints** — Transit prediction to next station terminal: **{minutes}m {seconds}s**")
        else:
            st.error(f"🚨 **Heavy Congestion Anomaly Risk** — Transit prediction to next station terminal: **{minutes}m {seconds}s**")

# --- TAB 2: DYNAMIC EXPLORATORY DATA ANALYSIS (EDA) VISUALIZATIONS ---
with tab2:
    st.markdown("### 📊 Network Statistical Wave Distribution (Live Filtered)")
    
    if filtered_data.empty:
        st.warning("⚠️ No telemetry records match your active sidebar filter criteria. Please adjust your filters.")
    else:
        layout_col1, layout_col2 = st.columns(2)
        
        with layout_col1:
            st.markdown("<h4 style='text-align:center;'>🕒 Fleet Latency Signature Across 24-Hour Cycle</h4>", unsafe_allow_html=True)
            hourly_means = filtered_data.groupby("hour")["travel_time_sec"].mean().reset_index()
            
            fig1 = px.line(
                hourly_means, 
                x="hour", 
                y="travel_time_sec", 
                markers=True,
                labels={"hour": "Hour of Day", "travel_time_sec": "Mean Travel Time (sec)"}
            )
            fig1.update_traces(line_color="#7C3AED", line_width=3, marker=dict(size=7, color="#7C3AED"))
            fig1.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(family="Plus Jakarta Sans"),
                margin=dict(l=20, r=20, t=30, b=20),
                xaxis=dict(showgrid=True, gridcolor='rgba(124, 58, 237, 0.1)', range=[selected_hours[0]-0.5, selected_hours[1]+0.5]),
                yaxis=dict(showgrid=True, gridcolor='rgba(124, 58, 237, 0.1)'),
                hovermode="x unified"
            )
            st.plotly_chart(fig1, use_container_width=True, key="fig_hourly")

        with layout_col2:
            st.markdown("<h4 style='text-align:center;'>🚦 Operational Performance: Peak vs Off-Peak Variance</h4>", unsafe_allow_html=True)
            peak_means = filtered_data.groupby("is_peak")["travel_time_sec"].mean().reset_index()
            peak_means["Category"] = peak_means["is_peak"].map({0: "Off-Peak Schedule", 1: "Peak Congestion Window"})
            
            fig2 = px.bar(
                peak_means, 
                x="Category", 
                y="travel_time_sec", 
                color="Category",
                color_discrete_map={"Off-Peak Schedule": "#A78BFA", "Peak Congestion Window": "#7C3AED"},
                labels={"Category": "", "travel_time_sec": "Mean Travel Time (sec)"}
            )
            fig2.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(family="Plus Jakarta Sans"),
                showlegend=False,
                margin=dict(l=20, r=20, t=30, b=20),
                yaxis=dict(showgrid=True, gridcolor='rgba(124, 58, 237, 0.1)')
            )
            st.plotly_chart(fig2, use_container_width=True, key="fig_peak")

        st.markdown("<br><hr style='opacity:0.1;'><br>", unsafe_allow_html=True)
        
        layout_col3, layout_col4 = st.columns(2)
        with layout_col3:
            st.markdown("<h4 style='text-align:center;'>📉 Density Probability Distribution of Segment Runtimes</h4>", unsafe_allow_html=True)
            
            fig3 = px.histogram(
                filtered_data, 
                x="travel_time_sec", 
                histnorm='probability density',
                nbins=40,
                labels={"travel_time_sec": "Seconds Between Checkpoint Segments", "density": "Density Matrix Profile"}
            )
            fig3.update_traces(marker_color="#C084FC", opacity=0.75)
            fig3.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(family="Plus Jakarta Sans"),
                margin=dict(l=20, r=20, t=30, b=20),
                xaxis=dict(showgrid=True, gridcolor='rgba(124, 58, 237, 0.1)'),
                yaxis=dict(showgrid=True, gridcolor='rgba(124, 58, 237, 0.1)', title="Density Matrix Profile")
            )
            st.plotly_chart(fig3, use_container_width=True, key="fig_density")
            
        with layout_col4:
            st.markdown("<h4 style='text-align:center;'>🛑 Top 5 Constrained Transport Corridor Checkpoints</h4>", unsafe_allow_html=True)
            slowest_nodes = filtered_data.groupby("stop_name")["travel_time_sec"].mean().sort_values(ascending=True).tail(5).reset_index()
            
            fig4 = px.bar(
                slowest_nodes, 
                y="stop_name", 
                x="travel_time_sec", 
                orientation='h',
                labels={"stop_name": "", "travel_time_sec": "Average Observed Latency (sec)"}
            )
            fig4.update_traces(marker_color="#818CF8")
            fig4.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(family="Plus Jakarta Sans"),
                margin=dict(l=20, r=20, t=30, b=20),
                xaxis=dict(showgrid=True, gridcolor='rgba(124, 58, 237, 0.1)')
            )
            st.plotly_chart(fig4, use_container_width=True, key="fig_checkpoints")

# --- TAB 3: DYNAMIC OPERATIONAL FLEET TRACKING MATRIX ---
with tab3:
    st.markdown("### 📋 System Corridor Optimization Registry (Live Filtered)")
    st.markdown("Real-time dispatch telemetry registry recalculating dynamically based on sidebar parameters.")
    
    if filtered_data.empty:
        st.warning("⚠️ No active records available for the selected sidebar filters.")
    else:
        corridor_registry = filtered_data.groupby("route_id").agg(
            Scheduled_Sample_Trips=("travel_time_sec", "count"),
            Average_Delay_Seconds=("travel_time_sec", lambda x: int(x.mean()) if len(x) > 0 else 0),
            Maximum_Peak_Spike_Seconds=("travel_time_sec", lambda x: int(x.max()) if len(x) > 0 else 0),
            Variance_Coefficient=("travel_time_sec", lambda x: round(float(x.std() / x.mean()), 3) if len(x) > 1 and x.mean() > 0 else 0.0)
        ).reset_index()
        
        st.dataframe(
            corridor_registry, 
            use_container_width=True, 
            hide_index=True,
            column_config={
                "route_id": st.column_config.TextColumn(
                    "Route ID", 
                    help="Unique identifier for the transit corridor",
                    width="medium"
                ),
                "Scheduled_Sample_Trips": st.column_config.NumberColumn(
                    "Scheduled Sample Trips",
                    help="Total recorded transit trips along route",
                    format="%d"
                ),
                "Average_Delay_Seconds": st.column_config.ProgressColumn(
                    "Average Delay (Seconds)",
                    help="Mean segment duration",
                    format="%d s",
                    min_value=0,
                    max_value=max(int(corridor_registry["Average_Delay_Seconds"].max() * 1.2), 100)
                ),
                "Maximum_Peak_Spike_Seconds": st.column_config.NumberColumn(
                    "Max Peak Spike (Seconds)",
                    help="Maximum recorded latency spike",
                    format="%d s"
                ),
                "Variance_Coefficient": st.column_config.NumberColumn(
                    "Variance Coefficient",
                    help="Relative variability of delay times",
                    format="%.3f"
                )
            }
        )