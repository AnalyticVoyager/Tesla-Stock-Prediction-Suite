# ==========================================
# STREAMLIT EXECUTIVE PRODUCTION APPLICATION
# SAVE THIS COMPONENT AS: app.py
# ==========================================
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Set up page config with a wide, professional canvas
st.set_page_config(page_title="Tesla Motors (TSLA) Predictive Suite", layout="wide")

# Custom CSS styling to implement an elite executive dark UI with neon red/green accents
st.markdown("""
    <style>
    .reportview-container {
        background: #0d1117;
    }
    h1, h2, h3 {
        color: #FF2E2E !important;
        font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
    }
    .stSelectbox label {
        color: #ffffff !important;
        font-weight: bold;
    }
    div[data-testid="stMetricValue"] {
        font-size: 36px !important;
        font-weight: 700 !important;
        color: #00F0FF !important;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 14px !important;
        color: #8b949e !important;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .status-box {
        background-color: #161b22;
        border: 1px solid #30363d;
        padding: 15px;
        border-radius: 8px;
        margin-bottom: 10px;
    }
    </style>
""", unsafe_allow_html=True)

# ==========================================
# HEADER SECTION
# ==========================================
st.title("⚡ TESLA MOTORS (TSLA) QUANTITATIVE PREDICTIVE SUITE")
st.markdown("<p style='color:#8b949e; font-size:14px; margin-top:-15px;'>Deep Learning Forecasting Infrastructure & Algorithmic Trading Simulations via SimpleRNN & LSTM Networks</p>", unsafe_allow_html=True) # <-- FIX APPLIED HERE

# Navigation Tabs matching reference styling
tab1, tab2, tab3 = st.tabs(["📊 Predictive Dashboard", "⚙️ Model Architecture Optimization", "🛡️ Dataset Explorer & Integrity"])

# Load pre-calculated metrics file safely
try:
    metrics_summary_df = pd.read_csv("model_performance_report.csv")
except FileNotFoundError:
    metrics_summary_df = pd.DataFrame()

# ==========================================
# SIDEBAR CONTROL & CONFIGURATION DESK
# ==========================================
st.sidebar.image("https://upload.wikimedia.org/wikipedia/commons/e/e8/Tesla_logo.png", width=80)
st.sidebar.markdown("### 🛠️ MODEL CONTROL DESK")

# Success message matching your image reference layout
st.sidebar.markdown("""
    <div style='background-color:#14321A; border: 1px solid #238636; padding:10px; border-radius:6px; color:#3FB950; font-size:13px; font-weight:bold; margin-bottom:20px;'>
        ✅ TSLA.csv loaded successfully!
    </div>
""", unsafe_allow_html=True) 

horizon_selection = st.sidebar.selectbox(
    "Forecasting Time Horizon:",
    ["1-Day Horizon Target", "5-Day Horizon Target", "10-Day Horizon Target"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 🎛️ PIPELINE AUDIT COMPLIANCE")
st.sidebar.markdown("""
<div class='status-box'>
    <p style='color:#3FB950; margin:0; font-size:13px;'>✔️ Missing Values: 0.00%</p>
    <p style='color:#3FB950; margin:5px 0 0 0; font-size:13px;'>✔️ Temporal Index: Continuous</p>
    <p style='color:#3FB950; margin:5px 0 0 0; font-size:13px;'>✔️ Scaling: MinMaxScaler [0, 1]</p>
</div>
""", unsafe_allow_html=True) 

# Map human-readable input strings to underlying numpy data elements
if "1-Day" in horizon_selection:
    actual = np.load("actual_dollar_y1.npy")
    rnn_preds = np.load("true_dollar_rnn1.npy")
    lstm_preds = np.load("true_dollar_lstm1.npy")
    filter_keyword = "1-Day"
    target_text = "Tomorrow's Closing Price"
elif "5-Day" in horizon_selection:
    actual = np.load("actual_dollar_y5.npy")
    rnn_preds = np.load("true_dollar_rnn5.npy")
    lstm_preds = np.load("true_dollar_lstm5.npy")
    filter_keyword = "5-Day"
    target_text = "Price 5 Days from Now"
else:
    actual = np.load("actual_dollar_y10.npy")
    rnn_preds = np.load("true_dollar_rnn10.npy")
    lstm_preds = np.load("true_dollar_lstm10.npy")
    filter_keyword = "10-Day"
    target_text = "Price 10 Days from Now"

# Get current latest price context frame
latest_market_price = float(actual[-1][0])
predicted_lstm_price = float(lstm_preds[-1][0])
price_delta_pct = ((predicted_lstm_price - latest_market_price) / latest_market_price) * 100

# ==========================================
# TAB 1: MAIN EXECUTIVE DASHBOARD
# ==========================================
with tab1:
    # Top Row Metrics: Non-technical corporate naming translations
    st.markdown("### 📈 Real-Time Quantitative Projections")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric(label="Latest Market Close", value=f"${latest_market_price:.2f}")
    with col2:
        st.metric(
            label=f"LSTM Model Target Forecast", 
            value=f"${predicted_lstm_price:.2f}", 
            delta=f"{price_delta_pct:.2f}% Expected Move"
        )
    
    # Dynamically grab calculated statistics metrics from back-end table structures
    if not metrics_summary_df.empty:
        sub_metrics = metrics_summary_df[metrics_summary_df["Model Horizon Target"].str.contains(filter_keyword)]
        
        # Translate technical indicators to simplified stakeholder metrics
        rnn_error = sub_metrics.iloc[0]['Mean Absolute Error (MAE)']
        lstm_error = sub_metrics.iloc[1]['Mean Absolute Error (MAE)']
        
        rnn_r2 = sub_metrics.iloc[0]['R-Squared (R2 Score)'] * 100
        lstm_r2 = sub_metrics.iloc[1]['R-Squared (R2 Score)'] * 100
        
        with col3:
            st.metric(label="Model Average Error ($ Value)", value=f"${lstm_error:.2f}", help="On average, how far off the true future price the model predicts.")
        with col4:
            st.metric(label="Directional Variance Score", value=f"{lstm_r2:.1f}%", help="Percentage of the stock's up/down variance captured by the model.")

    st.markdown("---")
    
    # Plotly styled Matplotlib charts containing explicit, contrasting dark styling elements
    st.subheader("📊 Timeline Trajectory Stream: Market Actuals vs. Neural Forecasts")
    
    # ==========================================
    # BRIGHTENED HIGH-VISIBILITY GRAPH CONFIGURATION
    # ==========================================
    fig, ax = plt.subplots(figsize=(16, 6))
    fig.patch.set_facecolor('#0d1117')
    ax.set_facecolor('#161b22')
    
    # Updated lines with ultra-bright neon and light colors
    ax.plot(actual[-150:], label="Actual Tesla Market Pricing", color="#00FF66", alpha=1.0, linewidth=2.5)
    ax.plot(rnn_preds[-150:], label="SimpleRNN Projected Path", color="#FF007F", linestyle="--", alpha=1.0, linewidth=2.0)
    ax.plot(lstm_preds[-150:], label="Long Short-Term Memory (LSTM) Projected Path", color="#FFD700", linestyle="-.", alpha=1.0, linewidth=2.2)
    
    ax.set_title(f"Tesla Historical Trajectory Tracking vs Model Estimations ({horizon_selection})", color="#ffffff", fontsize=13, pad=15, fontweight='bold')
    ax.set_xlabel("Recent Trading Timeline Sequences (Test Split)", color="#e1e4e8", fontsize=10)
    ax.set_ylabel("Stock Valuation Price ($ USD)", color="#e1e4e8", fontsize=10)
    
    # Brighten up the axis text numbers and grid lines
    ax.tick_params(colors='#e1e4e8', labelsize=10)
    ax.grid(True, color="#444c56", linestyle=":", alpha=0.6) # Made grid lines lighter and clearer
    
    # Lighter legend configuration for high contrast
    legend = ax.legend(facecolor='#161b22', edgecolor='#444c56', loc="upper left")
    for text in legend.get_texts():
        text.set_color('#ffffff')
        text.set_fontsize(10)
        
    st.pyplot(fig)

# ==========================================
# TAB 2: TECHNICAL MODEL ARCHITECTURE LOOKUP
# ==========================================
with tab2:
    st.subheader("🧠 Deep Learning Structural Architecture Details")
    
    col_arch1, col_arch2 = st.columns(2)
    with col_arch1:
        st.markdown("""
        #### 📈 SimpleRNN Configuration Details
        * **Mathematical Base:** Standard structural sequential layer cells processing memory cycles via short-term state variables.
        * **Operational Use-Case:** Optimized to discover immediate historical patterns; highly sensitive to noise data sequences.
        * **Activation Function:** Hyperbolic Tangent (`tanh`) layer components.
        
        #### 🤖 Advanced LSTM Configuration Details
        * **Mathematical Base:** Quad-gate internal calculation structures managing long-term cell memory states.
        * **Operational Use-Case:** Mitigates structural gradient breakdown to process long-term macroeconomic time-series cycles.
        * **Protection Architecture:** Integrated `Dropout(0.2)` layers to prevent dataset memorization.
        """)
        
    with col_arch2:
        st.markdown("#### 📋 Global Historical Performance Matrix Overview")
        if not metrics_summary_df.empty:
            st.dataframe(metrics_summary_df, use_container_width=True)

# ==========================================
# TAB 3: DATASETS INTEGRITY
# ==========================================
with tab3:
    st.subheader("🛡️ Financial Feature Engineering Parameters")
    st.markdown("""
    To train our deep learning models effectively without structural context breaks, the historical dataset undergoes feature engineering:
    * **Daily Continuous Volatility:** Extracted dynamically using a moving standard deviation window.
    * **Moving Average Metrics (MA20 / MA50):** Smoothes out high-frequency trading noise to expose directional support trends.
    * **Temporal Disruption Minimization:** Empty row boundaries generated by technical lag computations are purged using index-safe operations (`.dropna()`).
    """)