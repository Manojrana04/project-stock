import streamlit as st
import yfinance as yf
from sklearn.linear_model import LinearRegression
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime
import time

# Page configuration
st.set_page_config(
    page_title="Stock Price Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Ultra-Premium CSS Styling
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700;800&family=Space+Mono:wght@400;700&display=swap');
    
    * {
        font-family: 'Poppins', sans-serif;
    }
    
    /* Animated background */
    .stApp {
        background: linear-gradient(-45deg, #ee7752, #e73c7e, #23a6d5, #23d5ab);
        background-size: 400% 400%;
        animation: gradient 15s ease infinite;
        min-height: 100vh;
    }
    
    @keyframes gradient {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    
    /* Dark text for all content */
    body, .stApp, .main {
        color: #1a1a1a !important;
    }
    
    p, span, div, label, h1, h2, h3, h4, h5, h6 {
        color: #1a1a1a !important;
    }
    
    .stTextInput label {
        color: #1a1a1a !important;
        font-weight: 600 !important;
    }
    
    .stSelectSlider label {
        color: #1a1a1a !important;
        font-weight: 600 !important;
    }
    
    /* Main title styling with animation */
    .title-container {
        text-align: center;
        padding: 3rem 2rem;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        border-radius: 25px;
        margin-bottom: 2.5rem;
        color: white;
        box-shadow: 0 20px 60px rgba(0, 0, 0, 0.3),
                    inset 0 1px 0 rgba(255, 255, 255, 0.2);
        border: 2px solid rgba(255, 255, 255, 0.1);
        animation: slideDown 0.8s cubic-bezier(0.34, 1.56, 0.64, 1);
        backdrop-filter: blur(10px);
    }
    
    @keyframes slideDown {
        from {
            opacity: 0;
            transform: translateY(-50px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    .title-container h1 {
        font-size: 3.5rem;
        margin: 0;
        text-shadow: 3px 3px 6px rgba(0, 0, 0, 0.4),
                     0 0 30px rgba(255, 255, 255, 0.2);
        letter-spacing: 2px;
        font-weight: 800;
        background: linear-gradient(45deg, #fff, #f0f0f0);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    
    .title-container p {
        margin-top: 1rem;
        font-size: 1.4rem;
        opacity: 0.95;
        text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.2);
        font-weight: 300;
        letter-spacing: 1px;
    }
    
    /* Input section with glassmorphism */
    .input-section {
        background: rgba(255, 255, 255, 0.15);
        backdrop-filter: blur(20px);
        padding: 2.5rem;
        border-radius: 20px;
        margin-bottom: 2.5rem;
        border: 2px solid rgba(255, 255, 255, 0.2);
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
        animation: fadeInUp 0.8s ease-out 0.2s both;
    }
    
    @keyframes fadeInUp {
        from {
            opacity: 0;
            transform: translateY(30px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    /* Enhanced input fields */
    .stTextInput > div > div > input {
        background: rgba(255, 255, 255, 0.9) !important;
        border: 2px solid #667eea !important;
        border-radius: 15px !important;
        padding: 15px 20px !important;
        font-size: 1.1rem !important;
        font-weight: 500 !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.2) !important;
    }
    
    .stTextInput > div > div > input:focus {
        border-color: #764ba2 !important;
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.4) !important;
        transform: translateY(-2px) !important;
    }
    
    /* Premium metric cards */
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        color: white;
        padding: 2rem;
        border-radius: 20px;
        text-align: center;
        box-shadow: 0 10px 40px rgba(0, 0, 0, 0.2),
                    inset 0 1px 0 rgba(255, 255, 255, 0.2);
        border: 1px solid rgba(255, 255, 255, 0.2);
        transition: all 0.4s cubic-bezier(0.34, 1.56, 0.64, 1);
        animation: scaleIn 0.6s ease-out;
    }
    
    @keyframes scaleIn {
        from {
            opacity: 0;
            transform: scale(0.8);
        }
        to {
            opacity: 1;
            transform: scale(1);
        }
    }
    
    .metric-card:hover {
        transform: translateY(-8px) scale(1.05);
        box-shadow: 0 20px 50px rgba(0, 0, 0, 0.3),
                    inset 0 1px 0 rgba(255, 255, 255, 0.3);
    }
    
    .metric-card h3 {
        margin: 0;
        font-size: 0.95rem;
        opacity: 0.95;
        font-weight: 600;
        letter-spacing: 0.5px;
    }
    
    .metric-card .value {
        font-size: 2.2rem;
        font-weight: 800;
        margin-top: 0.8rem;
        font-family: 'Space Mono', monospace;
        text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.2);
    }
    
    /* Button styling with premium effects */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%) !important;
        color: white !important;
        border-radius: 15px !important;
        font-weight: 700 !important;
        padding: 12px 30px !important;
        border: 2px solid rgba(255, 255, 255, 0.2) !important;
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.4) !important;
        transition: all 0.4s cubic-bezier(0.34, 1.56, 0.64, 1) !important;
        font-size: 1.1rem !important;
        letter-spacing: 0.5px !important;
        text-transform: uppercase !important;
    }
    
    .stButton > button:hover {
        box-shadow: 0 15px 40px rgba(102, 126, 234, 0.6) !important;
        transform: translateY(-4px) !important;
        border-color: rgba(255, 255, 255, 0.4) !important;
    }
    
    .stButton > button:active {
        transform: translateY(-2px) !important;
    }
    
    /* Chart container */
    .chart-container {
        background: rgba(255, 255, 255, 0.95);
        border-radius: 20px;
        padding: 2rem;
        box-shadow: 0 15px 40px rgba(0, 0, 0, 0.15);
        margin-bottom: 2rem;
        border: 2px solid rgba(102, 126, 234, 0.1);
        animation: fadeInUp 0.8s ease-out 0.3s both;
    }
    
    /* Table container */
    .table-container {
        background: rgba(255, 255, 255, 0.95);
        border-radius: 20px;
        padding: 2rem;
        box-shadow: 0 15px 40px rgba(0, 0, 0, 0.15);
        margin-bottom: 2rem;
        border: 2px solid rgba(102, 126, 234, 0.1);
        animation: fadeInUp 0.8s ease-out 0.4s both;
    }
    
    /* Analysis section */
    .analysis-section {
        background: rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(20px);
        border-radius: 20px;
        padding: 2.5rem;
        margin-top: 2rem;
        border: 2px solid rgba(255, 255, 255, 0.2);
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
        animation: fadeInUp 0.8s ease-out 0.5s both;
    }
    
    /* Info boxes with animation */
    .info-box {
        background: linear-gradient(135deg, rgba(227, 242, 253, 0.9) 0%, rgba(243, 229, 245, 0.9) 100%);
        border-left: 6px solid #667eea;
        padding: 1.5rem;
        border-radius: 15px;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 20px rgba(102, 126, 234, 0.15);
        animation: slideInLeft 0.6s ease-out;
        color: #1a1a1a !important;
    }
    
    .info-box h3, .info-box h4, .info-box p, .info-box strong {
        color: #1a1a1a !important;
    }
    
    .info-box ol, .info-box ul {
        color: #1a1a1a !important;
    }
    
    .info-box li {
        color: #1a1a1a !important;
    }
    
    @keyframes slideInLeft {
        from {
            opacity: 0;
            transform: translateX(-30px);
        }
        to {
            opacity: 1;
            transform: translateX(0);
        }
    }
    
    /* Error boxes */
    .error-box {
        background: linear-gradient(135deg, rgba(255, 235, 238, 0.95) 0%, rgba(252, 228, 236, 0.95) 100%);
        border-left: 6px solid #f44336;
        padding: 1.5rem;
        border-radius: 15px;
        box-shadow: 0 8px 20px rgba(244, 67, 54, 0.15);
        animation: shake 0.5s ease-in-out;
        color: #1a1a1a !important;
    }
    
    .error-box strong, .error-box p {
        color: #1a1a1a !important;
    }
    
    @keyframes shake {
        0%, 100% { transform: translateX(0); }
        25% { transform: translateX(-10px); }
        75% { transform: translateX(10px); }
    }
    
    /* Sidebar styling */
    .sidebar .sidebar-content {
        background: rgba(255, 255, 255, 0.1) !important;
        backdrop-filter: blur(20px) !important;
    }
    
    /* Divider with animation */
    .divider {
        height: 3px;
        background: linear-gradient(90deg, transparent, #667eea, #764ba2, #f093fb, transparent);
        margin: 2.5rem 0;
        animation: expandWidth 0.8s ease-out;
    }
    
    @keyframes expandWidth {
        from {
            width: 0;
        }
        to {
            width: 100%;
        }
    }
    
    /* Subheader styling */
    h3 {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-weight: 700 !important;
        font-size: 1.6rem !important;
        letter-spacing: 0.5px !important;
    }
    
    /* Loading spinner animation */
    .stSpinner > div {
        border-color: #667eea !important;
    }
    
    /* Metric text styling */
    .stMetric {
        background: rgba(255, 255, 255, 0.9);
        padding: 1.5rem;
        border-radius: 15px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.08);
        border-left: 4px solid #667eea;
        transition: all 0.3s ease;
    }
    
    .stMetric:hover {
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.12);
        transform: translateY(-2px);
    }
    
    /* Footer styling */
    .footer {
        text-align: center;
        color: rgba(255, 255, 255, 0.8);
        font-size: 0.95rem;
        margin-top: 3rem;
        padding: 2rem;
        background: rgba(0, 0, 0, 0.1);
        border-radius: 15px;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    /* Scrollbar styling */
    ::-webkit-scrollbar {
        width: 10px;
    }
    
    ::-webkit-scrollbar-track {
        background: rgba(0, 0, 0, 0.1);
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(180deg, #667eea, #764ba2, #f093fb);
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(180deg, #764ba2, #f093fb, #667eea);
    }
    </style>
""", unsafe_allow_html=True)

# Header with animation
st.markdown("""
    <div class="title-container">
        <h1>🚀 STOCK PRICE PREDICTOR</h1>
        <p>✨ AI-Powered Financial Intelligence Engine ✨</p>
    </div>
""", unsafe_allow_html=True)

# Sidebar configuration
with st.sidebar:
    st.markdown("### ⚙️ Advanced Configuration")
    st.markdown("---")
    
    period = st.select_slider(
        "📅 Historical Data Period",
        options=["1mo", "3mo", "6mo", "1y"],
        value="1mo",
        help="Choose the historical period for deep analysis"
    )
    
    st.markdown("---")
    st.markdown("### 🎯 About This Engine")
    st.success("""
        **Technology Stack:**
        - 🤖 Linear Regression ML Model
        - 📊 Real-time Yahoo Finance Data
        - 📈 Advanced Technical Analysis
        
        **Disclaimer:**
        Educational purposes only. Not financial advice.
    """)

# Main content
st.markdown('<div class="input-section">', unsafe_allow_html=True)

col1, col2, col3 = st.columns([2, 1, 1])

with col1:
    symbol = st.text_input(
        "🔍 Stock Symbol Search",
        value="RELIANCE.NS",
        placeholder="e.g., RELIANCE.NS, TCS.NS, INFY.NS",
        help="Enter Indian stock ticker (NSE: .NS, BSE: .BO)"
    )

with col2:
    predict_button = st.button("🚀 PREDICT", use_container_width=True, key="predict_btn")

with col3:
    refresh_button = st.button("🔄 REFRESH", use_container_width=True, key="refresh_btn")

st.markdown('</div>', unsafe_allow_html=True)

# Process prediction
if predict_button and symbol:
    with st.spinner(f"🔄 Analyzing {symbol.upper()}... Loading market data..."):
        try:
            # Download historical data
            df = yf.download(symbol.upper(), period=period, progress=False)['Close'].dropna()
            
            if len(df) < 10:
                st.markdown(f"""
                    <div class="error-box">
                    <strong>❌ Insufficient Data</strong><br>
                    Symbol: {symbol.upper()} | Data points: {len(df)}<br>
                    Please choose a longer period or verify the stock symbol.
                    </div>
                """, unsafe_allow_html=True)
            else:
                # Prepare data
                X = np.arange(len(df)).reshape(-1, 1)
                y = df.values
                
                # Train Linear Regression model
                model = LinearRegression()
                model.fit(X, y)
                
                # Predict next 5 days
                next_days = np.arange(len(df), len(df) + 5).reshape(-1, 1)
                preds = model.predict(next_days)
                preds = [float(round(p, 2)) for p in preds.flatten()]
                
                # Get current price and metrics
                current_price = float(df.iloc[-1])
                previous_price = float(df.iloc[-2]) if len(df) > 1 else current_price
                price_change = current_price - previous_price
                change_pct = (price_change / previous_price) * 100 if previous_price != 0 else 0
                
                # Display key metrics
                st.markdown("### 💰 Real-Time Market Snapshot")
                metric_cols = st.columns(5)
                
                with metric_cols[0]:
                    st.markdown(f"""
                        <div class="metric-card">
                            <h3>💵 Current</h3>
                            <div class="value">₹{current_price:.2f}</div>
                        </div>
                    """, unsafe_allow_html=True)
                
                with metric_cols[1]:
                    arrow = "📈" if price_change >= 0 else "📉"
                    st.markdown(f"""
                        <div class="metric-card">
                            <h3>Change</h3>
                            <div class="value">{arrow} {change_pct:+.2f}%</div>
                        </div>
                    """, unsafe_allow_html=True)
                
                with metric_cols[2]:
                    st.markdown(f"""
                        <div class="metric-card">
                            <h3>🎯 Day 1</h3>
                            <div class="value">₹{preds[0]}</div>
                        </div>
                    """, unsafe_allow_html=True)
                
                with metric_cols[3]:
                    st.markdown(f"""
                        <div class="metric-card">
                            <h3>🎯 Day 3</h3>
                            <div class="value">₹{preds[2]}</div>
                        </div>
                    """, unsafe_allow_html=True)
                
                with metric_cols[4]:
                    st.markdown(f"""
                        <div class="metric-card">
                            <h3>🎯 Day 5</h3>
                            <div class="value">₹{preds[4]}</div>
                        </div>
                    """, unsafe_allow_html=True)
                
                # Create advanced visualization
                st.markdown("### 📊 Advanced Price Analysis & Forecast")
                st.markdown('<div class="chart-container">', unsafe_allow_html=True)
                
                # Prepare data for chart
                pred_dates = pd.date_range(start=df.index[-1], periods=6, freq='D')[1:]
                
                fig = go.Figure()
                
                # Historical data with enhanced styling
                fig.add_trace(go.Scatter(
                    x=df.index,
                    y=df.values,
                    mode='lines',
                    name='📈 Historical Price',
                    line=dict(color='#667eea', width=4),
                    fill='tozeroy',
                    fillcolor='rgba(102, 126, 234, 0.15)',
                    hovertemplate='<b>Historical Data</b><br>Date: %{x|%Y-%m-%d}<br>Price: ₹%{y:.2f}<br><extra></extra>'
                ))
                
                # Predictions with premium styling
                pred_x = list(df.index[-1:]) + list(pred_dates)
                pred_y = [df.iloc[-1]] + preds
                
                fig.add_trace(go.Scatter(
                    x=pred_x,
                    y=pred_y,
                    mode='lines+markers',
                    name='🔮 AI Forecast',
                    line=dict(color='#f093fb', width=4, dash='dash'),
                    marker=dict(size=12, symbol='star', line=dict(width=2, color='white')),
                    hovertemplate='<b>Prediction</b><br>Date: %{x|%Y-%m-%d}<br>Forecast: ₹%{y:.2f}<br><extra></extra>'
                ))
                
                # Add trend line
                fig.add_trace(go.Scatter(
                    x=pred_x,
                    y=pred_y,
                    mode='lines',
                    name='Trend',
                    line=dict(color='rgba(240, 147, 251, 0.3)', width=1),
                    fill=None,
                    hoverinfo='skip'
                ))
                
                fig.update_layout(
                    title=f"<b>{symbol.upper()} - Advanced Price Analysis</b>",
                    xaxis_title="📅 Date Timeline",
                    yaxis_title="💹 Price in Rupees (₹)",
                    hovermode='x unified',
                    height=500,
                    template='plotly_white',
                    font=dict(size=12, family="Poppins"),
                    plot_bgcolor='rgba(240, 240, 245, 0.5)',
                    paper_bgcolor='white',
                    margin=dict(l=60, r=60, t=80, b=60),
                    legend=dict(
                        orientation="h",
                        yanchor="bottom",
                        y=1.02,
                        xanchor="right",
                        x=1,
                        bgcolor="rgba(255, 255, 255, 0.8)",
                        bordercolor="rgba(102, 126, 234, 0.3)",
                        borderwidth=1
                    )
                )
                
                st.plotly_chart(fig, use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)
                
                # Display predictions table with premium styling
                st.markdown("### 📋 5-Day Detailed Forecast")
                st.markdown('<div class="table-container">', unsafe_allow_html=True)
                
                pred_df = pd.DataFrame({
                    '📅 Day': [f'Day {i}' for i in range(1, 6)],
                    '💹 Predicted Price (₹)': [f'₹{p:.2f}' for p in preds],
                    '📊 Change from Now (%)': [f'{((p - current_price) / current_price * 100):+.2f}%' for p in preds],
                    '💰 Expected Gain/Loss (₹)': [f'₹{(p - current_price):+.2f}' for p in preds]
                })
                
                st.dataframe(pred_df, use_container_width=True, hide_index=True)
                st.markdown('</div>', unsafe_allow_html=True)
                
                # Premium analysis section
                st.markdown("### 💡 Advanced Market Intelligence")
                st.markdown('<div class="analysis-section">', unsafe_allow_html=True)
                
                analysis_col1, analysis_col2, analysis_col3 = st.columns(3)
                
                avg_pred = np.mean(preds)
                trend_direction = "📈 BULLISH" if preds[-1] > current_price else "📉 BEARISH"
                change_pct_pred = ((preds[-1] - current_price) / current_price) * 100
                volatility = np.std(preds)
                momentum = np.mean(np.diff(preds))
                
                with analysis_col1:
                    st.metric(
                        "📊 Average Forecast",
                        f"₹{avg_pred:.2f}",
                        f"{((avg_pred - current_price) / current_price * 100):+.2f}% from current",
                        delta_color="off"
                    )
                
                with analysis_col2:
                    st.metric(
                        "📈 Trend Signal",
                        trend_direction,
                        f"{change_pct_pred:+.2f}% by Day 5"
                    )
                
                with analysis_col3:
                    st.metric(
                        "⚡ Market Momentum",
                        f"₹{momentum:+.2f}",
                        f"Daily change rate"
                    )
                
                st.markdown('</div>', unsafe_allow_html=True)
                
                # Executive Summary
                st.markdown("### 📌 Executive Summary")
                
                summary_card = f"""
                <div class="info-box">
                <h4>📊 Analysis Report</h4>
                <table style="width: 100%; border-collapse: collapse;">
                    <tr>
                        <td style="padding: 8px; font-weight: 600;">Symbol:</td>
                        <td style="padding: 8px;">{symbol.upper()}</td>
                    </tr>
                    <tr>
                        <td style="padding: 8px; font-weight: 600;">Current Price:</td>
                        <td style="padding: 8px;">₹{current_price:.2f}</td>
                    </tr>
                    <tr>
                        <td style="padding: 8px; font-weight: 600;">Day 5 Forecast:</td>
                        <td style="padding: 8px;">₹{preds[-1]:.2f}</td>
                    </tr>
                    <tr>
                        <td style="padding: 8px; font-weight: 600;">Expected Change:</td>
                        <td style="padding: 8px; color: {'green' if change_pct_pred > 0 else 'red'};">{change_pct_pred:+.2f}%</td>
                    </tr>
                    <tr>
                        <td style="padding: 8px; font-weight: 600;">Analysis Period:</td>
                        <td style="padding: 8px;">Last {period} ({len(df)} trading days)</td>
                    </tr>
                    <tr>
                        <td style="padding: 8px; font-weight: 600;">Trend:</td>
                        <td style="padding: 8px;">{trend_direction}</td>
                    </tr>
                </table>
                </div>
                """
                st.markdown(summary_card, unsafe_allow_html=True)
                
        except Exception as e:
            st.markdown(f"""
                <div class="error-box">
                <strong>❌ Analysis Failed</strong><br>
                <strong>Error:</strong> {str(e)}<br>
                <strong>Tip:</strong> Verify the stock symbol (e.g., RELIANCE.NS for NSE stocks)
                </div>
            """, unsafe_allow_html=True)

elif not predict_button and not refresh_button:
    st.markdown("""
        <div class="info-box">
        <h3>👋 Welcome to Stock Price Predictor!</h3>
        <p><strong>Get Started in 3 Simple Steps:</strong></p>
        <ol style="font-size: 1.1rem; line-height: 1.8;">
            <li>📝 <strong>Enter Stock Symbol</strong> (e.g., RELIANCE.NS, TCS.NS, INFY.NS)</li>
            <li>⚙️ <strong>Adjust Period</strong> using the sidebar (1mo, 3mo, 6mo, 1y)</li>
            <li>🚀 <strong>Click Predict</strong> to generate AI forecasts</li>
        </ol>
        <hr style="border: none; border-top: 2px solid rgba(102, 126, 234, 0.3); margin: 1.5rem 0;">
        <p><strong>💡 Pro Tips:</strong></p>
        <ul style="font-size: 1rem;">
            <li>🇮🇳 Indian NSE stocks end with <code>.NS</code></li>
            <li>🏦 Indian BSE stocks end with <code>.BO</code></li>
            <li>📊 Longer periods provide more reliable predictions</li>
            <li>⚠️ Use for analysis only, not investment advice</li>
        </ul>
        </div>
    """, unsafe_allow_html=True)

# Premium Footer
st.markdown("""
    <div class="footer">
    <p><strong>🚀 Stock Price Predictor Engine</strong></p>
    <p>Powered by Machine Learning | Real-time Market Data | Advanced Analytics</p>
    <p style="font-size: 0.85rem; opacity: 0.7;">⚠️ Disclaimer: For educational purposes only. Not financial advice.</p>
    </div>
""", unsafe_allow_html=True)



