# ⚡ Tesla Motors (TSLA) Quantitative Predictive Suite

An interactive deep learning time-series forecasting web application built with **Streamlit**, comparing **SimpleRNN** and **Long Short-Term Memory (LSTM)** neural network architectures across multiple future lookahead horizons.

## 🎯 Project Domain & Scope
* [cite_start]**Domain:** Financial Services & Quantitative Asset Management [cite: 9]
* [cite_start]**Objective:** Model and evaluate the behavior of Tesla's stock closing price across 1-day, 5-day, and 10-day prediction intervals using sequential neural networks[cite: 11, 20, 21].
* [cite_start]**Core Toolkit:** Data Cleansing, Moving Average Feature Engineering (MA20/MA50), Rolling Volatility Metrics, MinMaxScaler Normalization, Deep Learning Model Inference, and Interactive Interface Deployment[cite: 6, 7, 55, 75].

## 📊 Core Features & Implementation Architecture
* **Sequential Feature Engineering:** Adds localized market indicators like a 20-day and 50-day moving average along with localized daily price volatility boundaries.
* [cite_start]**Multi-Horizon Analysis:** Configured separate modeling targets to track price momentum anomalies over 1-Day, 5-Day, and 10-Day shifts[cite: 21].
* **Executive Presentation Dashboard:** Built a customized high-visibility web suite designed specifically to break down complex evaluation metrics into clear business-centric visualizations.