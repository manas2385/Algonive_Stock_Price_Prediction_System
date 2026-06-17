import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import yfinance as yf

from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler

# ====================================
# PAGE CONFIG
# ====================================

st.set_page_config(
    page_title="Stock Price Prediction System",
    page_icon="📈",
    layout="wide"
)

# ====================================
# TITLE
# ====================================

st.title("📈 Stock Price Prediction System")
st.markdown(
    "Deep Learning based Stock Forecasting using LSTM, S&P500 Dataset and Yahoo Finance"
)

# ====================================
# LOAD MODEL
# ====================================

model = load_model("stock_model_combined.keras")

# ====================================
# LOAD DATASET
# ====================================

df = pd.read_csv("dataset/sp500.csv")

df["Close"] = (
    df["Close"]
    .astype(str)
    .str.replace(",", "", regex=False)
    .astype(float)
)

df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date")

# ====================================
# MOVING AVERAGES
# ====================================

df["MA50"] = df["Close"].rolling(50).mean()
df["MA100"] = df["Close"].rolling(100).mean()
df["MA200"] = df["Close"].rolling(200).mean()

# ====================================
# FORECAST
# ====================================

scaler = MinMaxScaler()

scaled_data = scaler.fit_transform(
    df[["Close"]]
)

last_60 = scaled_data[-60:]

current_batch = last_60.reshape(
    1,
    60,
    1
)

predictions = []

for _ in range(7):

    pred = model.predict(
        current_batch,
        verbose=0
    )[0]

    predictions.append(pred[0])

    current_batch = np.append(
        current_batch[:, 1:, :],
        [[pred]],
        axis=1
    )

future_prices = scaler.inverse_transform(
    np.array(predictions).reshape(-1, 1)
)

future_prices = future_prices.flatten()

# ====================================
# KPI CARDS
# ====================================

current_price = df["Close"].iloc[-1]

forecast_price = future_prices[-1]

change_percent = (
    (forecast_price - current_price)
    / current_price
) * 100

col1, col2, col3 = st.columns(3)

col1.metric(
    "Current Price",
    f"${current_price:.2f}"
)

col2.metric(
    "7-Day Forecast",
    f"${forecast_price:.2f}"
)

col3.metric(
    "Expected Change",
    f"{change_percent:.2f}%"
)

# ====================================
# TABS
# ====================================

tab1, tab2, tab3 = st.tabs(
    [
        "📊 Historical Analysis",
        "🔮 Forecast",
        "📈 Live Stock"
    ]
)

# ====================================
# TAB 1
# ====================================

with tab1:

    st.subheader("Historical Price Analysis")

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=df["Date"],
            y=df["Close"],
            name="Close Price"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=df["Date"],
            y=df["MA50"],
            name="MA50"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=df["Date"],
            y=df["MA100"],
            name="MA100"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=df["Date"],
            y=df["MA200"],
            name="MA200"
        )
    )

    fig.update_layout(
        title="Price and Moving Averages"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

# ====================================
# TAB 2
# ====================================

with tab2:

    st.subheader("Next 7-Day Forecast")

    forecast_df = pd.DataFrame({
        "Day": [
            f"Day {i}"
            for i in range(1, 8)
        ],
        "Predicted Price": future_prices
    })

    st.dataframe(
        forecast_df,
        use_container_width=True
    )

    st.line_chart(
        forecast_df.set_index("Day")
    )

    if future_prices[-1] > future_prices[0]:

        st.success(
            "📈 Bullish Trend Predicted"
        )

    else:

        st.error(
            "📉 Bearish Trend Predicted"
        )

    csv = forecast_df.to_csv(
        index=False
    )

    st.download_button(
        "Download Forecast Report",
        csv,
        "forecast.csv",
        "text/csv"
    )

# ====================================
# TAB 3
# ====================================

with tab3:

    st.subheader("Live Stock Analysis")

    ticker = st.text_input(
        "Enter Stock Symbol",
        "AAPL"
    )

    if st.button(
        "Analyze Stock"
    ):

        try:

            data = yf.download(
                ticker,
                start="2020-01-01"
            )

            st.success(
                f"Loaded {ticker}"
            )

            st.dataframe(
                data.tail()
            )

            fig2 = go.Figure()

            fig2.add_trace(
                go.Scatter(
                    x=data.index,
                    y=data["Close"],
                    name=ticker
                )
            )

            fig2.update_layout(
                title=f"{ticker} Stock Price"
            )

            st.plotly_chart(
                fig2,
                use_container_width=True
            )

        except Exception as e:

            st.error(
                str(e)
            )

# ====================================
# FOOTER
# ====================================

st.markdown("---")

st.markdown(
    """
    Developed using:
    
    - TensorFlow
    - LSTM Deep Learning
    - Yahoo Finance
    - Plotly
    - Streamlit
    """
)