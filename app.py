import gradio as gr
import pandas as pd
import numpy as np
import yfinance as yf

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

import plotly.graph_objects as go


# ====================================================
# RSI CALCULATION
# ====================================================

def calculate_rsi(close_prices, period=14):

    delta = close_prices.diff()

    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)

    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()

    rs = avg_gain / avg_loss

    rsi = 100 - (100 / (1 + rs))

    return rsi


# ====================================================
# MAIN PREDICTION FUNCTION
# ====================================================

def predict_stock(ticker):

    try:

        ticker = ticker.strip().upper()

        # Download Data
        df = yf.download(
            ticker,
            period="5y",
            auto_adjust=True,
            progress=False
        )

        # Fix MultiIndex issue
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        if df.empty:
            return "❌ Invalid ticker or no data found.", None

        # Technical Indicators
        df["SMA20"] = df["Close"].rolling(20).mean()
        df["SMA50"] = df["Close"].rolling(50).mean()
        df["RSI"] = calculate_rsi(df["Close"])

        # Tomorrow's Close
        df["Target"] = df["Close"].shift(-1)

        df.dropna(inplace=True)

        if len(df) < 100:
            return "❌ Not enough historical data available.", None

        features = [
            "Open",
            "High",
            "Low",
            "Volume",
            "SMA20",
            "SMA50",
            "RSI"
        ]

        X = df[features]
        y = df["Target"]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            shuffle=False
        )

        model = RandomForestRegressor(
            n_estimators=300,
            max_depth=12,
            random_state=42
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)

        latest_features = X.iloc[-1:]

        predicted_price = model.predict(latest_features)[0]

        current_price = df["Close"].iloc[-1]

        expected_move = predicted_price - current_price

        if expected_move > 0:
            signal = "🟢 BUY"
        else:
            signal = "🔴 SELL"

        result = f"""
📊 STOCK ANALYSIS

Ticker: {ticker}

Current Price: {current_price:.2f}

Predicted Next Close: {predicted_price:.2f}

Expected Move: {expected_move:.2f}

Signal: {signal}

Model MAE: {mae:.2f}
"""

        # Chart
        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["Close"],
                mode="lines",
                name="Close Price"
            )
        )

        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["SMA20"],
                mode="lines",
                name="SMA20"
            )
        )

        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["SMA50"],
                mode="lines",
                name="SMA50"
            )
        )

        fig.update_layout(
            title=f"{ticker} Price Analysis",
            xaxis_title="Date",
            yaxis_title="Price",
            template="plotly_dark",
            height=600
        )

        return result, fig

    except Exception as e:
        return f"❌ Error: {str(e)}", None


# ====================================================
# UI DESIGN
# ====================================================

custom_css = """
.gradio-container {
    max-width: 1200px !important;
    margin: auto;
}

footer {
    visibility: hidden;
}
"""


with gr.Blocks(
    theme=gr.themes.Soft(),
    css=custom_css
) as demo:

    gr.Markdown(
        """
# 📈 AI Stock Price Predictor

### Scikit-Learn + Random Forest + Technical Indicators

Enter any stock ticker:

**US Stocks**
- AAPL
- TSLA
- MSFT
- NVDA

**Indian Stocks**
- RELIANCE.NS
- TCS.NS
- INFY.NS
- HDFCBANK.NS
"""
    )

    with gr.Row():

        ticker_input = gr.Textbox(
            label="Stock Ticker",
            placeholder="Example: AAPL or RELIANCE"
        )

        predict_button = gr.Button(
            "Predict",
            variant="primary"
        )

    output_text = gr.Textbox(
        label="Prediction Result",
        lines=12
    )

    output_chart = gr.Plot()

    predict_button.click(
        fn=predict_stock,
        inputs=ticker_input,
        outputs=[
            output_text,
            output_chart
        ]
    )

demo.launch()