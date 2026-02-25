from flask import Flask, render_template, request
import yfinance as yf
import numpy as np
import joblib
from tensorflow.keras.models import load_model

app = Flask(__name__)

# Load trained model and scaler
model = load_model("my_model.keras")
scaler = joblib.load("scaler.save")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        stock_symbol = request.form["stock_symbol"]

        # Download 6 months data
        data = yf.download(stock_symbol, period="6mo")

        if data.empty:
            return render_template("index.html", error="Invalid Stock Symbol")

        close_prices = data["Close"].values.reshape(-1, 1)

        last_actual_price = close_prices[-1][0]

        # Take last 60 days
        last_60_days = close_prices[-60:]

        scaled_data = scaler.transform(last_60_days)

        X_test = np.reshape(scaled_data, (1, scaled_data.shape[0], 1))

        prediction = model.predict(X_test)

        predicted_price = scaler.inverse_transform(prediction)[0][0]

        percent_change = ((predicted_price - last_actual_price) / last_actual_price) * 100

        if percent_change > 1:
            suggestion = "BUY 📈"
        elif percent_change < -1:
            suggestion = "SELL 📉"
        else:
            suggestion = "HOLD 🤝"

        # Prepare chart data (last 30 days)
        chart_data = close_prices[-30:].flatten().tolist()

        return render_template(
            "index.html",
            actual=round(last_actual_price, 2),
            prediction=round(predicted_price, 2),
            percent=round(percent_change, 2),
            suggestion=suggestion,
            chart_data=chart_data
        )

    except Exception as e:
        return render_template("index.html", error="Something went wrong")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)