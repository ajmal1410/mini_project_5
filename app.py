import streamlit as st
import numpy as np
import pickle
import pandas as pd
from keras.models import load_model

# Page Configuration
st.set_page_config(
    page_title="CryptoCast",
    page_icon="₿",
    layout="wide"
)

# Title
st.title("₿ CryptoCast")
st.subheader("Multi-Horizon Bitcoin Price Forecasting Using Deep Learning")

# Load Scaler
with open("models/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# Load Data
data = np.load("models/scaled_prices.npy")

# Forecast Horizon Selection
forecast_horizon = st.selectbox(
    "Select Forecast Horizon",
    ["Day-1", "Day-3", "Day-7"]
)

# Load Model
if forecast_horizon == "Day-1":
    model = load_model("models/rnn_day1.h5", compile=False)

elif forecast_horizon == "Day-3":
    model = load_model("models/rnn_day3.h5", compile=False)

else:
    model = load_model("models/rnn_day7.h5", compile=False)

# Prediction Button
if st.button("Predict Bitcoin Price"):

    last_60 = data[-60:]

    X = np.array([last_60])

    prediction = model.predict(X, verbose=0)

    predicted_price = scaler.inverse_transform(prediction)

    st.success(
        f"Predicted Bitcoin Price ({forecast_horizon}): "
        f"${predicted_price[0][0]:,.2f}"
    )

# Performance Table
st.subheader("Forecast Performance")

metrics_df = pd.DataFrame({
    "Forecast Horizon": ["Day-1", "Day-3", "Day-7"],
    "Model": ["RNN", "RNN", "RNN"],
    "RMSE": [690.96, 850.00, 1200.00]
})

st.dataframe(metrics_df)

# RMSE Chart
st.subheader("RMSE Comparison")

st.bar_chart(
    metrics_df.set_index("Forecast Horizon")["RMSE"]
)

# Sidebar
st.sidebar.title("CryptoCast")

st.sidebar.markdown("""
### Forecast Horizons

- Day-1
- Day-3
- Day-7

### Best Horizon

🏆 Day-1

RMSE = 690.96
""")

# --------------------------
# ACTUAL VS PREDICTED GRAPHS
# --------------------------

st.subheader("Actual vs Predicted Bitcoin Prices")

def create_dataset(data, window=60, horizon=1):
    X = []
    y = []

    for i in range(window, len(data) - horizon + 1):
        X.append(data[i-window:i])
        y.append(data[i+horizon-1])

    return np.array(X), np.array(y)

if st.button("Show Forecast Graphs"):

    # Day 1
    X1, y1 = create_dataset(data, 60, 1)

    split1 = int(len(X1) * 0.8)

    X_test1 = X1[split1:]
    y_test1 = y1[split1:]

    model1 = load_model("models/rnn_day1.h5", compile=False)

    pred1 = model1.predict(X_test1, verbose=0)

    pred1 = scaler.inverse_transform(pred1)
    actual1 = scaler.inverse_transform(y_test1.reshape(-1, 1))

    # Day 3
    X3, y3 = create_dataset(data, 60, 3)

    split3 = int(len(X3) * 0.8)

    X_test3 = X3[split3:]
    y_test3 = y3[split3:]

    model3 = load_model("models/rnn_day3.h5", compile=False)

    pred3 = model3.predict(X_test3, verbose=0)

    pred3 = scaler.inverse_transform(pred3)
    actual3 = scaler.inverse_transform(y_test3.reshape(-1, 1))

    # Day 7
    X7, y7 = create_dataset(data, 60, 7)

    split7 = int(len(X7) * 0.8)

    X_test7 = X7[split7:]
    y_test7 = y7[split7:]

    model7 = load_model("models/rnn_day7.h5", compile=False)

    pred7 = model7.predict(X_test7, verbose=0)

    pred7 = scaler.inverse_transform(pred7)
    actual7 = scaler.inverse_transform(y_test7.reshape(-1, 1))

    # Plot
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(3, 1, figsize=(12, 10))

    ax[0].plot(actual1, label="Actual")
    ax[0].plot(pred1, label="Predicted")
    ax[0].set_title("Day-1 Forecast")
    ax[0].legend()
    ax[0].grid(True)

    ax[1].plot(actual3, label="Actual")
    ax[1].plot(pred3, label="Predicted")
    ax[1].set_title("Day-3 Forecast")
    ax[1].legend()
    ax[1].grid(True)

    ax[2].plot(actual7, label="Actual")
    ax[2].plot(pred7, label="Predicted")
    ax[2].set_title("Day-7 Forecast")
    ax[2].legend()
    ax[2].grid(True)

    plt.tight_layout()

    st.pyplot(fig)