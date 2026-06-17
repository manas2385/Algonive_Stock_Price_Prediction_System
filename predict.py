import numpy as np
import pandas as pd

from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler

model = load_model(
    "stock_model_combined.keras"
)

df = pd.read_csv("dataset/sp500.csv")

df['Close'] = (
    df['Close']
    .astype(str)
    .str.replace(',', '', regex=False)
    .astype(float)
)

scaler = MinMaxScaler()

scaled_data = scaler.fit_transform(
    df[['Close']]
)

last_60 = scaled_data[-60:]

predictions = []

current_batch = last_60.reshape(
    1,
    60,
    1
)


for i in range(7):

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

print("\nNext 7 Day Forecast:")

for i, price in enumerate(
    future_prices,
    start=1
):
    print(
        f"Day {i}: {price[0]:.2f}"
    )