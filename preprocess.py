import pandas as pd
import numpy as np

from sklearn.preprocessing import MinMaxScaler



df = pd.read_csv("dataset/sp500.csv")

print("Original Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns)

df['Date'] = pd.to_datetime(df['Date'])

df = df.sort_values('Date')



data = df[['Close']].copy()

# Remove commas from values like 1,049.34

data['Close'] = (
    data['Close']
    .astype(str)
    .str.replace(',', '', regex=False)
)


data['Close'] = data['Close'].astype(float)

print("\nUsing Close Price")
print(data.head())

print("\nData Types:")
print(data.dtypes)



scaler = MinMaxScaler(feature_range=(0, 1))

scaled_data = scaler.fit_transform(data)

# Save scaler for later prediction

np.save("scaler.npy", [scaler.data_min_, scaler.data_max_])



X = []
y = []

sequence_length = 60

for i in range(sequence_length, len(scaled_data)):

    X.append(
        scaled_data[i-sequence_length:i, 0]
    )

    y.append(
        scaled_data[i, 0]
    )

X = np.array(X)
y = np.array(y)



X = X.reshape(
    X.shape[0],
    X.shape[1],
    1
)

print("\nX Shape:", X.shape)
print("y Shape:", y.shape)



np.save("X.npy", X)
np.save("y.npy", y)

print("\nPreprocessing Complete")
print("Files Saved:")
print("- X.npy")
print("- y.npy")
print("- scaler.npy")