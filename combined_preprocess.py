import pandas as pd
import numpy as np

from sklearn.preprocessing import MinMaxScaler

df1 = pd.read_csv("dataset/sp500.csv")

df1["Date"] = pd.to_datetime(df1["Date"])

df1["Close"] = (
    df1["Close"]
    .astype(str)
    .str.replace(",", "", regex=False)
    .astype(float)
)

df1 = df1[["Date", "Close"]]


# =====================================
# Load Yahoo Dataset
# =====================================

df2 = pd.read_csv("dataset/yahoo_sp500.csv")

# Rename first column

df2.rename(
    columns={"Price": "Date"},
    inplace=True
)

# Remove garbage rows

df2 = df2.iloc[2:].copy()

# Keep required columns

df2 = df2[["Date", "Close"]]

# Convert types

df2["Date"] = pd.to_datetime(df2["Date"])

df2["Close"] = (
    df2["Close"]
    .astype(float)
)

df = pd.concat(
    [df1, df2],
    ignore_index=True
)

df = df.drop_duplicates(
    subset=["Date"]
)

df = df.sort_values(
    "Date"
)

print("Combined Shape:")
print(df.shape)

scaler = MinMaxScaler()

scaled_data = scaler.fit_transform(
    df[["Close"]]
)

X = []
y = []

sequence_length = 60

for i in range(
    sequence_length,
    len(scaled_data)
):

    X.append(
        scaled_data[
            i-sequence_length:i,
            0
        ]
    )

    y.append(
        scaled_data[
            i,
            0
        ]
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


np.save(
    "X_combined.npy",
    X
)

np.save(
    "y_combined.npy",
    y
)

print("\nCombined dataset saved.")