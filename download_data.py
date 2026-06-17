import yfinance as yf

data = yf.download(
    "^GSPC",
    start="2000-01-01",
    end="2025-01-01"
)

data.to_csv("dataset/yahoo_sp500.csv")

print(data.shape)
print("Yahoo dataset saved.")