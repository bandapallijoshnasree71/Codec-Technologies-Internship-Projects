import yfinance as yf
import datetime as dt
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# 1. Ask the computer to get Apple (AAPL) stock data
print("Fetching data...")
data = yf.download("AAPL", start="2023-01-01", end="2024-01-01")

# 2. Convert dates into numbers so the math works
data['Date_Ordinal'] = data.index.map(dt.datetime.toordinal)
X = data['Date_Ordinal'].values.reshape(-1, 1) # The 'Dates'
y = data['Close'].values                        # The 'Prices'

# 3. Create the "Predictor" and train it on our data
model = LinearRegression()
model.fit(X, y)

# 4. Predict the price for a future date (e.g., Dec 30, 2024)
future_date = dt.datetime(2024, 12, 30).toordinal()
prediction = model.predict([[future_date]])
predicted_price = float(prediction.item())

print(f"Predicted Price: ${predicted_price:.2f}")

# 5. Show a graph of what happened
plt.plot(data.index, y, label="Actual Price")
plt.title("Stock Price Over Time")
plt.show()