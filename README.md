# Ex.No: 6               HOLT WINTERS METHOD
### Date: 04-12-2026



### AIM:
To implement the Holt Winters Method Model using Python.


### ALGORITHM:
1. You import the necessary libraries
2. You load a CSV file containing daily sales data into a DataFrame, parse the 'date' column as
datetime, and perform some initial data exploration
3. You group the data by date and resample it to a monthly frequency (beginning of the month
4. You plot the time series data
5. You import the necessary 'statsmodels' libraries for time series analysis
6. You decompose the time series data into its additive components and plot them:
7. You calculate the root mean squared error (RMSE) to evaluate the model's performance
8. You calculate the mean and standard deviation of the entire sales dataset, then fit a Holt-
Winters model to the entire dataset and make future predictions
9. You plot the original sales data and the predictions
### PROGRAM:
```
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler

# 1. Load dataset and filter for a single stock
df = pd.read_csv('World-Stock-Prices-Dataset.csv')

ticker = 'AAPL'  # Change to any Ticker in the dataset (e.g., 'MSFT', 'NVDA', 'JPM')
stock_df = df[df['Ticker'] == ticker].copy()

# Normalize timezone-aware timestamps to naive datetime, sort, and index
stock_df['Date'] = pd.to_datetime(stock_df['Date'], utc=True).dt.tz_localize(None)
stock_df = stock_df.sort_values('Date').set_index('Date')

print(stock_df[['Open', 'High', 'Low', 'Close', 'Volume']].head())

# 2. Resample to monthly start ('MS') using mean closing price
data_monthly = stock_df['Close'].resample('MS').mean().dropna()

plt.figure(figsize=(10, 4))
data_monthly.plot(title=f'{ticker} Monthly Mean Closing Price')
plt.xlabel('Date')
plt.ylabel('Close Price')
plt.tight_layout()
plt.show()

# 3. Scale data and decompose time series
scaler = MinMaxScaler()
scaled_data = pd.Series(
    scaler.fit_transform(data_monthly.values.reshape(-1, 1)).flatten(),
    index=data_monthly.index
)

# Shift by +1 so values stay strictly positive for multiplicative seasonality
scaled_positive = scaled_data + 1.0

plt.figure(figsize=(10, 4))
scaled_positive.plot(title=f'{ticker} Scaled Monthly Closing Price (+1)')
plt.xlabel('Date')
plt.ylabel('Scaled Value')
plt.tight_layout()
plt.show()

decomposition = seasonal_decompose(data_monthly, model='additive', period=12)
decomposition.plot()
plt.tight_layout()
plt.show()

# 4. Train-test split (80% train, 20% test) and evaluation
split_idx = int(len(scaled_positive) * 0.8)
train_data = scaled_positive.iloc[:split_idx]
test_data = scaled_positive.iloc[split_idx:]

with warnings.catch_warnings():
    warnings.simplefilter('ignore', category=UserWarning)
    model_hw = ExponentialSmoothing(
        train_data,
        trend='add',
        seasonal='mul',
        seasonal_periods=12,
        initialization_method='estimated'
    ).fit(method='L-BFGS-B', minimize_kwargs={'options': {'maxiter': 1000}})

test_predictions = model_hw.forecast(steps=len(test_data))

plt.figure(figsize=(10, 4))
ax = train_data.plot(label='train_data')
test_data.plot(ax=ax, label='test_data')
test_predictions.plot(ax=ax, label='test_predictions')
ax.legend()
ax.set_title(f'{ticker} Holt-Winters Visual Evaluation')
ax.set_xlabel('Date')
ax.set_ylabel('Scaled Value')
plt.tight_layout()
plt.show()

rmse = np.sqrt(mean_squared_error(test_data, test_predictions))
mae = mean_absolute_error(test_data, test_predictions)
print(f'RMSE: {rmse}')
print(f'MAE: {mae}')
print(f'Std and Mean: ({scaled_positive.std()}, {scaled_positive.mean()})')

# 5. Fit final model on full monthly series and forecast 12 months ahead
with warnings.catch_warnings():
    warnings.simplefilter('ignore', category=UserWarning)
    final_model = ExponentialSmoothing(
        data_monthly,
        trend='add',
        seasonal='mul',
        seasonal_periods=12,
        initialization_method='estimated'
    ).fit(method='L-BFGS-B', minimize_kwargs={'options': {'maxiter': 1000}})

forecast_steps = 12
final_predictions = final_model.forecast(steps=forecast_steps)
print('\nFuture 12-Month Forecast:')
print(final_predictions)

plt.figure(figsize=(10, 4))
ax = data_monthly.plot(label='data_monthly')
final_predictions.plot(ax=ax, label='final_predictions')
ax.legend()
ax.set_title(f'{ticker} 12-Month Closing Price Forecast')
ax.set_xlabel('Date')
ax.set_ylabel('Monthly Mean Close Price')
plt.tight_layout()
plt.show()
```

### OUTPUT:


## TEST_PREDICTION
<img width="1262" height="491" alt="image" src="https://github.com/user-attachments/assets/bd8eb005-403c-40f2-ad7b-8317846a6b7d" />




## FINAL_PREDICTION

<img width="647" height="382" alt="image" src="https://github.com/user-attachments/assets/55a3bfd6-7d30-4ee8-aa3d-c2f4779ce9c6" />



<img width="1317" height="490" alt="image" src="https://github.com/user-attachments/assets/29dd1678-a564-4a61-bdda-aadcab4e4a7c" />


### RESULT:
Thus the program run successfully based on the Holt Winters Method model.
