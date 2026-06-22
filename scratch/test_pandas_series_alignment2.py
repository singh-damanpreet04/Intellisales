import pandas as pd

dates = pd.Series([pd.Timestamp('2025-01-31'), pd.Timestamp('2025-02-28')], index=[36, 37])
forecast = pd.Series([200000.0, 210000.0], index=[0, 1])
lower = pd.Series([140000.0, 150000.0], index=[0, 1])
upper = pd.Series([260000.0, 270000.0], index=[0, 1])

df = pd.DataFrame({
    'Date': dates,
    'Forecast': forecast,
    'Lower_CI': lower,
    'Upper_CI': upper
})
print("Resulting DataFrame:")
print(df)
