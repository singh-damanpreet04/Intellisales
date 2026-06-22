import pandas as pd

dates = pd.Series([pd.Timestamp('2025-01-31'), pd.Timestamp('2025-02-28')], index=[12, 13])
forecast = [200000.0, 210000.0]
lower = [140000.0, 150000.0]
upper = [260000.0, 270000.0]

try:
    df = pd.DataFrame({
        'Date': dates,
        'Forecast': forecast,
        'Lower_CI': lower,
        'Upper_CI': upper
    })
    print("DataFrame successfully created:")
    print(df)
except Exception as e:
    print("Error:", e)
