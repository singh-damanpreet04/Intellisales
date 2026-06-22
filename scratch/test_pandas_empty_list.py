import pandas as pd

dates = pd.date_range(start='2025-01-31', periods=6, freq='ME')
forecast = []
lower = [140000.0] * 6
upper = [260000.0] * 6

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
