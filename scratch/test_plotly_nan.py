import pandas as pd
import numpy as np
import plotly.graph_objects as go

# Create a dataframe with Date and Forecast where Forecast has NaN values
df = pd.DataFrame({
    'Date': pd.date_range(start='2025-01-31', periods=3, freq='ME'),
    'Forecast': [np.nan, np.nan, np.nan]
})

fig = go.Figure()
fig.add_trace(go.Scatter(x=df['Date'], y=df['Forecast']))
print("Figure data:")
print(fig.data[0])
