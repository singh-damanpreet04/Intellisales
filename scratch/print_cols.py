import pandas as pd
df = pd.read_csv("indian_ecommerce_pricing_revenue_growth_36_months.csv")
print("Columns in dataset:")
print(list(df.columns))
print("\nSample values:")
for col in df.columns:
    print(f"{col}: {df[col].dropna().unique()[:5]} (nunique: {df[col].nunique()})")
