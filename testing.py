import pandas as pd

# Try with cp1252 (common for Windows-encoded CSVs)
df = pd.read_csv(
    "/Users/marianareyes/Desktop/Projects/superstore-insights-streamlit/sales_data_sample.csv",
    encoding="cp1252"
)

print(df.info())
