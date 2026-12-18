import pandas as pd

# Load the Melbourne housing dataset
df = pd.read_csv("data/melb_data.csv")

print("=== First 5 Rows ===")
print(df.head())

print("\n=== Dataset Shape ===")
print(df.shape)

print("\n=== Data Types ===")
print(df.dtypes)

print("\n=== Missing Values per Column ===")
print(df.isna().sum())
