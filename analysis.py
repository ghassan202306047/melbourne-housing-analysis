from pathlib import Path
import numpy as np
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

# --- Data Cleaning ---
# Work on a copy so the raw DataFrame remains unchanged for comparison
df_clean = df.copy()

# Unnamed: 0 is an old exported index with no analytical value, so drop it.
# BuildingArea (10,634 missing, 57.8%) and YearBuilt (9,438 missing, 51.3%) miss over
# half of their values; imputing them would fabricate most of the column, and dropping
# those rows would discard over half the dataset, so both columns are dropped.
df_clean = df_clean.drop(columns=["Unnamed: 0", "BuildingArea", "YearBuilt"])

# Distance, Postcode, Regionname, and Propertycount each miss only 1 row.
# Dropping those rows avoids inventing geographic or postal metadata.
df_clean = df_clean.dropna(subset=["Distance", "Postcode", "Regionname", "Propertycount"])

# Lattitude and Longtitude each miss 3,332 rows.
# Imputing coordinates with the median would place thousands of properties at one fake
# location, so rows without coordinates are dropped.
df_clean = df_clean.dropna(subset=["Lattitude", "Longtitude"])

# Bedroom2, Bathroom, Car, and Landsize are numeric and skewed or contain outliers.
# Filling with the median (computed after dropping incomplete rows) keeps those rows
# without pulling estimates toward extreme values.
for col in ["Bedroom2", "Bathroom", "Car", "Landsize"]:
    df_clean[col] = df_clean[col].fillna(df_clean[col].median())

# CouncilArea is a categorical text column with 6,163 missing values.
# Filling with "Unknown" preserves these rows for analysis without guessing a council.
df_clean["CouncilArea"] = df_clean["CouncilArea"].fillna("Unknown")

# Reset index after dropping rows so row positions and labels stay aligned
df_clean = df_clean.reset_index(drop=True)

print("\n=== Cleaned Dataset Shape ===")
print(df_clean.shape)

print("\n=== Missing Values After Cleaning ===")
print(df_clean.isna().sum())

# --- Pandas Selection, Filtering, Feature Engineering, Sorting, and Grouping ---

# Select rows and columns by label using loc (end label 4 is inclusive -> 5 rows)
print("\n=== Selection with loc (labels 0 to 4) ===")
print(df_clean.loc[0:4, ["Suburb", "Rooms", "Type", "Price"]])

# Select rows and columns by integer position using iloc (end position 5 is exclusive -> 5 rows)
print("\n=== Selection with iloc (first 5 rows, first 5 columns) ===")
print(df_clean.iloc[0:5, 0:5])

# Filter rows using a condition on two columns: 3+ rooms and under 1,000,000 AUD
affordable_family = df_clean[(df_clean["Rooms"] >= 3) & (df_clean["Price"] < 1_000_000)]
print(f"\n=== Properties with 3+ Rooms under 1,000,000 AUD: {len(affordable_family)} rows ===")
print(affordable_family[["Suburb", "Rooms", "Type", "Price"]].head())

# Create a new column: price per room (avoids division by zero where Landsize == 0)
df_clean["Price_per_Room"] = (df_clean["Price"] / df_clean["Rooms"]).round(2)
print("\n=== New Column Check (Price_per_Room) ===")
print(df_clean[["Suburb", "Rooms", "Price", "Price_per_Room"]].head())
print("Infinite values in Price_per_Room:", df_clean["Price_per_Room"].isin([float("inf"), float("-inf")]).sum())

# Sort by Price descending and show the top 5 most expensive properties
top_5_expensive = df_clean.sort_values(by="Price", ascending=False).head(5)
print("\n=== Top 5 Most Expensive Properties ===")
print(top_5_expensive[["Suburb", "Address", "Rooms", "Type", "Price", "Price_per_Room"]])

# Group by Regionname and compute count, mean, and median of Price
region_summary = (
    df_clean.groupby("Regionname")["Price"]
    .agg(["count", "mean", "median"])
    .round(2)
    .sort_values(by="mean", ascending=False)
)
print("\n=== Price Statistics by Region ===")
print(region_summary)

# --- NumPy Analysis ---

# Convert cleaned Price and Price_per_Room columns to NumPy arrays
prices = df_clean["Price"].to_numpy()
ppr = df_clean["Price_per_Room"].to_numpy()

print("\n=== NumPy Array Check ===")
print(f"Shape: {prices.shape}, Dtype: {prices.dtype}, NaN count: {np.isnan(prices).sum()}")

# Core NumPy descriptive statistics
price_mean = np.mean(prices)
price_median = np.median(prices)
price_std = np.std(prices)
price_min = np.min(prices)
price_max = np.max(prices)
p25, p75, p90 = np.percentile(prices, [25, 75, 90])

print("\n=== NumPy Price Statistics (AUD) ===")
print(f"Mean:   {price_mean:,.2f}")
print(f"Median: {price_median:,.2f}")
print(f"Std:    {price_std:,.2f}")
print(f"Min:    {price_min:,.2f}")
print(f"Max:    {price_max:,.2f}")
print(f"P25 / P75 / P90: {p25:,.2f} / {p75:,.2f} / {p90:,.2f}")

# Locate cheapest and most expensive properties using argmin / argmax
# Works directly with iloc because df_clean index was reset during cleaning
min_idx = np.argmin(prices)
max_idx = np.argmax(prices)
print("\n=== Extreme Properties (argmin / argmax) ===")
print("Cheapest:", df_clean.iloc[min_idx][["Suburb", "Address", "Rooms", "Type", "Landsize", "Price", "Price_per_Room"]].to_dict())
print("Most Expensive:", df_clean.iloc[max_idx][["Suburb", "Address", "Rooms", "Type", "Landsize", "Price", "Price_per_Room"]].to_dict())

# Thresholding with np.where using 1,000,000 AUD cutoff (matches Pandas filter)
price_tier = np.where(prices >= 1_000_000, "High (>= 1M)", "Standard (< 1M)")
tiers, tier_counts = np.unique(price_tier, return_counts=True)
print("\n=== Price Tier Classification (np.where, 1M AUD Threshold) ===")
for tier, count in zip(tiers, tier_counts):
    print(f"{tier}: {count} ({count / len(prices) * 100:.2f}%)")

# Boolean masking for the top 10% luxury segment
luxury_mask = prices >= p90
luxury_prices = prices[luxury_mask]
luxury_ppr = ppr[luxury_mask]
print(f"\n=== Top 10% Luxury Properties (>= {p90:,.2f} AUD) ===")
print(f"Count: {luxury_prices.size}, Mean Price: {np.mean(luxury_prices):,.2f}, Mean Price/Room: {np.mean(luxury_ppr):,.2f}")

# Min-Max normalization [0, 1] and Z-score standardization
price_minmax = (prices - price_min) / (price_max - price_min)
price_zscore = (prices - price_mean) / price_std

print("\n=== Normalization Check ===")
print(f"Min-Max -> min: {np.min(price_minmax):.4f}, max: {np.max(price_minmax):.4f}, mean: {np.mean(price_minmax):.4f}")
print(f"Z-score -> mean: {np.mean(price_zscore):.6f}, std: {np.std(price_zscore):.4f}, max Z: {np.max(price_zscore):.2f}")
print(f"Price outliers (|Z| > 3): {np.sum(np.abs(price_zscore) > 3)} properties")

# --- Grouped Summary Export (add-summary branch) ---
# Group by Regionname and property Type (h = house, t = townhouse, u = unit)
summary_table = (
    df_clean.groupby(["Regionname", "Type"])["Price"]
    .agg(["count", "mean", "median", "max"])
    .round(2)
    .sort_values(by="mean", ascending=False)
)

# Ensure results/ exists before writing the CSV output
Path("results").mkdir(exist_ok=True)
summary_path = Path("results") / "summary.csv"
summary_table.to_csv(summary_path)

print(f"\n=== Saved Grouped Summary to {summary_path} ===")
print(summary_table.head(10))

# --- NumPy Z-Score Column (add-summary branch) ---
# Reuse the NumPy array ppr (Price_per_Room) to add its z-score as a DataFrame column
ppr_zscore = (ppr - ppr.mean()) / ppr.std()
df_clean["Price_per_Room_zscore"] = ppr_zscore

print("\n=== Price_per_Room Z-Score (First 5 Values) ===")
print(df_clean[["Suburb", "Rooms", "Price_per_Room", "Price_per_Room_zscore"]].head())
print(f"Check -> mean: {ppr_zscore.mean():.6f}, std: {ppr_zscore.std():.4f}, max: {ppr_zscore.max():.2f}")
