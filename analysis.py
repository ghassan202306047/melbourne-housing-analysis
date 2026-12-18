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
