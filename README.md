# Melbourne Housing Data Analysis

Exploratory data analysis of Melbourne property sales using **Pandas** and **NumPy**, managed with Git branching and verified local execution.

## Dataset

- **Name:** Melbourne Housing Snapshot (Version 4)
- **Source:** [Kaggle — Melbourne Housing Snapshot (v4)](https://www.kaggle.com/datasets/dansbecker/melbourne-housing-snapshot/versions/4/data)
- **Origin & License:** Snapshot of Tony Pino's dataset scraped weekly from Domain.com.au, published by DanB under `CC BY-NC-SA 4.0`.
- **File:** `data/melb_data.csv` — `2.78 MB` (`2,780,441` bytes)
- **Raw Dimensions:** `18,396` rows × `22` columns (including an unlabeled exported index column read as `Unnamed: 0`)
- **Cleaned Dimensions:** `15,064` rows × `19` columns (`0` missing values; `81.9%` of rows retained, plus the engineered `Price_per_Room` column during analysis)

> **Note:** Original column typos (`Lattitude`, `Longtitude`) are preserved as named in the source CSV.

## Project Structure

```text
melbourne-housing-analysis/
├── data/
│   └── melb_data.csv    # Raw dataset (unchanged)
├── analysis.py          # Inspection, cleaning, Pandas analysis, and NumPy analysis
├── .gitignore           # Excludes .venv/, __pycache__/, *.pyc, and .env
└── README.md
```

## How to run

Verified on Linux Mint with **Python 3.12**, **pandas 3.1.2**, and **numpy 2.5.5**.

```bash
git clone https://github.com/ghassan202306047/melbourne-housing-analysis.git
cd melbourne-housing-analysis
python3 -m venv .venv
source .venv/bin/activate
pip install pandas numpy
python analysis.py
ls -lh results/summary.csv
```

*(On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`.)*

## Data Cleaning Strategy

Cleaning is applied to a copy (`df_clean`) so `data/melb_data.csv` remains unmodified. The index is reset after dropping rows so NumPy positional indices (`argmin` / `argmax`) align directly with `iloc`.

| Column(s) | Missing Count (%) | Action | Rationale |
| --- | --- | --- | --- |
| `Unnamed: 0` | 0 (0%) | Drop column | Old exported row index with no analytical meaning |
| `BuildingArea`, `YearBuilt` | 10,634 (57.8%), 9,438 (51.3%) | Drop columns | More than half of values are missing; imputation would fabricate most of the column, and dropping rows would discard over half the dataset |
| `Distance`, `Postcode`, `Regionname`, `Propertycount` | 1 each (<0.01%) | Drop row | Avoids fabricating geographic or postal metadata |
| `Lattitude`, `Longtitude` | 3,332 each (18.1%) | Drop rows | Median imputation would stack thousands of properties onto one fake coordinate; the single row missing the 4 columns above also fell in this group (`18,396 - 3,332 = 15,064`) |
| `Bedroom2`, `Bathroom`, `Car`, `Landsize` | 3,469–4,793 (18.9%–26.1%) | Fill with median | Numeric, skewed, or discrete values; median resists outliers and avoids fractional imputations (computed after row drops) |
| `CouncilArea` | 6,163 (33.5%) | Fill with `"Unknown"` | Categorical column; guessing a council distorts `groupby` summaries, while dropping rows wastes a third of the dataset |

## Key Findings

### Pandas Analysis

- **Selection & Filtering:** Demonstrated label-based selection (`loc[0:4, ...]`, inclusive) and position-based selection (`iloc[0:5, 0:5]`, exclusive). Filtered properties with **3+ rooms priced under 1,000,000 AUD**: **4,662 properties (30.95%)**.
- **Feature Engineering (`Price_per_Room`):** Computed as `Price / Rooms` rather than `Price / Landsize` to avoid division-by-zero on apartments with `Landsize = 0.0` (verified `0` infinite values).
- **Top 5 Most Expensive Properties (AUD):**
  1. `35 Bevis St`, Mulgrave — `9,000,000.00` (`3,000,000.00` per room)
  2. `49 Mangarra Rd`, Canterbury — `8,000,000.00` (`1,600,000.00` per room)
  3. `49 Lisson Gr`, Hawthorn — `7,650,000.00` (`1,912,500.00` per room)
  4. `42 Hampden Rd`, Armadale — `6,800,000.00` (`1,700,000.00` per room)
  5. `15 Barry St`, Kew — `6,500,000.00` (`1,083,333.33` per room)
- **Price Statistics by Region (AUD):** Mean exceeds median in all 8 regions, indicating consistent right-skewness.

| Region | Count | Mean (AUD) | Median (AUD) |
| --- | ---: | ---: | ---: |
| Southern Metropolitan | 5,191 | 1,360,881.38 | 1,230,000.00 |
| Eastern Metropolitan | 1,669 | 1,101,787.38 | 1,002,000.00 |
| South-Eastern Metropolitan | 560 | 896,238.11 | 825,000.00 |
| Northern Metropolitan | 4,281 | 893,996.26 | 800,000.00 |
| Western Metropolitan | 3,204 | 857,264.26 | 780,000.00 |
| Eastern Victoria | 65 | 710,092.03 | 690,000.00 |
| Northern Victoria | 54 | 600,407.41 | 547,500.00 |
| Western Victoria | 40 | 396,831.25 | 393,750.00 |

### NumPy Analysis (`numpy-analysis` branch merged into `main`)

- **Core Price Statistics (AUD, `15,064` values, `0` NaNs):**
  - Mean: `1,067,009.80` | Median: `900,000.00` (mean is **18.6% higher** than median)
  - Std: `639,191.06` (`59.9%` of the mean)
  - Min: `85,000.00` | Max: `9,000,000.00`
  - Percentiles (`P25` / `P75` / `P90`): `640,000.00` / `1,320,000.00` / `1,830,000.00` (IQR = `680,000.00`)
- **Extremes (`argmin` / `argmax`):**
  - **Cheapest:** `202/51 Gordon St`, Footscray — 1-room unit (`u`), `Landsize = 0.0`, `Price = 85,000.00` AUD
  - **Most Expensive:** `35 Bevis St`, Mulgrave — 3-room house (`h`), `Landsize = 744.0`, `Price = 9,000,000.00` AUD (`Price_per_Room = 3,000,000.00`)
- **Threshold Classification (`np.where` at `1,000,000` AUD):**
  - Standard (`< 1M`): **8,705** (`57.79%`)
  - High (`>= 1M`): **6,359** (`42.21%`)
- **Top 10% Luxury Segment (`>= 1,830,000` AUD, Boolean Mask):**
  - **1,518** properties (slightly above `1,506` due to ties at `1,830,000` AUD)
  - Mean Price: `2,492,156.38` AUD | Mean `Price_per_Room`: `674,824.15` AUD
- **Normalization & Outliers:**
  - Min-Max `[0, 1]`: `min = 0.0000`, `max = 1.0000`, **`mean = 0.1102`** (compressed toward the lower end by extreme high prices)
  - Z-score: `mean = 0.000000`, `std = 1.0000`, `max Z = 12.41`
  - Outliers (`|Z| > 3`, above ~`2,984,583` AUD): **260 properties (1.73%)**, all in the upper tail

## Limitations

This analysis is limited by missing structural fields (`BuildingArea`, `YearBuilt`), unadjusted sale dates, small rural regional samples, and an extreme `9,000,000` AUD Mulgrave listing that skews mean-based metrics and scaling.

- **Extreme Upper Outlier:** `35 Bevis St`, Mulgrave (`9,000,000` AUD for 3 rooms on `744.0` sqm, `Z = +12.41`, ~`12,097` AUD/sqm) heavily compresses Min-Max scaling and inflates mean-based metrics. It may represent a development site or a data-entry error; it was retained and flagged rather than silently deleted.
- **Small Regional Samples:** `Eastern`, `Northern`, and `Western Victoria` combined contain only **159 properties (1.06%)**, so direct comparisons with metropolitan regions (e.g., `Southern Metropolitan` averaging `3.43×` higher than `Western Victoria`) should be interpreted cautiously.
- **Omitted Structural Features:** Dropping `BuildingArea` (`57.8%` missing) and `YearBuilt` (`51.3%` missing) prevents analyzing floor area or property age effects on price.
- **Imputation & Geographic Bias:** Median imputation on `Bedroom2`, `Bathroom`, `Car`, and `Landsize` (`18.9%–26.1%` missing) artificially reduces variance in those features. Dropping `3,332` rows lacking coordinates may bias representation if missingness is non-random across suburbs.
- **Unusual Low Extreme & Zero Landsize:** The `85,000` AUD unit in Footscray (`Landsize = 0.0`) may represent a studio, student housing, or misclassified entry; zero land values also confirm `Landsize` cannot be used blindly as a denominator.
- **No Temporal Adjustment:** `Date` was not parsed to adjust sale prices for market changes across the collection period.

## Git Workflow

1. Initialize repository on `main` and add `.gitignore`
2. Load `melb_data.csv` and inspect structure and missing values
3. Clean missing values with documented strategies per column
4. Add Pandas selection, filtering, `Price_per_Room`, sorting, and `groupby` analysis
5. Branch `numpy-analysis`: add NumPy statistics, `argmin`/`argmax`, `np.where`, boolean masking, and normalization
6. Merge `numpy-analysis` into `main` using `--no-ff`
7. Add `README.md` documenting dataset, cleaning decisions, findings, and limitations

## Results

The grouped summary exported to `results/summary.csv` aggregates Melbourne property prices by `Regionname` and `Type` (`count`, `mean`, `median`, and `max`), showing that houses (`h`) in `Southern Metropolitan` have the highest average (`1,802,641.50` AUD) and median (`1,640,500.00` AUD), while `South-Eastern Metropolitan` houses hold the single highest price (`9,000,000.00` AUD). Using NumPy, a standardized `Price_per_Room_zscore` column (`mean ≈ 0`, `std = 1.0000`) was added to measure how far each property's price per room deviates from the dataset average, with the first Abbotsford listing sitting at `+2.07`. The column reaches a maximum z-score of `+14.68`—even more extreme than overall `Price` (`+12.41`)—highlighting how strongly the 3-room, `9,000,000` AUD Mulgrave listing skews price-per-room values.

In the top 10 region-and-type groups, location outweighs property type: townhouses (`t`) in `Southern Metropolitan` average `1,216,102.09` AUD, exceeding houses (`h`) in `Eastern` (`1,198,445.69`), `Northern` (`1,020,572.34`), `South-Eastern` (`948,409.74`), and `Western Metropolitan` (`941,897.55`).

Edited on GitHub
