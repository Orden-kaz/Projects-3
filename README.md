# Projects-3
## Ozon Electronics Market Analysis & Feature Engineering

**Course:** SDS 307 · Modern Regression Analysis · Fall 2026 *(Team Project — Role: Feature Engineering & Data Transformation)*  
**Notebook:** [rocky_road_code.ipynb](./rocky_road_code.ipynb)  
**Dataset:** 10,187 cleaned electronics records across smartphones (3,950), tablets (3,786), and laptops (2,451) ([`rocky_road_dataset.csv`](./rocky_road_dataset.csv))

---

### 1. Tech Stack

| Category | Tools / Libraries |
| :--- | :--- |
| **Data Processing & Transformation** | `pandas`, `numpy` |
| **Encoding & Scaling** | `scikit-learn` (`LabelEncoder`, `MinMaxScaler`, `get_dummies`) |
| **Visualization** | `matplotlib`, `seaborn` |
| **Statistical & Predictive Modeling** | `scipy.stats`, `RandomForestRegressor`, `XGBoost` |

---

### 2. Data Collection & Pipeline Context

In this group project on Ozon electronics listings (smartphones, tablets, and laptops), raw product catalog and specification records were collected and consolidated into a unified dataset of **10,187 rows and 17 core columns** (`name_card`, `brand`, `category`, `price`, `price_old`, `rating_card`, `reviews_card`, `rating_seller`, `screen_diagonal`, `ram`, `os`, `matrix`, `processor_brand`, `processor_cores`, `ghz_processor`, `hz_screen`, and `battery_capacity`). My primary responsibility in the project was **feature engineering, categorical encoding, and numerical transformation** to turn raw hardware and pricing fields into structured inputs for analysis and modeling.

---

### 3. Feature Engineering & Data Transformation

#### Engineered Domain Features

| Engineered Feature | Formula / Definition | Purpose |
| :--- | :--- | :--- |
| `discount_pct` | `(price_old - price) / price_old × 100` | Captures relative price markdown percentage |
| `price_per_gb_ram` | `price / ram` | Measures cost efficiency per gigabyte of memory |
| `popularity_score` | `rating_card × reviews_card` | Combines product rating and review volume into a single demand proxy |
| `value_score` | `rating_card / (price / 1000)` | Evaluates customer rating per 1,000 currency units spent |
| `performance_index` | `ghz_processor × processor_cores` | Summarizes raw compute capacity across clock speed and core count |
| `price_tier` | Quartile buckets (`Budget`, `Mid`, `Upper-Mid`, `Premium`) | Groups listings into four price tiers using Q1 (52,862), median (78,345), and Q3 (238,833.5) |
| `seller_trust_score` | `rating_seller × log1p(reviews_card)` | Weights seller rating by log-scaled review volume to reduce noisy small counts |

#### Encoding & Scaling Workflow
1. **Brand Text Normalization:** Standardized brand strings (`str.strip().str.capitalize()`) across **67 unique brands** to prevent fragmented category levels.
2. **Categorical Encoding:**
   - Applied `LabelEncoder` to ordinal/low-cardinality identifiers such as `category` (3 classes) and `processor_brand`.
   - Grouped high-cardinality categorical variables (`matrix` top 5 + `Other`; `os` top 6 + `Other_OS`) before One-Hot Encoding (`pd.get_dummies`) to keep feature dimensions manageable.
   - Applied **frequency encoding** (`brand_freq_encoded`) to `brand` (67 unique values) rather than expanding dozens of sparse binary columns.
3. **Skewness Inspection & Scaling:** Evaluated skewness and kurtosis across 17 numeric features (e.g., `price` skewness = `2.84`, `reviews_card` skewness = `12.03`, `price_per_gb_ram` skewness = `50.05`) and applied `MinMaxScaler` to normalize numeric features onto a `[0, 1]` scale.

---

### 4. Exploratory Data Analysis (EDA)

#### Distribution & Feature Visualizations
1. **Price & Discount Distributions:**
   - Prices are strongly right-skewed (median = `78,345`, mean = `215,482.7`, max = `2,453,301`), reflecting the mix of budget tablets/phones and high-end laptops.
2. **Price vs. Hardware & Engineered Features:**
   - Scatter plots across RAM, screen diagonal, battery capacity, and `performance_index` illustrate how higher hardware specs generally align with higher price ceilings while showing wide variation across categories.
   - ![Price vs Features](./price_vs_features.png)
3. **Category, Brand & Correlation Patterns:**
   - Side-by-side comparisons across categories and top brands, alongside a lower-triangle correlation heatmap, highlight strong relationships between hardware specs, review volume, and pricing.

---

### 5. Hypothesis Testing & Modeling Overview

- **Hypothesis Testing:** Two-sample Welch's t-tests and Pearson correlation tests examined price differences across major brands (such as Apple vs. Samsung) and the relationship between RAM and price.
- **Predictive Modeling:** Using the engineered numeric and encoded features, the team trained and compared a baseline **Random Forest Regressor** and an **XGBoost Regressor** (80/20 train-test split) to predict product price using MAE, RMSE, and $R^2$.

---

### 6. Key Insights & Findings

1. **Skewed Pricing & High-Cardinality Specs:** Electronics prices and engineered ratios like `price_per_gb_ram` exhibit heavy right-skewness, making quartile tiers (`price_tier`) and scaled features helpful for comparing diverse devices.
2. **Targeted Encoding Prevents Dimensionality Blowup:** Combining top-category One-Hot Encoding (`matrix`, `os`) with frequency encoding for `brand` (67 brands) kept the feature matrix compact for tree-based models.
3. **Composite Metrics Clarify Trade-offs:** Features like `performance_index`, `value_score`, and `seller_trust_score` translate raw specs and ratings into interpretable business comparisons.

---

### 7. Personal Takeaways (Feature Engineering & Transformation)

My contribution to this group project focused on **feature engineering and data transformation**, and here is what I learned from owning that part of the pipeline:
- **Designing domain features that capture real trade-offs:** Raw columns like `ghz_processor`, `processor_cores`, `price`, and `rating_seller` only tell part of the story on their own. Creating `performance_index`, `value_score`, `price_per_gb_ram`, and `seller_trust_score` helped turn raw listing fields into clear, analytical signals.
- **Choosing encoding strategies based on cardinality:** With 67 brands versus a handful of screen matrix and operating system types, I learned to match the encoding method (`LabelEncoder`, top-K One-Hot Encoding, or frequency encoding) to each variable's structure instead of blindly one-hot encoding everything.
- **Inspecting skewness and scale before modeling:** Checking skewness and kurtosis across engineered ratios showed how extreme values (`reviews_card` skewness = `12.03`, `price_per_gb_ram` skewness = `50.05`) affect distributions and why scaling (`MinMaxScaler`) and quantile bucketing (`price_tier`) matter in preprocessing.
- **Aligning engineered features with team modeling and visuals:** Iterating on feature names and definitions with teammates working on visualization and regression/tree models ensured that every engineered variable was easy to interpret and directly usable downstream.
