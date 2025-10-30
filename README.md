# BombayHousingPrice
A machine learning project predicting Mumbai house prices using features like locality, area, and BHK. Includes data preprocessing, EDA, model training (XGBoost/LightGBM), and evaluation for accurate, real-world property value estimation.

import pandas as pd
import numpy as np
import matplotlib as plt
import seaborn as sns

df = pd.read_csv("housing_price_mumbai.csv")
df.head()

df.shape()
df.tail()

print(df.columns.tolist())
df['listing_date'] = pd.to_datetime(df['listing_date'], errors = 'coerce')
# 1) Ensure df is the actual DataFrame (avoid modifying a slice/view)
df = df.copy()

# 2) Clean column names
df.columns = df.columns.str.strip()

# 3) Convert to numeric (coerce errors to NaN)
df['floor'] = pd.to_numeric(df['floor'], errors='coerce')
df['total_floors'] = pd.to_numeric(df['total_floors'], errors='coerce')

# 4) Fill NaNs by assignment (avoid using .fillna(..., inplace=True) on a column view)
df['floor'] = df['floor'].fillna(0)
df['total_floors'] = df['total_floors'].fillna(df['total_floors'].median())

# 5) Now safe to compare
invalid_floors = df[df['floor'] > df['total_floors']]
print("Rows where floor > total_floors:", len(invalid_floors))
df.dtypes

df.info(memory_usage ='deep')

df[['locality','property_type','furnishing']].nunique

missing_count = df.isna().sum
missing_percentage = (df.isna().sum() / len(df)) * 100
missing_summary = pd.DataFrame({'Missing Count': missing_count , 'Missing Percentage': missing_percentage})
print(missing_summary)

heatmap = sns.heatmap(df.isna(), cbar = False, cmap = 'Reds')

duplicates = df.duplicated().sum()
if duplicates > 0:
    df.drop_duplicates(inplace=True)
    print("Duplicates Value removed")
else:
    print("There are no duplicates in the data set. Data set is good to go")

duplicates = df.duplicated().sum()  
if duplicates > 0:
    df.drop_duplicates(inplace=True)
    print("Duplicates Value removed")
else:
    print("There are no duplicates in the data set. Data set is good to go")

    df.describe

    avg_price = df.groupby('locality')['price_per_sqft'].mean().sort_values(ascending = False).head(10)
avg_transaction = df.groupby('transaction_type')['price_per_sqft'].mean().sort_values(ascending = False).head(10)
print(avg_price, avg_transaction)

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

top_localities = df.groupby("locality")["price_per_sqft"].mean().sort_values(ascending = False).head(8)
print("Top 8 localitites in Bombay are", top_localities)

df_top = df[df["locality"].isin(top_localities)].copy()
print("Filtered rows:", df_top.shape[0])
df_top.head()

# 1) Define correct feature names
features = ["area_sqft","bedrooms","building_age_years","floor","property_type","furnishing"]
target = "price_per_sqft"

# 2) Remove rows missing the target
df_model = df.dropna(subset=[target]).copy()

# 3) Fill numeric missing values with median
for col in ["area_sqft","bedrooms","building_age_years","floor"]:
    df_model[col] = pd.to_numeric(df_model[col], errors="coerce")
    df_model[col] = df_model[col].fillna(df_model[col].median())

# 4) Fill categorical values with mode
for col in ["property_type","furnishing"]:
    if col in df_model.columns:
        df_model[col] = df_model[col].fillna(df_model[col].mode()[0])

# 5) Select X and y
X = df_model[features].copy()
y = df_model[target].astype(float).copy()

# 6) Create train/test split (80/20)
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Train / Test sizes:", X_train.shape, X_test.shape)

#processing pipeline
numeric_features = ["area_sqft", "bedrooms", "building_age_years","floor"]
categorical_features = ["property_type", "furnishing"]
preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numeric_features), ("Cat", OneHotEncoder(handle_unknown = "ignore", sparse_output = False), categorical_features)]) 

  pipe = Pipeline([
    ("pre", preprocessor),   # step 1: preprocessing (ColumnTransformer)
    ("model", RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))  # step 2: model
])

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import sklearn

# -------- 0) Load data --------
DATA_PATH = "housing_price_mumbai.csv"  # change if needed
df = pd.read_csv(DATA_PATH)

print("Loaded:", df.shape)
print("Columns:", df.columns.tolist()[:25], "...")

# -------- 1) Sanitise column names & common typos --------
df.columns = df.columns.str.strip()

# Map common variants -> canonical
col_rename = {
    "floors": "floor",
    "Floor": "floor",
    "Floors": "floor",
    # add more if you encounter them
}
df = df.rename(columns=col_rename)

# -------- 2) Define features/target (adjust if your columns differ) --------
required = [
    "area_sqft",
    "bedrooms",
    "building_age_years",
    "floor",
    "property_type",
    "furnishing",
    "price_per_sqft",     # target
]
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}\n"
                     f"Available columns: {df.columns.tolist()}")

features_num = ["area_sqft","bedrooms","building_age_years","floor"]
features_cat = ["property_type","furnishing"]
target = "price_per_sqft"

# -------- 3) Basic cleaning (robust, minimal) --------
# Ensure numerics are numeric
for c in features_num + [target]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

# Drop rows with missing target; impute features
df = df.dropna(subset=[target]).copy()

for c in features_num:
    if df[c].isna().any():
        df[c] = df[c].fillna(df[c].median())

for c in features_cat:
    if df[c].isna().any():
        df[c] = df[c].fillna(df[c].mode()[0])

# -------- 4) Build X, y and split --------
X = df[features_num + features_cat].copy()
y = df[target].astype(float).copy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print("Train/Test sizes:", X_train.shape, X_test.shape)

# -------- 5) Build preprocessor safely across sklearn versions --------
ohe_kwargs = {"handle_unknown": "ignore"}
# scikit-learn >=1.2 uses 'sparse_output'; older uses 'sparse'
skver = tuple(int(x) for x in sklearn.__version__.split(".")[:2])
if skver >= (1, 2):
    ohe_kwargs["sparse_output"] = False
else:
    ohe_kwargs["sparse"] = False

pre = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), features_num),
        ("cat", OneHotEncoder(**ohe_kwargs), features_cat),
    ],
    remainder="drop",
)

# -------- 6) Build & train pipeline --------
pipe = Pipeline([
    ("pre", pre),
    ("model", RandomForestRegressor(
        n_estimators=200,  # a bit stronger than 100
        random_state=42,
        n_jobs=-1
    ))
])

pipe.fit(X_train, y_train)
print("✅ Model trained successfully.")

# -------- 7) Predict & evaluate (version-proof RMSE) --------
y_pred = pipe.predict(X_test)
mse  = mean_squared_error(y_test, y_pred)         # no 'squared' kwarg
rmse = float(np.sqrt(mse))
r2   = float(r2_score(y_test, y_pred))

print(f"RMSE: {rmse:.3f}")
print(f"R²  : {r2:.3f}")

# -------- 8) Show few predictions vs truth --------
preview = pd.DataFrame({
    "y_true": y_test.reset_index(drop=True),
    "y_pred": y_pred
})
print("\nSample predictions:")
print(preview.head(10))

# -------- 9) Feature importances with proper names --------
# Extract feature names from the preprocessor
try:
    prefit = pipe.named_steps["pre"]
    # get_feature_names_out is available in sklearn >=1.0
    try:
        feat_names = prefit.get_feature_names_out()
    except Exception:
        # Fallback: build names manually
        num_names = features_num
        ohe = prefit.named_transformers_["cat"]
        cat_names = ohe.get_feature_names_out(features_cat).tolist()
        feat_names = np.array(num_names + cat_names)
# Load Data
df = pd.read_csv("housing_price_mumbai.csv")
df.columns = df.columns.str.strip()

# Fix common typos if present
df = df.rename(columns={"floors": "floor"})

# Define Features + New Target
features_num = ["area_sqft", "bedrooms", "building_age_years", "floor"]
features_cat = ["property_type", "furnishing"]
target = "price_value"

# Check required columns
missing_cols = [c for c in features_num + features_cat + [target] if c not in df.columns]
if missing_cols:
    raise ValueError(f"Missing required columns: {missing_cols}")

#  Clean Data
for col in features_num + [target]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Drop rows missing target
df = df.dropna(subset=[target]).copy()

# Fill missing numeric & categorical data
for col in features_num:
    df[col] = df[col].fillna(df[col].median())
for col in features_cat:
    df[col] = df[col].fillna(df[col].mode()[0])

# Log-transform target to stabilize variance 
df["log_price"] = np.log1p(df[target])

# Split Data
X = df[features_num + features_cat].copy()
y = df["log_price"].copy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Train/Test shapes:", X_train.shape, X_test.shape)

# Preprocessor (safe for any sklearn version)
ohe_kwargs = {"handle_unknown": "ignore"}
ver = tuple(int(x) for x in sklearn.__version__.split(".")[:2])
if ver >= (1,2):
    ohe_kwargs["sparse_output"] = False
else:
    ohe_kwargs["sparse"] = False

pre = ColumnTransformer([
    ("num", StandardScaler(), features_num),
    ("cat", OneHotEncoder(**ohe_kwargs), features_cat),
])

# Pipeline
pipe = Pipeline([
    ("pre", pre),
    ("model", RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    ))
])

pipe.fit(X_train, y_train)
print("Model Trained Successfully")

# Predict & Evaluate (convert log-price back)
y_pred_log = pipe.predict(X_test)
y_pred = np.expm1(y_pred_log)   # inverse log transform
y_true = np.expm1(y_test)

# Compute metrics
mse = mean_squared_error(y_true, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_true, y_pred)

print(f"\n📌 Final Performance Metrics:")
print(f"RMSE (₹): {rmse:,.2f}")
print(f"R² Score: {r2:.3f}")

# Sample Predictions
results = pd.DataFrame({"Actual Price (₹)": y_true, "Predicted Price (₹)": y_pred})
print("\nSample Predictions:")
print(results.head(10))
    importances = pipe.named_steps["model"].feature_importances_
    fi = pd.Series(importances, index=feat_names).sort_values(ascending=False)
    print("\nTop feature importances:")
    print(fi.head(12))
except Exception as e:
    print("\n(Feature importance extraction skipped)", str(e))
