"""
==========================================================================
Flipkart Gridlock Hackathon 2.0 — Competition Pipeline v3 (Optimized)
==========================================================================
Target: Predict "demand" (continuous [0,1])
Metric: max(0, 100 * R2(actual, predicted))
Baseline score: 87/100 -- Goal: 90+

Key improvements over v1 (87 score):
1. Day-48 demand lookup golden features (0.79 corr same geo+ts)
2. Hierarchical geohash fallback (100% coverage)
3. ~60 spatio-temporal memory aggregation features
4. Spatial KMeans cluster features
5. Demand ratio/deviation features
6. Proper missing value imputation before feature engineering
7. Optimized ensemble with grid search + Ridge stacking

Validation: 90th percentile temporal split within training data
(matching original approach that achieved 87)
==========================================================================
"""

import os, sys, time, warnings
warnings.filterwarnings("ignore")
# Force UTF-8 output on Windows
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor
import optuna
import pygeohash as gh
from sklearn.metrics import r2_score
from sklearn.linear_model import Ridge
from sklearn.cluster import KMeans
from sklearn.preprocessing import LabelEncoder
import joblib

optuna.logging.set_verbosity(optuna.logging.WARNING)
for folder in ["models", "outputs"]:
    os.makedirs(folder, exist_ok=True)

SEED = 42
np.random.seed(SEED)

# ── GPU checks ─────────────────────────────────────────────────────────
print("=" * 70)
print("CHECKING HARDWARE")
print("=" * 70)

xgb_use_gpu = False
try:
    _t = xgb.XGBRegressor(n_estimators=1, device="cuda")
    _t.fit(np.array([[0]]), np.array([0]))
    xgb_use_gpu = True
    print("[XGBoost] CUDA GPU enabled")
except Exception:
    print("[XGBoost] CPU mode")

cat_use_gpu = False
try:
    _t = CatBoostRegressor(iterations=1, task_type="GPU", verbose=0)
    _t.fit(np.array([[0]]), np.array([0]))
    cat_use_gpu = True
    print("[CatBoost] GPU enabled")
except Exception:
    print("[CatBoost] CPU mode")


# ======================================================================
# STEP 1 -- DATA LOADING
# ======================================================================
print("\n" + "=" * 70)
print("STEP 1: DATA LOADING")
print("=" * 70)

train = pd.read_csv("dataset/train.csv")
test = pd.read_csv("dataset/test.csv")
print(f"Train: {train.shape}, Test: {test.shape}")
print(f"Train days: {sorted(train['day'].unique())}, Test days: {sorted(test['day'].unique())}")

TARGET = "demand"


# ======================================================================
# STEP 2 -- FEATURE ENGINEERING
# ======================================================================
print("\n" + "=" * 70)
print("STEP 2: FEATURE ENGINEERING")
print("=" * 70)

# 2A: Parse timestamp
def parse_time(df):
    df = df.copy()
    parts = df["timestamp"].astype(str).str.split(":")
    df["hour"] = parts.apply(lambda x: int(x[0]))
    df["minute"] = parts.apply(lambda x: int(x[1]))
    df["ts_raw"] = df["timestamp"]
    return df

train = parse_time(train)
test = parse_time(test)

# 2B: Temporal features
def add_temporal_features(df):
    df = df.copy()
    df["time_slot"] = df["hour"] * 4 + df["minute"] // 15
    df["time_slot_30"] = df["hour"] * 2 + df["minute"] // 30
    df["is_night"] = (df["hour"] < 6).astype(np.int8)
    df["is_morning_rush"] = df["hour"].isin([7, 8, 9]).astype(np.int8)
    df["is_evening_rush"] = df["hour"].isin([17, 18, 19]).astype(np.int8)
    df["is_rush"] = (df["is_morning_rush"] | df["is_evening_rush"]).astype(np.int8)
    df["is_business_hour"] = df["hour"].between(9, 17).astype(np.int8)
    df["is_peak"] = df["hour"].isin([8, 9, 10, 11, 12, 13]).astype(np.int8)
    conditions = [
        df["hour"].between(0, 5), df["hour"].between(6, 10),
        df["hour"].between(11, 16), df["hour"].between(17, 20),
        df["hour"].between(21, 23),
    ]
    df["day_part"] = np.select(conditions, [0, 1, 2, 3, 4], default=2)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["minute_sin"] = np.sin(2 * np.pi * df["minute"] / 60)
    df["minute_cos"] = np.cos(2 * np.pi * df["minute"] / 60)
    df["time_slot_sin"] = np.sin(2 * np.pi * df["time_slot"] / 96)
    df["time_slot_cos"] = np.cos(2 * np.pi * df["time_slot"] / 96)
    return df

train = add_temporal_features(train)
test = add_temporal_features(test)
print("  [OK] Temporal features")

# 2C: Geohash features
def add_geohash_features(df):
    df = df.copy()
    lats, lons = [], []
    for g in df["geohash"]:
        lat, lon = gh.decode(g)
        lats.append(float(lat))
        lons.append(float(lon))
    df["lat"] = lats
    df["lon"] = lons
    df["geo3"] = df["geohash"].str[:3]
    df["geo4"] = df["geohash"].str[:4]
    df["geo5"] = df["geohash"].str[:5]
    df["lat_lon_product"] = df["lat"] * df["lon"]
    df["lat_plus_lon"] = df["lat"] + df["lon"]
    return df

train = add_geohash_features(train)
test = add_geohash_features(test)

lat_center = train["lat"].mean()
lon_center = train["lon"].mean()
for df in [train, test]:
    df["dist_from_center"] = np.sqrt((df["lat"] - lat_center)**2 + (df["lon"] - lon_center)**2)

# Spatial KMeans clusters
for n_clusters in [10, 25]:
    km = KMeans(n_clusters=n_clusters, random_state=SEED, n_init=5, max_iter=100)
    km.fit(train[["lat", "lon"]].drop_duplicates().values)
    col = f"spatial_cluster_{n_clusters}"
    train[col] = km.predict(train[["lat", "lon"]].values)
    test[col] = km.predict(test[["lat", "lon"]].values)
print("  [OK] Geohash + spatial clusters")

# 2D: Geohash frequency encoding
geo_freq = train["geohash"].value_counts(normalize=True).to_dict()
geo_count = train["geohash"].value_counts().to_dict()
for df in [train, test]:
    df["geo_freq"] = df["geohash"].map(geo_freq).fillna(0)
    df["geo_count"] = df["geohash"].map(geo_count).fillna(0)

for prefix_col in ["geo3", "geo4", "geo5"]:
    freq = train[prefix_col].value_counts(normalize=True).to_dict()
    for df in [train, test]:
        df[f"{prefix_col}_freq"] = df[prefix_col].map(freq).fillna(0)
print("  [OK] Geohash frequency")

# 2E: Missing value handling (do BEFORE demand lookups)
print("  Handling missing values...")
temp_geo_median = train.groupby("geohash")["Temperature"].median().to_dict()
global_temp_median = train["Temperature"].median()
for df in [train, test]:
    mask = df["Temperature"].isna()
    df.loc[mask, "Temperature"] = df.loc[mask, "geohash"].map(temp_geo_median)
    df["Temperature"] = df["Temperature"].fillna(global_temp_median)

weather_mode = train.groupby("geohash")["Weather"].apply(
    lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else "Sunny"
).to_dict()
for df in [train, test]:
    mask = df["Weather"].isna()
    df.loc[mask, "Weather"] = df.loc[mask, "geohash"].map(weather_mode)
    df["Weather"] = df["Weather"].fillna("Sunny")

road_mode = train.groupby("geohash")["RoadType"].apply(
    lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else "Residential"
).to_dict()
for df in [train, test]:
    mask = df["RoadType"].isna()
    df.loc[mask, "RoadType"] = df.loc[mask, "geohash"].map(road_mode)
    df["RoadType"] = df["RoadType"].fillna("Residential")
print("  [OK] Missing values handled")

# 2F: GOLDEN FEATURE -- Day-48 demand lookups
print("  Building Day-48 demand lookups...")
train_48 = train[train["day"] == 48].copy()
train_49 = train[train["day"] == 49].copy()

# Level 1: geohash + exact timestamp
d48_geo_ts = train_48.groupby(["geohash", "ts_raw"])["demand"].agg(["mean", "median", "std", "min", "max", "count"])
d48_geo_ts.columns = [f"d48_geo_ts_{c}" for c in d48_geo_ts.columns]
d48_geo_ts = d48_geo_ts.reset_index()

# Level 2: geohash + hour
d48_geo_hour = train_48.groupby(["geohash", "hour"])["demand"].agg(["mean", "median", "std", "min", "max", "count"])
d48_geo_hour.columns = [f"d48_geo_hour_{c}" for c in d48_geo_hour.columns]
d48_geo_hour = d48_geo_hour.reset_index()

# Level 3: geohash + time_slot
d48_geo_slot = train_48.groupby(["geohash", "time_slot"])["demand"].agg(["mean", "median", "std"])
d48_geo_slot.columns = [f"d48_geo_slot_{c}" for c in d48_geo_slot.columns]
d48_geo_slot = d48_geo_slot.reset_index()

# Level 4: geohash overall
d48_geo_mean = train_48.groupby("geohash")["demand"].agg(["mean", "median", "std", "min", "max"])
d48_geo_mean.columns = [f"d48_geo_{c}" for c in d48_geo_mean.columns]
d48_geo_mean = d48_geo_mean.reset_index()

# Level 5: geo5 + hour
d48_geo5_hour = train_48.groupby(["geo5", "hour"])["demand"].agg(["mean", "median"])
d48_geo5_hour.columns = [f"d48_geo5_hour_{c}" for c in d48_geo5_hour.columns]
d48_geo5_hour = d48_geo5_hour.reset_index()

# Level 6: geo4 + hour
d48_geo4_hour = train_48.groupby(["geo4", "hour"])["demand"].agg(["mean", "median"])
d48_geo4_hour.columns = [f"d48_geo4_hour_{c}" for c in d48_geo4_hour.columns]
d48_geo4_hour = d48_geo4_hour.reset_index()

# Level 7: global hour prior from Day 48
d48_hour_prior = train_48.groupby("hour")["demand"].agg(["mean", "median", "std"])
d48_hour_prior.columns = [f"d48_hour_{c}" for c in d48_hour_prior.columns]
d48_hour_prior = d48_hour_prior.reset_index()

def merge_d48_lookups(df):
    df = df.copy()
    df = df.merge(d48_geo_ts, on=["geohash", "ts_raw"], how="left")
    df = df.merge(d48_geo_hour, on=["geohash", "hour"], how="left")
    df = df.merge(d48_geo_slot, on=["geohash", "time_slot"], how="left")
    df = df.merge(d48_geo_mean, on=["geohash"], how="left")
    df = df.merge(d48_geo5_hour, on=["geo5", "hour"], how="left")
    df = df.merge(d48_geo4_hour, on=["geo4", "hour"], how="left")
    df = df.merge(d48_hour_prior, on=["hour"], how="left")
    # Hierarchical fallback
    df["d48_demand_best"] = (
        df["d48_geo_ts_mean"]
        .fillna(df["d48_geo_slot_mean"])
        .fillna(df["d48_geo_hour_mean"])
        .fillna(df["d48_geo_mean"])
        .fillna(df["d48_geo5_hour_mean"])
        .fillna(df["d48_geo4_hour_mean"])
        .fillna(df["d48_hour_mean"])
    )
    return df

# Day-49 early lookups (0:00-2:00 demand memory)
d49_geo_mean = train_49.groupby("geohash")["demand"].agg(["mean", "median", "std"])
d49_geo_mean.columns = [f"d49_geo_{c}" for c in d49_geo_mean.columns]
d49_geo_mean = d49_geo_mean.reset_index()

def merge_d49_lookups(df):
    df = df.copy()
    df = df.merge(d49_geo_mean, on=["geohash"], how="left")
    return df

train = merge_d48_lookups(train)
test = merge_d48_lookups(test)
train = merge_d49_lookups(train)
test = merge_d49_lookups(test)

print(f"  [OK] Day-48 golden features -- exact match: {test['d48_geo_ts_mean'].notna().mean():.1%}, "
      f"fallback coverage: {test['d48_demand_best'].notna().mean():.1%}")

# 2G: Spatio-temporal memory features (from ALL training data)
print("  Building spatio-temporal memory tables...")

# geohash x hour
geo_hour_agg = train.groupby(["geohash", "hour"])["demand"].agg(["mean", "median", "std", "min", "max", "count", "skew"])
geo_hour_agg.columns = [f"mem_geo_hour_{c}" for c in geo_hour_agg.columns]
geo_hour_agg = geo_hour_agg.reset_index()

# geohash x time_slot
geo_slot_agg = train.groupby(["geohash", "time_slot"])["demand"].agg(["mean", "median", "std", "count"])
geo_slot_agg.columns = [f"mem_geo_slot_{c}" for c in geo_slot_agg.columns]
geo_slot_agg = geo_slot_agg.reset_index()

# geohash x Weather
geo_weather_agg = train.groupby(["geohash", "Weather"])["demand"].agg(["mean", "median", "std"])
geo_weather_agg.columns = [f"mem_geo_weather_{c}" for c in geo_weather_agg.columns]
geo_weather_agg = geo_weather_agg.reset_index()

# geohash x is_rush
geo_rush_agg = train.groupby(["geohash", "is_rush"])["demand"].agg(["mean", "median"])
geo_rush_agg.columns = [f"mem_geo_rush_{c}" for c in geo_rush_agg.columns]
geo_rush_agg = geo_rush_agg.reset_index()

# RoadType x hour
road_hour_agg = train.groupby(["RoadType", "hour"])["demand"].agg(["mean", "median", "std"])
road_hour_agg.columns = [f"mem_road_hour_{c}" for c in road_hour_agg.columns]
road_hour_agg = road_hour_agg.reset_index()

# geohash x RoadType
geo_road_agg = train.groupby(["geohash", "RoadType"])["demand"].agg(["mean", "median"])
geo_road_agg.columns = [f"mem_geo_road_{c}" for c in geo_road_agg.columns]
geo_road_agg = geo_road_agg.reset_index()

# geohash x day_part
geo_daypart_agg = train.groupby(["geohash", "day_part"])["demand"].agg(["mean", "median", "std"])
geo_daypart_agg.columns = [f"mem_geo_daypart_{c}" for c in geo_daypart_agg.columns]
geo_daypart_agg = geo_daypart_agg.reset_index()

# Global hour/slot priors
hour_prior = train.groupby("hour")["demand"].agg(["mean", "median", "std", "count"])
hour_prior.columns = [f"hour_prior_{c}" for c in hour_prior.columns]
hour_prior = hour_prior.reset_index()

slot_prior = train.groupby("time_slot")["demand"].agg(["mean", "median", "std"])
slot_prior.columns = [f"slot_prior_{c}" for c in slot_prior.columns]
slot_prior = slot_prior.reset_index()

# geohash overall
geo_overall = train.groupby("geohash")["demand"].agg(["mean", "median", "std", "min", "max", "count", "skew"])
geo_overall.columns = [f"geo_overall_{c}" for c in geo_overall.columns]
geo_overall = geo_overall.reset_index()

# geo5 x hour / geo4 x hour
geo5_hour_agg = train.groupby(["geo5", "hour"])["demand"].agg(["mean", "std"])
geo5_hour_agg.columns = [f"mem_geo5_hour_{c}" for c in geo5_hour_agg.columns]
geo5_hour_agg = geo5_hour_agg.reset_index()

geo4_hour_agg = train.groupby(["geo4", "hour"])["demand"].agg(["mean", "std"])
geo4_hour_agg.columns = [f"mem_geo4_hour_{c}" for c in geo4_hour_agg.columns]
geo4_hour_agg = geo4_hour_agg.reset_index()

# Cluster x hour
cluster_hour_aggs = {}
for nc in [10, 25]:
    col = f"spatial_cluster_{nc}"
    agg = train.groupby([col, "hour"])["demand"].agg(["mean", "median"])
    agg.columns = [f"mem_clust{nc}_hour_{c}" for c in agg.columns]
    agg = agg.reset_index()
    cluster_hour_aggs[nc] = agg

def merge_memory_features(df):
    df = df.copy()
    df = df.merge(geo_hour_agg, on=["geohash", "hour"], how="left")
    df = df.merge(geo_slot_agg, on=["geohash", "time_slot"], how="left")
    df = df.merge(geo_weather_agg, on=["geohash", "Weather"], how="left")
    df = df.merge(geo_rush_agg, on=["geohash", "is_rush"], how="left")
    df = df.merge(road_hour_agg, on=["RoadType", "hour"], how="left")
    df = df.merge(geo_road_agg, on=["geohash", "RoadType"], how="left")
    df = df.merge(geo_daypart_agg, on=["geohash", "day_part"], how="left")
    df = df.merge(hour_prior, on=["hour"], how="left")
    df = df.merge(slot_prior, on=["time_slot"], how="left")
    df = df.merge(geo_overall, on=["geohash"], how="left")
    df = df.merge(geo5_hour_agg, on=["geo5", "hour"], how="left")
    df = df.merge(geo4_hour_agg, on=["geo4", "hour"], how="left")
    for nc in [10, 25]:
        col = f"spatial_cluster_{nc}"
        df = df.merge(cluster_hour_aggs[nc], on=[col, "hour"], how="left")
    return df

train = merge_memory_features(train)
test = merge_memory_features(test)
print("  [OK] Spatio-temporal memory features")

# 2H: Interaction features
def add_interaction_features(df):
    df = df.copy()
    lane_nums = df["NumberofLanes"].astype(str).str.extract(r"(\d+)").astype(float).fillna(1).squeeze()
    df["lane_num"] = lane_nums
    df["temp_x_hour"] = df["Temperature"] * df["hour"]
    df["temp_x_rush"] = df["Temperature"] * df["is_rush"]
    df["lanes_x_rush"] = lane_nums * df["is_rush"]
    df["lanes_x_peak"] = lane_nums * df["is_peak"]
    # Demand memory ratios
    df["d48_geo_ts_vs_hour"] = df["d48_geo_ts_mean"] / (df["d48_geo_hour_mean"] + 1e-8)
    df["d48_geo_hour_vs_overall"] = df["d48_geo_hour_mean"] / (df["d48_geo_mean"] + 1e-8)
    df["mem_geo_hour_vs_overall"] = df["mem_geo_hour_mean"] / (df["geo_overall_mean"] + 1e-8)
    df["d48_vs_mem_hour"] = df["d48_geo_hour_mean"] / (df["mem_geo_hour_mean"] + 1e-8)
    df["mem_slot_vs_hour"] = df["mem_geo_slot_mean"] / (df["mem_geo_hour_mean"] + 1e-8)
    # Deviation features
    df["d48_demand_dev"] = df["d48_geo_ts_mean"] - df["d48_geo_hour_mean"]
    df["mem_hour_dev"] = df["mem_geo_hour_mean"] - df["geo_overall_mean"]
    df["mem_slot_dev"] = df["mem_geo_slot_mean"] - df["mem_geo_hour_mean"]
    # Range/CV features
    df["d48_demand_range"] = df["d48_geo_hour_max"] - df["d48_geo_hour_min"]
    df["geo_demand_range"] = df["geo_overall_max"] - df["geo_overall_min"]
    df["d48_demand_cv"] = df["d48_geo_hour_std"] / (df["d48_geo_hour_mean"] + 1e-8)
    df["geo_demand_cv"] = df["geo_overall_std"] / (df["geo_overall_mean"] + 1e-8)
    return df

train = add_interaction_features(train)
test = add_interaction_features(test)
print("  [OK] Interaction features")


# ======================================================================
# STEP 3 -- ENCODING
# ======================================================================
print("\n" + "=" * 70)
print("STEP 3: ENCODING")
print("=" * 70)

cat_cols = ["RoadType", "Weather", "LargeVehicles", "Landmarks"]
label_encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    train[col] = le.fit_transform(train[col].astype(str))
    mapping = dict(zip(le.classes_, le.transform(le.classes_)))
    test[col] = test[col].astype(str).map(mapping).fillna(-1).astype(int)
    label_encoders[col] = le

geo_str_cols = ["geohash", "geo3", "geo4", "geo5"]
for col in geo_str_cols:
    le = LabelEncoder()
    all_vals = pd.concat([train[col], test[col]]).unique()
    le.fit(all_vals)
    train[col] = le.transform(train[col])
    test[col] = le.transform(test[col])

DROP_COLS = ["Index", "timestamp", "ts_raw", "day"]
FEATURE_COLS = [c for c in train.columns
                if c not in DROP_COLS + [TARGET] and train[c].dtype != "object"]

print(f"  Total features: {len(FEATURE_COLS)}")


# ======================================================================
# STEP 4 -- VALIDATION STRATEGY
# ======================================================================
print("\n" + "=" * 70)
print("STEP 4: VALIDATION STRATEGY")
print("=" * 70)

"""
Using 90th percentile temporal cutoff within training data.
This matches the original pipeline's validation approach (87 LB score).
Train: Day 48 timestamps 0:00 -> ~17:45 (roughly)
Val: Day 48 timestamps ~18:00 -> 23:45 + Day 49 0:00-2:00

This validation captures the model's ability to generalize to future
time slots within similar temporal patterns.
"""

# Build proper datetime for splitting
start_date = pd.to_datetime('2026-01-01')
train["_datetime"] = (start_date
    + pd.to_timedelta(train["day"] - 48, unit='D')
    + pd.to_timedelta(train["hour"], unit='h')
    + pd.to_timedelta(train["minute"], unit='m'))

cutoff = train["_datetime"].quantile(0.90)
tr_mask = train["_datetime"] <= cutoff
val_mask = train["_datetime"] > cutoff

X_train_fold = train.loc[tr_mask, FEATURE_COLS].copy()
y_train_fold = train.loc[tr_mask, TARGET].copy()
X_val_fold = train.loc[val_mask, FEATURE_COLS].copy()
y_val_fold = train.loc[val_mask, TARGET].copy()

X_full = train[FEATURE_COLS].copy()
y_full = train[TARGET].copy()
X_test = test[FEATURE_COLS].copy()

# Drop datetime column
train.drop("_datetime", axis=1, inplace=True)

# Fill NaN
for df in [X_train_fold, X_val_fold, X_full, X_test]:
    df.fillna(-999, inplace=True)

print(f"  Train fold: {X_train_fold.shape[0]:,} rows")
print(f"  Val fold:   {X_val_fold.shape[0]:,} rows")
print(f"  Full train: {X_full.shape[0]:,} rows")
print(f"  Test:       {X_test.shape[0]:,} rows")
print(f"  Demand mean -- train: {y_train_fold.mean():.4f}, val: {y_val_fold.mean():.4f}")


# ======================================================================
# STEP 5 -- BASELINE MODEL TRAINING
# ======================================================================
print("\n" + "=" * 70)
print("STEP 5: BASELINE MODEL TRAINING")
print("=" * 70)

# LightGBM
lgb_params = dict(
    objective="regression", metric="rmse", n_estimators=5000,
    learning_rate=0.02, num_leaves=127, max_depth=-1,
    min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
    reg_alpha=0.1, reg_lambda=1.0, n_jobs=-1, random_state=SEED, verbose=-1,
)
lgb_model = lgb.LGBMRegressor(**lgb_params)
lgb_model.fit(X_train_fold, y_train_fold,
    eval_set=[(X_val_fold, y_val_fold)],
    callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(500)])
lgb_val_preds = np.clip(lgb_model.predict(X_val_fold), 0, 1)
lgb_r2 = r2_score(y_val_fold, lgb_val_preds)
print(f"  LightGBM R2: {lgb_r2:.6f} | Score: {max(0, 100*lgb_r2):.2f}")

# XGBoost
xgb_params = dict(
    n_estimators=5000, learning_rate=0.02, max_depth=8,
    min_child_weight=20, subsample=0.8, colsample_bytree=0.8,
    reg_alpha=0.1, reg_lambda=1.0, n_jobs=-1, random_state=SEED,
    tree_method="hist", gamma=0.5,
)
if xgb_use_gpu:
    xgb_params["device"] = "cuda"
xgb_model = xgb.XGBRegressor(**xgb_params, early_stopping_rounds=100, eval_metric="rmse")
xgb_model.fit(X_train_fold, y_train_fold, eval_set=[(X_val_fold, y_val_fold)], verbose=500)
xgb_val_preds = np.clip(xgb_model.predict(X_val_fold), 0, 1)
xgb_r2 = r2_score(y_val_fold, xgb_val_preds)
print(f"  XGBoost R2:  {xgb_r2:.6f} | Score: {max(0, 100*xgb_r2):.2f}")

# CatBoost
cat_params = dict(
    iterations=5000, learning_rate=0.02, depth=8, l2_leaf_reg=3,
    subsample=0.8, random_seed=SEED, verbose=500,
    early_stopping_rounds=100, eval_metric="RMSE",
)
if cat_use_gpu:
    cat_params["task_type"] = "GPU"
cat_model = CatBoostRegressor(**cat_params)
cat_model.fit(X_train_fold, y_train_fold, eval_set=(X_val_fold, y_val_fold))
cat_val_preds = np.clip(cat_model.predict(X_val_fold), 0, 1)
cat_r2 = r2_score(y_val_fold, cat_val_preds)
print(f"  CatBoost R2: {cat_r2:.6f} | Score: {max(0, 100*cat_r2):.2f}")


# ======================================================================
# STEP 6 -- OPTUNA TUNING (PRACTICAL)
# ======================================================================
print("\n" + "=" * 70)
print("STEP 6: OPTUNA HYPERPARAMETER TUNING")
print("=" * 70)

N_TRIALS_LGB = 30
N_TRIALS_XGB = 30
N_TRIALS_CAT = 15

def lgb_objective(trial):
    params = dict(
        objective="regression", metric="rmse", n_estimators=3000,
        learning_rate=trial.suggest_float("learning_rate", 0.005, 0.05, log=True),
        num_leaves=trial.suggest_int("num_leaves", 63, 511),
        max_depth=trial.suggest_int("max_depth", 5, 12),
        min_child_samples=trial.suggest_int("min_child_samples", 5, 80),
        subsample=trial.suggest_float("subsample", 0.6, 0.95),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 0.95),
        reg_alpha=trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        min_split_gain=trial.suggest_float("min_split_gain", 0, 0.5),
        n_jobs=-1, random_state=SEED, verbose=-1,
    )
    m = lgb.LGBMRegressor(**params)
    m.fit(X_train_fold, y_train_fold, eval_set=[(X_val_fold, y_val_fold)],
          callbacks=[lgb.early_stopping(50, verbose=False)])
    return r2_score(y_val_fold, np.clip(m.predict(X_val_fold), 0, 1))

def xgb_objective(trial):
    params = dict(
        n_estimators=3000,
        learning_rate=trial.suggest_float("learning_rate", 0.005, 0.05, log=True),
        max_depth=trial.suggest_int("max_depth", 5, 12),
        min_child_weight=trial.suggest_int("min_child_weight", 1, 50),
        subsample=trial.suggest_float("subsample", 0.6, 0.95),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 0.95),
        reg_alpha=trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        gamma=trial.suggest_float("gamma", 0, 5),
        n_jobs=-1, random_state=SEED, tree_method="hist",
    )
    if xgb_use_gpu:
        params["device"] = "cuda"
    m = xgb.XGBRegressor(**params, early_stopping_rounds=50, eval_metric="rmse")
    m.fit(X_train_fold, y_train_fold, eval_set=[(X_val_fold, y_val_fold)], verbose=False)
    return r2_score(y_val_fold, np.clip(m.predict(X_val_fold), 0, 1))

def cat_objective(trial):
    params = dict(
        iterations=3000,
        learning_rate=trial.suggest_float("learning_rate", 0.005, 0.05, log=True),
        depth=trial.suggest_int("depth", 4, 10),
        l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 0.5, 10.0),
        subsample=trial.suggest_float("subsample", 0.6, 0.95),
        min_data_in_leaf=trial.suggest_int("min_data_in_leaf", 1, 50),
        random_seed=SEED, verbose=False, early_stopping_rounds=50,
    )
    m = CatBoostRegressor(**params)
    m.fit(X_train_fold, y_train_fold, eval_set=(X_val_fold, y_val_fold), verbose=False)
    return r2_score(y_val_fold, np.clip(m.predict(X_val_fold), 0, 1))

t0 = time.time()
print(f"  Tuning LightGBM ({N_TRIALS_LGB} trials)...")
lgb_study = optuna.create_study(direction="maximize")
lgb_study.optimize(lgb_objective, n_trials=N_TRIALS_LGB)
print(f"  Best LGB R2: {lgb_study.best_value:.6f} ({time.time()-t0:.0f}s)")

t0 = time.time()
print(f"  Tuning XGBoost ({N_TRIALS_XGB} trials)...")
xgb_study = optuna.create_study(direction="maximize")
xgb_study.optimize(xgb_objective, n_trials=N_TRIALS_XGB)
print(f"  Best XGB R2: {xgb_study.best_value:.6f} ({time.time()-t0:.0f}s)")

t0 = time.time()
print(f"  Tuning CatBoost ({N_TRIALS_CAT} trials)...")
cat_study = optuna.create_study(direction="maximize")
cat_study.optimize(cat_objective, n_trials=N_TRIALS_CAT)
print(f"  Best CAT R2: {cat_study.best_value:.6f} ({time.time()-t0:.0f}s)")


# ======================================================================
# STEP 7 -- ENSEMBLE
# ======================================================================
print("\n" + "=" * 70)
print("STEP 7: ENSEMBLE OPTIMIZATION")
print("=" * 70)

# Retrain tuned models on train fold
best_lgb_v = lgb.LGBMRegressor(
    **lgb_study.best_params, objective="regression", n_estimators=5000,
    n_jobs=-1, random_state=SEED, verbose=-1)
best_lgb_v.fit(X_train_fold, y_train_fold, eval_set=[(X_val_fold, y_val_fold)],
    callbacks=[lgb.early_stopping(100, verbose=False)])

xgb_v_params = {**xgb_study.best_params, "n_estimators": 5000, "n_jobs": -1,
    "random_state": SEED, "tree_method": "hist", "early_stopping_rounds": 100, "eval_metric": "rmse"}
if xgb_use_gpu:
    xgb_v_params["device"] = "cuda"
best_xgb_v = xgb.XGBRegressor(**xgb_v_params)
best_xgb_v.fit(X_train_fold, y_train_fold, eval_set=[(X_val_fold, y_val_fold)], verbose=False)

best_cat_v = CatBoostRegressor(
    **cat_study.best_params, iterations=5000, random_seed=SEED,
    verbose=False, early_stopping_rounds=100)
best_cat_v.fit(X_train_fold, y_train_fold, eval_set=(X_val_fold, y_val_fold))

lgb_val = np.clip(best_lgb_v.predict(X_val_fold), 0, 1)
xgb_val = np.clip(best_xgb_v.predict(X_val_fold), 0, 1)
cat_val = np.clip(best_cat_v.predict(X_val_fold), 0, 1)

print(f"  Tuned LGB Val R2: {r2_score(y_val_fold, lgb_val):.6f}")
print(f"  Tuned XGB Val R2: {r2_score(y_val_fold, xgb_val):.6f}")
print(f"  Tuned CAT Val R2: {r2_score(y_val_fold, cat_val):.6f}")

# Grid search blend weights
best_r2, best_w = -999, (0.4, 0.3, 0.3)
for w1 in np.arange(0.0, 1.01, 0.02):
    for w2 in np.arange(0.0, 1.01 - w1, 0.02):
        w3 = round(1.0 - w1 - w2, 4)
        if w3 < 0: continue
        blend = w1 * lgb_val + w2 * xgb_val + w3 * cat_val
        r2 = r2_score(y_val_fold, blend)
        if r2 > best_r2:
            best_r2 = r2
            best_w = (w1, w2, w3)

print(f"  Best blend: LGB={best_w[0]:.2f}, XGB={best_w[1]:.2f}, CAT={best_w[2]:.2f}")
print(f"  Best blend R2: {best_r2:.6f} | Score: {max(0, 100*best_r2):.2f}")

# Ridge stacking
stack_X = np.column_stack([lgb_val, xgb_val, cat_val])
ridge = Ridge(alpha=1.0)
ridge.fit(stack_X, y_val_fold)
ridge_preds = np.clip(ridge.predict(stack_X), 0, 1)
ridge_r2 = r2_score(y_val_fold, ridge_preds)
print(f"  Ridge stacking R2: {ridge_r2:.6f}")
USE_RIDGE = ridge_r2 > best_r2
print(f"  Using: {'Ridge' if USE_RIDGE else 'Weighted blend'}")


# ======================================================================
# STEP 8 -- FINAL TRAINING ON FULL DATA
# ======================================================================
print("\n" + "=" * 70)
print("STEP 8: FINAL TRAINING ON FULL DATA")
print("=" * 70)

lgb_best_iter = getattr(best_lgb_v, 'best_iteration_', 3000)
xgb_best_iter = getattr(best_xgb_v, 'best_iteration', 3000)
cat_best_iter = getattr(best_cat_v, 'best_iteration_', 3000)

lgb_final_iter = int(lgb_best_iter * 1.1)
xgb_final_iter = int(xgb_best_iter * 1.1)
cat_final_iter = int(cat_best_iter * 1.1)

print(f"  LGB: {lgb_best_iter} -> {lgb_final_iter}")
print(f"  XGB: {xgb_best_iter} -> {xgb_final_iter}")
print(f"  CAT: {cat_best_iter} -> {cat_final_iter}")

final_lgb = lgb.LGBMRegressor(
    **lgb_study.best_params, objective="regression", n_estimators=lgb_final_iter,
    n_jobs=-1, random_state=SEED, verbose=-1)
final_lgb.fit(X_full, y_full)
joblib.dump(final_lgb, "models/final_lgb.pkl")

final_xgb_params = {**xgb_study.best_params, "n_estimators": xgb_final_iter,
    "n_jobs": -1, "random_state": SEED, "tree_method": "hist"}
if xgb_use_gpu:
    final_xgb_params["device"] = "cuda"
final_xgb = xgb.XGBRegressor(**final_xgb_params)
final_xgb.fit(X_full, y_full)
joblib.dump(final_xgb, "models/final_xgb.pkl")

final_cat = CatBoostRegressor(
    **cat_study.best_params, iterations=cat_final_iter,
    random_seed=SEED, verbose=False)
final_cat.fit(X_full, y_full)
joblib.dump(final_cat, "models/final_cat.pkl")
print("  [OK] All final models trained")


# ======================================================================
# STEP 9 -- PREDICTIONS
# ======================================================================
print("\n" + "=" * 70)
print("STEP 9: GENERATE PREDICTIONS")
print("=" * 70)

lgb_test_preds = np.clip(final_lgb.predict(X_test), 0, 1)
xgb_test_preds = np.clip(final_xgb.predict(X_test), 0, 1)
cat_test_preds = np.clip(final_cat.predict(X_test), 0, 1)

if USE_RIDGE:
    test_stack = np.column_stack([lgb_test_preds, xgb_test_preds, cat_test_preds])
    final_preds = np.clip(ridge.predict(test_stack), 0, 1)
    method = "Ridge Stacking"
else:
    w1, w2, w3 = best_w
    final_preds = np.clip(w1*lgb_test_preds + w2*xgb_test_preds + w3*cat_test_preds, 0, 1)
    method = f"Blend ({w1:.2f}/{w2:.2f}/{w3:.2f})"

print(f"  Method: {method}")
print(f"  Preds -- min: {final_preds.min():.6f}, max: {final_preds.max():.6f}, mean: {final_preds.mean():.6f}")


# ======================================================================
# STEP 10 -- FEATURE IMPORTANCE
# ======================================================================
print("\n" + "=" * 70)
print("STEP 10: TOP-30 FEATURES (LightGBM)")
print("=" * 70)

importance = pd.DataFrame({
    "feature": FEATURE_COLS,
    "importance": final_lgb.feature_importances_,
}).sort_values("importance", ascending=False)
print(importance.head(30).to_string(index=False))


# ======================================================================
# STEP 11 -- SUBMISSION
# ======================================================================
print("\n" + "=" * 70)
print("STEP 11: SUBMISSION")
print("=" * 70)

test_raw = pd.read_csv("dataset/test.csv")
submission = pd.DataFrame({
    "Index": test_raw["Index"].values,
    "demand": final_preds,
})

assert submission.shape == (41778, 2), f"Shape: {submission.shape}"
assert not submission.isnull().any().any(), "Nulls!"
assert (submission["demand"] >= 0).all() and (submission["demand"] <= 1).all(), "Range!"

submission.to_csv("outputs/submission.csv", index=False)
print(f"  [OK] outputs/submission.csv saved ({submission.shape})")
print(submission.head(10))

print("\n" + "=" * 70)
print("FINAL SUMMARY")
print("=" * 70)
print(f"  Baseline LGB R2:  {lgb_r2:.6f} | Score: {max(0, 100*lgb_r2):.2f}")
print(f"  Tuned LGB R2:     {lgb_study.best_value:.6f}")
print(f"  Tuned XGB R2:     {xgb_study.best_value:.6f}")
print(f"  Tuned CAT R2:     {cat_study.best_value:.6f}")
print(f"  Best ensemble R2: {best_r2:.6f} | Score: {max(0, 100*best_r2):.2f}")
if USE_RIDGE:
    print(f"  Ridge R2:         {ridge_r2:.6f}")
print(f"  Ensemble method:  {method}")
print(f"  Total features:   {len(FEATURE_COLS)}")
print("=" * 70)
