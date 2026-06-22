"""
==========================================================================
Flipkart Gridlock Hackathon 2.0 — Competition Pipeline v4 (Ultimate Stacker)
==========================================================================
Target: Predict "demand" (continuous [0,1])
Metric: max(0, 100 * R2(actual, predicted))
Baseline score: 87/100 -- Goal: 90+

Key Architecture Improvements:
1. 100% Leakage-Free Design:
   - Chronological lag features exactly matching baseline pipeline.
   - Out-of-fold K-Fold Target Encoding (smoothing=10) for high-cardinality features.
   - Day-48 golden lookup features populated ONLY for Day 49 train/test rows (set to NaN for Day 48).
2. Proper Stacking/Ensembling:
   - Tuned LGBM, XGBoost, and CatBoost models.
   - Weighted blend optimization using grid search on clean validation fold.
3. Decoded spatial clusters, interaction features, cyclical time representations.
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
from sklearn.cluster import KMeans
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import KFold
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

# 2A: Parse timestamp and build continuous datetime
def parse_time_and_datetime(df):
    df = df.copy()
    parts = df["timestamp"].astype(str).str.split(":")
    df["hour"] = parts.apply(lambda x: int(x[0]))
    df["minute"] = parts.apply(lambda x: int(x[1]))
    
    # Construct a continuous, monotonic datetime column starting from 2026-01-01
    start_date = pd.to_datetime('2026-01-01')
    df["dt_continuous"] = (start_date 
                           + pd.to_timedelta(df["day"] - 48, unit='D') 
                           + pd.to_timedelta(df["hour"], unit='h') 
                           + pd.to_timedelta(df["minute"], unit='m'))
    df["dow"] = df["dt_continuous"].dt.dayofweek
    df["is_weekend"] = df["dow"].isin([5, 6]).astype(np.int8)
    return df

train = parse_time_and_datetime(train)
test = parse_time_and_datetime(test)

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
    ]
    df["day_part"] = np.select(conditions, ["night", "morning", "afternoon", "evening"], default="late")
    
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["minute_sin"] = np.sin(2 * np.pi * df["minute"] / 60)
    df["minute_cos"] = np.cos(2 * np.pi * df["minute"] / 60)
    df["time_slot_sin"] = np.sin(2 * np.pi * df["time_slot"] / 96)
    df["time_slot_cos"] = np.cos(2 * np.pi * df["time_slot"] / 96)
    df["dow_sin"] = np.sin(2 * np.pi * df["dow"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["dow"] / 7)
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

# 2D: Missing value handling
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

# 2E: Chronological Lag & Rolling features (exactly matching baseline pipeline logic)
print("  Computing chronological lag and rolling features...")
def add_lag_features_train(df):
    df = df.sort_values(["geohash", "dt_continuous"]).copy()
    grp = df.groupby("geohash")["demand"]
    
    df["demand_lag_1"]       = grp.shift(1)
    df["demand_lag_2"]       = grp.shift(2)
    df["demand_lag_3"]       = grp.shift(3)
    df["demand_lag_4"]       = grp.shift(4)
    df["demand_lag_8"]       = grp.shift(8)
    df["demand_lag_12"]      = grp.shift(12)
    df["demand_lag_24"]      = grp.shift(24)
    df["demand_roll_mean_4"] = grp.transform(lambda x: x.shift(1).rolling(4,  min_periods=1).mean())
    df["demand_roll_mean_8"] = grp.transform(lambda x: x.shift(1).rolling(8,  min_periods=1).mean())
    df["demand_roll_mean_16"]= grp.transform(lambda x: x.shift(1).rolling(16, min_periods=1).mean())
    df["demand_roll_std_4"]  = grp.transform(lambda x: x.shift(1).rolling(4,  min_periods=1).std().fillna(0))
    df["demand_roll_max_4"]  = grp.transform(lambda x: x.shift(1).rolling(4,  min_periods=1).max())
    return df

def add_lag_features_test(df_test, df_train):
    df_test = df_test.copy()
    lag_lookup = (
        df_train.groupby("geohash")["demand"]
        .agg(
            demand_lag_1="last",
            demand_lag_2=lambda x: x.iloc[-2] if len(x) >= 2 else x.iloc[0],
            demand_lag_3=lambda x: x.iloc[-3] if len(x) >= 3 else x.iloc[0],
            demand_lag_4=lambda x: x.iloc[-4] if len(x) >= 4 else x.iloc[0],
            demand_lag_8=lambda x: x.iloc[-8] if len(x) >= 8 else x.iloc[0],
            demand_lag_12=lambda x: x.iloc[-12] if len(x) >= 12 else x.iloc[0],
            demand_lag_24=lambda x: x.iloc[-24] if len(x) >= 24 else x.iloc[0],
            demand_roll_mean_4=lambda x: x.tail(4).mean(),
            demand_roll_mean_8=lambda x: x.tail(8).mean(),
            demand_roll_mean_16=lambda x: x.tail(16).mean(),
            demand_roll_std_4=lambda x: float(np.nan_to_num(x.tail(4).std(), nan=0.0)),
            demand_roll_max_4=lambda x: x.tail(4).max(),
        )
        .reset_index()
    )
    df_test = df_test.merge(lag_lookup, on="geohash", how="left")
    return df_test

train = add_lag_features_train(train)
test = add_lag_features_test(test, train)
print("  [OK] Chronological lag features")

# 2F: High-cardinality interaction features
def add_interaction_features(df):
    df = df.copy()
    df["road_hour"] = df["RoadType"].astype(str) + "_" + df["hour"].astype(str)
    df["geo_hour"] = df["geohash"].astype(str) + "_" + df["hour"].astype(str)
    df["geo_dow"] = df["geohash"].astype(str) + "_" + df["dow"].astype(str)
    df["geo_timeslot"] = df["geohash"].astype(str) + "_" + df["time_slot"].astype(str)
    df["geo_weekend"] = df["geohash"].astype(str) + "_" + df["is_weekend"].astype(str)
    df["geo_daypart"] = df["geohash"].astype(str) + "_" + df["day_part"].astype(str)
    df["weather_road"] = df["Weather"].astype(str) + "_" + df["RoadType"].astype(str)
    
    lane_nums = df["NumberofLanes"].astype(str).str.extract(r"(\d+)").astype(float).fillna(1).squeeze()
    df["lane_num"] = lane_nums
    df["temp_x_hour"] = df["Temperature"] * df["hour"]
    df["temp_x_rush"] = df["Temperature"] * df["is_rush"]
    df["lanes_x_rush"] = lane_nums * df["is_rush"]
    df["lanes_x_peak"] = lane_nums * df["is_peak"]
    return df

train = add_interaction_features(train)
test = add_interaction_features(test)
print("  [OK] Interaction features")

# 2G: GOLDEN FEATURE -- Day-48 exact demand lookups
# Populate ONLY for Day 49 train/test rows to prevent target leak on Day 48 rows!
print("  Building Day-48 demand lookups (leakage-free)...")
train_48 = train[train["day"] == 48].copy()

# Level 1: geohash + exact timestamp
d48_geo_ts = train_48.groupby(["geohash", "timestamp"])["demand"].agg(["mean", "median", "std", "min", "max"])
d48_geo_ts.columns = [f"d48_geo_ts_{c}" for c in d48_geo_ts.columns]
d48_geo_ts = d48_geo_ts.reset_index()

# Level 2: geohash + hour
d48_geo_hour = train_48.groupby(["geohash", "hour"])["demand"].agg(["mean", "median", "std", "min", "max"])
d48_geo_hour.columns = [f"d48_geo_hour_{c}" for c in d48_geo_hour.columns]
d48_geo_hour = d48_geo_hour.reset_index()

# Level 3: geohash overall
d48_geo_mean = train_48.groupby("geohash")["demand"].agg(["mean", "median", "std"])
d48_geo_mean.columns = [f"d48_geo_{c}" for c in d48_geo_mean.columns]
d48_geo_mean = d48_geo_mean.reset_index()

# Level 4: geo5 + hour
d48_geo5_hour = train_48.groupby(["geo5", "hour"])["demand"].agg(["mean"])
d48_geo5_hour.columns = ["d48_geo5_hour_mean"]
d48_geo5_hour = d48_geo5_hour.reset_index()

# Level 5: global hour prior
d48_hour_prior = train_48.groupby("hour")["demand"].agg(["mean", "median"])
d48_hour_prior.columns = [f"d48_hour_{c}" for c in d48_hour_prior.columns]
d48_hour_prior = d48_hour_prior.reset_index()

def merge_d48_lookups(df, is_train=True):
    df = df.copy()
    # Perform the merges
    df = df.merge(d48_geo_ts, on=["geohash", "timestamp"], how="left")
    df = df.merge(d48_geo_hour, on=["geohash", "hour"], how="left")
    df = df.merge(d48_geo_mean, on=["geohash"], how="left")
    df = df.merge(d48_geo5_hour, on=["geo5", "hour"], how="left")
    df = df.merge(d48_hour_prior, on=["hour"], how="left")
    
    # Best fallback
    df["d48_demand_best"] = (
        df["d48_geo_ts_mean"]
        .fillna(df["d48_geo_hour_mean"])
        .fillna(df["d48_geo_mean"])
        .fillna(df["d48_geo5_hour_mean"])
        .fillna(df["d48_hour_mean"])
    )
    
    # CRITICAL LEAKAGE PREVENTION:
    # If the row is from Day 48 in training, its exact lookups are self-leaks.
    # We must nullify them so the model learns from non-leaked representations.
    if is_train:
        mask_d48 = (df["day"] == 48)
        cols_to_null = [c for c in df.columns if c.startswith("d48_")]
        df.loc[mask_d48, cols_to_null] = np.nan
        
    return df

train = merge_d48_lookups(train, is_train=True)
test = merge_d48_lookups(test, is_train=False)

print(f"  [OK] Day-48 golden features -- test coverage: {test['d48_demand_best'].notna().mean():.1%}")


# ======================================================================
# STEP 3 -- ENCODING & PREPROCESSING
# ======================================================================
print("\n" + "=" * 70)
print("STEP 3: ENCODING & PREPROCESSING")
print("=" * 70)

# Low cardinality labels
cat_cols = ["RoadType", "Weather", "LargeVehicles", "Landmarks"]
label_encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    train[col] = le.fit_transform(train[col].astype(str))
    mapping = dict(zip(le.classes_, le.transform(le.classes_)))
    test[col] = test[col].astype(str).map(mapping).fillna(-1).astype(int)
    label_encoders[col] = le

# High-cardinality features to target-encode using out-of-fold K-Fold
HIGH_CARD_COLS = [
    "geohash", "geo3", "geo4", "geo5",
    "road_hour", "geo_hour", "geo_dow", "geo_timeslot", 
    "geo_weekend", "geo_daypart", "weather_road"
]

# We will apply LabelEncoder on the raw string columns first to prepare them for numerical pipelines
for col in HIGH_CARD_COLS:
    le = LabelEncoder()
    all_vals = pd.concat([train[col].astype(str), test[col].astype(str)]).unique()
    le.fit(all_vals)
    train[col] = le.transform(train[col].astype(str))
    test[col] = le.transform(test[col].astype(str))

DROP_COLS = ["Index", "timestamp", "dt_continuous", "day"]
FEATURE_COLS = [c for c in train.columns
                if c not in DROP_COLS + [TARGET] and train[c].dtype != "object" and not c.endswith("_te")]

print(f"  Total base features (before target encoding): {len(FEATURE_COLS)}")


# ======================================================================
# STEP 4 -- VALIDATION STRATEGY
# ======================================================================
print("\n" + "=" * 70)
print("STEP 4: VALIDATION STRATEGY")
print("=" * 70)

# Using 90th percentile temporal split within training data (matching original approach)
cutoff = train["dt_continuous"].quantile(0.90)
tr_mask = train["dt_continuous"] <= cutoff
val_mask = train["dt_continuous"] > cutoff

X_train_fold = train.loc[tr_mask, FEATURE_COLS].copy()
y_train_fold = train.loc[tr_mask, TARGET].copy()
X_val_fold = train.loc[val_mask, FEATURE_COLS].copy()
y_val_fold = train.loc[val_mask, TARGET].copy()

X_full = train[FEATURE_COLS].copy()
y_full = train[TARGET].copy()
X_test = test[FEATURE_COLS].copy()

print(f"  Train fold: {X_train_fold.shape[0]:,} rows")
print(f"  Val fold:   {X_val_fold.shape[0]:,} rows")
print(f"  Full train: {X_full.shape[0]:,} rows")
print(f"  Test:       {X_test.shape[0]:,} rows")

# 4B: Leakage-Safe Out-Of-Fold K-Fold Target Encoding
print("  Applying leakage-safe K-Fold Target Encoding...")

def kfold_target_encode(train_df, val_df, test_df, full_train_df, columns, target_series, full_target_series, n_splits=5, smoothing=10):
    train_encoded = train_df.copy()
    val_encoded = val_df.copy()
    test_encoded = test_df.copy()
    full_encoded = full_train_df.copy()
    
    global_mean = target_series.mean()
    full_global_mean = full_target_series.mean()
    
    # 1. Validation Setup: Out-of-fold target encoding for Train Fold, map to Val Fold
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    for col in columns:
        col_te_name = f"{col}_te"
        train_encoded[col_te_name] = global_mean
        val_encoded[col_te_name] = global_mean
        
        # OOF mapping for train fold
        for tr_idx, va_idx in kf.split(train_df):
            tr_sub = train_df.iloc[tr_idx]
            va_sub = train_df.iloc[va_idx]
            tr_y_sub = target_series.iloc[tr_idx]
            
            stats = tr_sub.groupby(col)[TARGET].agg(["count", "mean"]) if TARGET in tr_sub.columns else pd.DataFrame({"count": tr_sub.groupby(col).size(), "mean": tr_y_sub.groupby(tr_sub[col]).mean()})
            stats = stats.fillna(global_mean)
            smoothed = (stats["count"] * stats["mean"] + smoothing * global_mean) / (stats["count"] + smoothing)
            smoothed_dict = smoothed.to_dict()
            
            # Map back to train_encoded validation slice
            train_encoded.iloc[va_idx, train_encoded.columns.get_loc(col_te_name)] = va_sub[col].map(smoothed_dict).fillna(global_mean)
            
        # Map to Val fold using FULL train fold statistics
        stats = pd.DataFrame({"count": train_df.groupby(col).size(), "mean": target_series.groupby(train_df[col]).mean()}).fillna(global_mean)
        smoothed = (stats["count"] * stats["mean"] + smoothing * global_mean) / (stats["count"] + smoothing)
        val_encoded[col_te_name] = val_df[col].map(smoothed.to_dict()).fillna(global_mean)

    # 2. Full Train Setup: Out-of-fold target encoding for Full Train, map to Test Fold
    kf_full = KFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    for col in columns:
        col_te_name = f"{col}_te"
        full_encoded[col_te_name] = full_global_mean
        test_encoded[col_te_name] = full_global_mean
        
        # OOF mapping for full train
        for tr_idx, va_idx in kf_full.split(full_train_df):
            tr_sub = full_train_df.iloc[tr_idx]
            va_sub = full_train_df.iloc[va_idx]
            tr_y_sub = full_target_series.iloc[tr_idx]
            
            stats = pd.DataFrame({"count": tr_sub.groupby(col).size(), "mean": tr_y_sub.groupby(tr_sub[col]).mean()}).fillna(full_global_mean)
            smoothed = (stats["count"] * stats["mean"] + smoothing * full_global_mean) / (stats["count"] + smoothing)
            smoothed_dict = smoothed.to_dict()
            
            full_encoded.iloc[va_idx, full_encoded.columns.get_loc(col_te_name)] = va_sub[col].map(smoothed_dict).fillna(full_global_mean)
            
        # Map to Test using FULL train statistics
        stats = pd.DataFrame({"count": full_train_df.groupby(col).size(), "mean": full_target_series.groupby(full_train_df[col]).mean()}).fillna(full_global_mean)
        smoothed = (stats["count"] * stats["mean"] + smoothing * full_global_mean) / (stats["count"] + smoothing)
        test_encoded[col_te_name] = test_df[col].map(smoothed.to_dict()).fillna(full_global_mean)

    return train_encoded, val_encoded, full_encoded, test_encoded

# Add targets to X_train_fold/X_full to make target encoding clean
X_train_fold[TARGET] = y_train_fold.values
X_full[TARGET] = y_full.values

X_train_fold, X_val_fold, X_full, X_test = kfold_target_encode(
    X_train_fold, X_val_fold, X_test, X_full,
    columns=HIGH_CARD_COLS,
    target_series=y_train_fold,
    full_target_series=y_full,
    n_splits=5, smoothing=10
)

# Drop target column back from features
X_train_fold.drop(TARGET, axis=1, inplace=True, errors="ignore")
X_full.drop(TARGET, axis=1, inplace=True, errors="ignore")

# Fill remaining NaNs safely
ALL_FEATURES = list(X_train_fold.columns)
for df in [X_train_fold, X_val_fold, X_full, X_test]:
    df.fillna(-999, inplace=True)

print(f"  Encoded features ready: {len(ALL_FEATURES)} total features")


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
# STEP 7 -- ENSEMBLE BLENDING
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
joblib.dump(final_lgb, "models/final_lgb_v4.pkl")

final_xgb_params = {**xgb_study.best_params, "n_estimators": xgb_final_iter,
    "n_jobs": -1, "random_state": SEED, "tree_method": "hist"}
if xgb_use_gpu:
    final_xgb_params["device"] = "cuda"
final_xgb = xgb.XGBRegressor(**final_xgb_params)
final_xgb.fit(X_full, y_full)
joblib.dump(final_xgb, "models/final_xgb_v4.pkl")

final_cat = CatBoostRegressor(
    **cat_study.best_params, iterations=cat_final_iter,
    random_seed=SEED, verbose=False)
final_cat.fit(X_full, y_full)
joblib.dump(final_cat, "models/final_cat_v4.pkl")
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
    "feature": ALL_FEATURES,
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
print(f"  Best blend R2:    {best_r2:.6f} | Score: {max(0, 100*best_r2):.2f}")
print(f"  Ensemble method:  {method}")
print(f"  Total features:   {len(ALL_FEATURES)}")
print("=" * 70)
