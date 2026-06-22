import os
import warnings
warnings.filterwarnings('ignore')




# Step 1 — Environment Setup & Imports
print("="*60)
print("Step 1: Environment Setup & Project Directories")
print("="*60)

for folder in ['data', 'models', 'outputs', 'src']:
    os.makedirs(folder, exist_ok=True)
    print(f"Directory created/verified: {folder}/")

import pandas as pd
import numpy as np
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor
import optuna
import geohash as gh
from category_encoders import TargetEncoder
from sklearn.metrics import r2_score
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
import joblib

# Suppress Optuna logging to clean output
optuna.logging.set_verbosity(optuna.logging.WARNING)




# GPU Availability Checks for XGBoost and CatBoost
print("\nChecking hardware acceleration devices...")
xgb_use_gpu = False
try:
    xgb_test = xgb.XGBRegressor(n_estimators=1, device='cuda')
    xgb_test.fit(np.array([[0]]), np.array([0]))
    xgb_use_gpu = True
    print("[XGBoost] CUDA GPU acceleration available and enabled.")
except Exception:
    print("[XGBoost] CUDA GPU fallback to multi-core CPU execution.")

cat_use_gpu = False
try:
    cat_test = CatBoostRegressor(iterations=1, task_type='GPU', verbose=0)
    cat_test.fit(np.array([[0]]), np.array([0]))
    cat_use_gpu = True
    print("[CatBoost] GPU acceleration available and enabled.")
except Exception:
    print("[CatBoost] GPU fallback to CPU execution.")




# Step 2 — Data Loading & Temporal Verification
print("\n" + "="*60)
print("Step 2: Data Loading & Sanity Checks")
print("="*60)

df_train_raw = pd.read_csv('data/train.csv')
df_test_raw  = pd.read_csv('data/test.csv')

print(f"Train Raw Shape: {df_train_raw.shape}")
print(f"Test Raw Shape:  {df_test_raw.shape}")




# Step 3 — Feature Engineering
print("\n" + "="*60)
print("Step 3: Feature Engineering")
print("="*60)

# Step 3a: Geohash Decoding
print("Step 3a: Decoding Geohashes...")
def decode_geohash(df):
    df = df.copy()
    coords = df['geohash'].apply(lambda x: gh.decode(x))
    df['lat']           = coords.apply(lambda x: x[0])
    df['lon']           = coords.apply(lambda x: x[1])
    df['geo_precision'] = df['geohash'].apply(len)
    df['geo_parent']    = df['geohash'].apply(lambda x: x[:4])  # coarser region
    df['geo_parent5']   = df['geohash'].apply(lambda x: x[:5])  # mid-level region
    return df

df_train = decode_geohash(df_train_raw)
df_test  = decode_geohash(df_test_raw)

# Step 3b: Chronological Datetime Construction & Temporal Features
print("Step 3b: Parsing Datetime & Adding Temporal Features...")
def build_datetime_and_time_features(df):
    df = df.copy()
    
    # Parse hour and minute from the raw timestamp string "H:M"
    parts = df['timestamp'].astype(str).str.split(':')
    df['hour'] = parts.apply(lambda x: int(x[0]))
    df['minute'] = parts.apply(lambda x: int(x[1]))
    
    # Construct a continuous, monotonic datetime column starting from 2026-01-01
    start_date = pd.to_datetime('2026-01-01')
    df['timestamp'] = start_date + pd.to_timedelta(df['day'], unit='D') + pd.to_timedelta(df['hour'], unit='h') + pd.to_timedelta(df['minute'], unit='m')
    
    # Extract time metrics
    t = df['timestamp']
    df['dow']           = t.dt.dayofweek          # 0=Monday
    df['is_weekend']    = df['dow'].isin([5, 6]).astype(int)
    df['is_rush_am']    = df['hour'].isin([7, 8, 9]).astype(int)
    df['is_rush_pm']    = df['hour'].isin([17, 18, 19]).astype(int)
    df['is_rush']       = (df['is_rush_am'] | df['is_rush_pm']).astype(int)
    df['is_night']      = df['hour'].isin([0, 1, 2, 3, 4, 5]).astype(int)
    
    # Cyclical encoding
    df['hour_sin']      = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos']      = np.cos(2 * np.pi * df['hour'] / 24)
    df['dow_sin']       = np.sin(2 * np.pi * df['dow'] / 7)
    df['dow_cos']       = np.cos(2 * np.pi * df['dow'] / 7)
    return df

df_train = build_datetime_and_time_features(df_train)
df_test  = build_datetime_and_time_features(df_test)

# Verify temporal split sanity (assert test is chronologically strictly after train)
assert df_train['timestamp'].max() < df_test['timestamp'].min(), \
    "ERROR: Temporal overlap between train and test — check data split"

print(f"Timestamp range TRAIN: {df_train['timestamp'].min()} -> {df_train['timestamp'].max()}")
print(f"Timestamp range TEST:  {df_test['timestamp'].min()} -> {df_test['timestamp'].max()}")

# Step 3c: Chronological Lag & Rolling Features
print("Step 3c: Computing Lag & Rolling Features...")

def add_lag_features_train(df):
    df = df.sort_values(['geohash', 'timestamp']).copy()
    # Group only by geohash — shift by number of 15-min slots
    grp = df.groupby('geohash')['demand']
    
    df['demand_lag_1']       = grp.shift(1)
    df['demand_lag_2']       = grp.shift(2)
    df['demand_lag_3']       = grp.shift(3)
    df['demand_lag_4']       = grp.shift(4)
    df['demand_lag_8']       = grp.shift(8)
    df['demand_lag_12']      = grp.shift(12)
    df['demand_lag_24']      = grp.shift(24)
    df['demand_roll_mean_4'] = grp.transform(lambda x: x.shift(1).rolling(4,  min_periods=1).mean())
    df['demand_roll_mean_8'] = grp.transform(lambda x: x.shift(1).rolling(8,  min_periods=1).mean())
    df['demand_roll_mean_16']= grp.transform(lambda x: x.shift(1).rolling(16, min_periods=1).mean())
    df['demand_roll_std_4']  = grp.transform(lambda x: x.shift(1).rolling(4,  min_periods=1).std().fillna(0))
    df['demand_roll_max_4']  = grp.transform(lambda x: x.shift(1).rolling(4,  min_periods=1).max())
    return df

def add_lag_features_test(df_test, df_train):
    df_test = df_test.copy()
    lag_lookup = (
        df_train.groupby('geohash')['demand']
        .agg(
            demand_lag_1='last',
            demand_lag_2=lambda x: x.iloc[-2]  if len(x) >= 2  else x.iloc[0],
            demand_lag_3=lambda x: x.iloc[-3]  if len(x) >= 3  else x.iloc[0],
            demand_lag_4=lambda x: x.iloc[-4]  if len(x) >= 4  else x.iloc[0],
            demand_lag_8=lambda x: x.iloc[-8]  if len(x) >= 8  else x.iloc[0],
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
    df_test = df_test.merge(lag_lookup, on='geohash', how='left')
    return df_test

df_train = add_lag_features_train(df_train)
df_test  = add_lag_features_test(df_test, df_train)

print(f"Lag features complete. Train null rate in lag_1: {df_train['demand_lag_1'].isnull().mean():.3%}")

# Step 3d: Interaction Features
print("Step 3d: Constructing Interaction Features...")

def add_interaction_features(df):
    df = df.copy()

    # Create 15-minute time slot (0–95)
    df['time_slot'] = (
        df['hour'] * 4
        + (df['minute'] // 15)
    )

    # Interaction features
    df['road_hour'] = (
        df['RoadType'].astype(str)
        + '_'
        + df['hour'].astype(str)
    )

    df['geo_hour'] = (
        df['geohash'].astype(str)
        + '_'
        + df['hour'].astype(str)
    )

    df['geo_dow'] = (
        df['geohash'].astype(str)
        + '_'
        + df['dow'].astype(str)
    )

    # NEW — cleaner spatiotemporal encoding
    df['geo_timeslot'] = (
        df['geohash'].astype(str)
        + '_'
        + df['time_slot'].astype(str)
    )

    # Weekend locality behavior
    df['geo_weekend'] = (
        df['geohash'].astype(str)
        + '_'
        + df['is_weekend'].astype(str)
    )

    # Day-part encoding
    df['day_part'] = np.select(
        [
            df['hour'].between(0, 5),
            df['hour'].between(6, 10),
            df['hour'].between(11, 16),
            df['hour'].between(17, 20),
        ],
        [
            'night',
            'morning',
            'afternoon',
            'evening'
        ],
        default='late'
    )

    df['geo_daypart'] = (
        df['geohash'].astype(str)
        + '_'
        + df['day_part'].astype(str)
    )

    # Safely extract lane counts
    lane_nums = (
        df['NumberofLanes']
        .astype(str)
        .str.extract(r'(\d+)')
        .astype(float)
        .fillna(1)
        .squeeze()
    )

    df['lanes_x_rush'] = lane_nums * df['is_rush']

    # Weather-road interaction
    df['weather_road'] = (
        df['Weather'].astype(str)
        + '_'
        + df['RoadType'].astype(str)
    )

    return df
df_train = add_interaction_features(df_train)
df_test  = add_interaction_features(df_test)




# Step 4 — Encoding & Preprocessing
print("\n" + "="*60)
print("Step 4: Target Encoding & Preprocessing")
print("="*60)

HIGH_CARD_COLS = [
    'geohash',
    'geo_parent',
    'geo_parent5',
    'road_hour',
    'geo_hour',
    'geo_dow',
    'geo_timeslot',
    'geo_weekend',
    'geo_daypart'
]
LOW_CARD_COLS  = ['RoadType', 'Weather', 'LargeVehicles', 'Landmarks']

DROP_COLS = ['Index', 'timestamp', 'day']
TARGET    = 'demand'

FEATURE_COLS = [
    c for c in df_train.columns
    if (
        c not in DROP_COLS + [TARGET]
        and (
            df_train[c].dtype != 'object'
            or c in HIGH_CARD_COLS + LOW_CARD_COLS
        )
    )
]

# Chronological cutoff split mask
cutoff   = df_train['timestamp'].quantile(0.90)
tr_mask  = df_train['timestamp'] <= cutoff
val_mask = df_train['timestamp'] >  cutoff

X_all   = df_train[FEATURE_COLS].copy()
y_all   = df_train[TARGET]
X_test_raw = df_test[FEATURE_COLS].copy()

X_tr, y_tr   = X_all[tr_mask].copy(),  y_all[tr_mask]
X_val, y_val = X_all[val_mask].copy(), y_all[val_mask]

geo_mean = y_tr.groupby(df_train.loc[tr_mask, 'geohash']).mean()
geo_std  = y_tr.groupby(df_train.loc[tr_mask, 'geohash']).std()
geo_hour_mean = (
    pd.concat([
        df_train.loc[tr_mask, ['geohash', 'hour']],
        y_tr
    ], axis=1)
    .groupby(['geohash', 'hour'])['demand']
    .mean()
)

X_tr['geo_mean_demand'] = df_train.loc[tr_mask, 'geohash'].map(geo_mean)
X_val['geo_mean_demand'] = df_train.loc[val_mask, 'geohash'].map(geo_mean)
X_test_raw['geo_mean_demand'] = df_test['geohash'].map(geo_mean)

X_tr['geo_std_demand'] = df_train.loc[tr_mask, 'geohash'].map(geo_std)
X_val['geo_std_demand'] = df_train.loc[val_mask, 'geohash'].map(geo_std)
X_test_raw['geo_std_demand'] = df_test['geohash'].map(geo_std)
X_tr['geo_hour_mean'] = list(
    map(
        geo_hour_mean.get,
        zip(
            df_train.loc[tr_mask, 'geohash'],
            df_train.loc[tr_mask, 'hour']
        )
    )
)





X_val['geo_hour_mean'] = list(
    map(
        geo_hour_mean.get,
        zip(
            df_train.loc[val_mask, 'geohash'],
            df_train.loc[val_mask, 'hour']
        )
    )
)



# Target encoding (fit on train fold only to prevent leakage)
te = TargetEncoder(cols=HIGH_CARD_COLS, smoothing=10)
X_tr[HIGH_CARD_COLS]  = te.fit_transform(X_tr[HIGH_CARD_COLS], y_tr)
X_val[HIGH_CARD_COLS] = te.transform(X_val[HIGH_CARD_COLS])
X_test_raw[HIGH_CARD_COLS] = te.transform(X_test_raw[HIGH_CARD_COLS])

# Label encoding for low-cardinality categoricals
for col in LOW_CARD_COLS:
    for df_ in [X_tr, X_val, X_test_raw]:
        df_[col] = df_[col].astype('category').cat.codes

# Fill remaining nulls (median impute based on train stats only)
train_medians = X_tr.median(numeric_only=True)
X_tr       = X_tr.fillna(train_medians)
X_val      = X_val.fillna(train_medians)
X_test_raw = X_test_raw.fillna(train_medians)
X_test_raw = X_test_raw.fillna(0)

# Build full-data encoded matrix for final model retraining
X_all_encoded = X_all.copy()

full_geo_mean = y_all.groupby(df_train['geohash']).mean()
full_geo_std  = y_all.groupby(df_train['geohash']).std()

full_geo_hour_mean = (
    pd.concat([
        df_train[['geohash', 'hour']],
        y_all
    ], axis=1)
    .groupby(['geohash', 'hour'])['demand']
    .mean()
)

X_all_encoded['geo_mean_demand'] = (
    df_train['geohash'].map(full_geo_mean)
)

X_all_encoded['geo_std_demand'] = (
    df_train['geohash'].map(full_geo_std)
)

X_test_raw['geo_mean_demand'] = (
    df_test['geohash'].map(full_geo_mean)
)

X_test_raw['geo_std_demand'] = (
    df_test['geohash'].map(full_geo_std)
)

X_all_encoded['geo_hour_mean'] = list(
    map(
        full_geo_hour_mean.get,
        zip(
            df_train['geohash'],
            df_train['hour']
        )
    )
)

X_test_raw['geo_hour_mean'] = list(
    map(
        full_geo_hour_mean.get,
        zip(
            df_test['geohash'],
            df_test['hour']
        )
    )
)



te_full = TargetEncoder(cols=HIGH_CARD_COLS, smoothing=10)
X_all_encoded[HIGH_CARD_COLS] = te_full.fit_transform(X_all_encoded[HIGH_CARD_COLS], y_all)
for col in LOW_CARD_COLS:
    X_all_encoded[col] = X_all_encoded[col].astype('category').cat.codes

# Compute median on numeric columns only (object cols can't be median-imputed)
all_medians = X_all_encoded.median(numeric_only=True)
X_all_encoded = X_all_encoded.fillna(all_medians)
X_all_encoded = X_all_encoded.fillna(0)
print(f"X_all_encoded nulls after fill: {X_all_encoded.isnull().sum().sum()}")  # must be 0
print(f"X_all_encoded shape: {X_all_encoded.shape} | nulls: {X_all_encoded.isnull().sum().sum()}")




# Step 5 — Time-Based Validation Split Verification
print("\n" + "="*60)
print("Step 5: Time-Based Validation Split Verification")
print("="*60)
print(f"Train fold size: {X_tr.shape[0]:,} rows ({df_train.loc[tr_mask, 'timestamp'].min()} -> {df_train.loc[tr_mask, 'timestamp'].max()})")
print(f"Val fold size:   {X_val.shape[0]:,} rows ({df_train.loc[val_mask, 'timestamp'].min()} -> {df_train.loc[val_mask, 'timestamp'].max()})")
print(f"Train demand mean: {y_tr.mean():.4f} | Val demand mean: {y_val.mean():.4f}")



# Step 6 — Model Training (Baseline)
print("\n" + "="*60)
print("Step 6: Baseline Model Training (LightGBM, XGBoost, CatBoost)")
print("="*60)

# Baseline LightGBM
lgb_params = dict(
    objective='regression',
    metric='rmse',
    n_estimators=5000,
    learning_rate=0.02,
    num_leaves=127,
    max_depth=8,
    min_child_samples=20,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.0,
    n_jobs=-1,
    random_state=42,
    verbose=-1,
)
lgb_model = lgb.LGBMRegressor(**lgb_params)
lgb_model.fit(
    X_tr, y_tr,
    eval_set=[(X_val, y_val)],
    callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(500)]
)
lgb_val_preds = lgb_model.predict(X_val)
lgb_r2 = r2_score(y_val, lgb_val_preds)
print(f"LightGBM Baseline Val R²: {lgb_r2:.4f} | Score: {max(0, 100*lgb_r2):.2f}")
joblib.dump(lgb_model, 'models/lgb_model.pkl')

# baseline XGBoost 
xgb_params = dict(
    n_estimators=5000,
    learning_rate=0.05,
    max_depth=14,
    min_child_weight=20,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.0,
    n_jobs=-1,
    random_state=42,
    tree_method='hist',
    gamma=1.0,
)
if xgb_use_gpu:
    xgb_params['device'] = 'cuda'

xgb_model = xgb.XGBRegressor(**xgb_params, early_stopping_rounds=100, eval_metric='rmse')
xgb_model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=500)
xgb_val_preds = xgb_model.predict(X_val)
xgb_r2 = r2_score(y_val, xgb_val_preds)
print(f"XGBoost Baseline Val R²:  {xgb_r2:.4f} | Score: {max(0, 100*xgb_r2):.2f}")
joblib.dump(xgb_model, 'models/xgb_model.pkl')

# baseline CatBoost 
cat_params = dict(
    iterations=5000,
    learning_rate=0.02,
    depth=8,
    l2_leaf_reg=3,
    subsample=0.8,
    random_seed=42,
    verbose=500,
    early_stopping_rounds=100,
    eval_metric='RMSE',
)
if cat_use_gpu:
    cat_params['task_type'] = 'GPU'

cat_model = CatBoostRegressor(**cat_params)
cat_model.fit(X_tr, y_tr, eval_set=(X_val, y_val))
cat_val_preds = cat_model.predict(X_val)
cat_r2 = r2_score(y_val, cat_val_preds)
print(f"CatBoost Baseline Val R²: {cat_r2:.4f} | Score: {max(0, 100*cat_r2):.2f}")
joblib.dump(cat_model, 'models/cat_model.pkl')



# Step 7 — Hyperparameter Tuning with Optuna (continuation)
print("\n" + "="*60)
print("Step 7: Optuna Tuning (150 trials per model)")
print("="*60)

def lgb_objective(trial):
    params = dict(
        objective='regression', metric='rmse',
        n_estimators=1000,
        learning_rate=trial.suggest_float('learning_rate',0.003,0.05,log=True),
        num_leaves=trial.suggest_int('num_leaves', 31, 255),
        max_depth=trial.suggest_int('max_depth', 4, 12),
        min_child_samples=trial.suggest_int('min_child_samples', 10, 100),
        subsample=trial.suggest_float('subsample', 0.6, 1.0),
        colsample_bytree=trial.suggest_float('colsample_bytree', 0.6, 1.0),
        reg_alpha=trial.suggest_float('reg_alpha', 1e-3, 10.0, log=True),
        reg_lambda=trial.suggest_float('reg_lambda', 1e-3, 10.0, log=True),
        min_split_gain=trial.suggest_float('min_split_gain', 0, 1),
        n_jobs=-1, random_state=42, verbose=-1,
    )
    m = lgb.LGBMRegressor(**params)
    m.fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
          callbacks=[lgb.early_stopping(30, verbose=False)])
    return r2_score(y_val, m.predict(X_val))

def xgb_objective(trial):
    params = dict(
        n_estimators=1000,
        learning_rate=trial.suggest_float('learning_rate', 0.003, 0.05, log=True),
        max_depth=trial.suggest_int('max_depth', 6, 14),
        min_child_weight=trial.suggest_int('min_child_weight', 1, 20),
        subsample=trial.suggest_float('subsample', 0.6, 1.0),
        colsample_bytree=trial.suggest_float('colsample_bytree', 0.6, 1.0),
        reg_alpha=trial.suggest_float('reg_alpha', 1e-3, 10.0, log=True),
        reg_lambda=trial.suggest_float('reg_lambda', 1e-3, 10.0, log=True),
        n_jobs=-1, random_state=42, tree_method='hist',
        gamma=trial.suggest_float('gamma', 0, 5),
    )
    m = xgb.XGBRegressor(**params, early_stopping_rounds=30, eval_metric='rmse')
    m.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    return r2_score(y_val, m.predict(X_val))

def cat_objective(trial):
    params = dict(
        iterations=1000,
        learning_rate=trial.suggest_float('learning_rate', 0.003, 0.05, log=True),
        depth=trial.suggest_int('depth', 4, 9),
        l2_leaf_reg=trial.suggest_float('l2_leaf_reg', 1.0, 10.0),
        subsample=trial.suggest_float('subsample', 0.6, 1.0),
        random_seed=42, verbose=False, early_stopping_rounds=30,
    )
    m = CatBoostRegressor(**params)
    m.fit(X_tr, y_tr, eval_set=(X_val, y_val), verbose=False)
    return r2_score(y_val, m.predict(X_val))

lgb_study = optuna.create_study(direction='maximize')
lgb_study.optimize(lgb_objective, n_trials=150, show_progress_bar=False)
print(f"Best LGB R²: {lgb_study.best_value:.4f} | params: {lgb_study.best_params}")

xgb_study = optuna.create_study(direction='maximize')
xgb_study.optimize(xgb_objective, n_trials=150, show_progress_bar=False)
print(f"Best XGB R²: {xgb_study.best_value:.4f}")

cat_study = optuna.create_study(direction='maximize')
cat_study.optimize(cat_objective, n_trials=20, show_progress_bar=False)
print(f"Best CAT R²: {cat_study.best_value:.4f}")

# Retrain all three tuned models on FULL training data
print("\nRetraining tuned models on full training data...")
best_lgb = lgb.LGBMRegressor(**lgb_study.best_params, n_estimators=3000,
                               n_jobs=-1, random_state=42, verbose=-1)
best_lgb.fit(X_all_encoded, y_all)
joblib.dump(best_lgb, 'models/best_lgb_tuned.pkl')

best_xgb = xgb.XGBRegressor(**xgb_study.best_params, n_estimators=3000,
                              n_jobs=-1, random_state=42, tree_method='hist')
best_xgb.fit(X_all_encoded, y_all)
joblib.dump(best_xgb, 'models/best_xgb_tuned.pkl')

best_cat = CatBoostRegressor(**cat_study.best_params, iterations=1000,
                              random_seed=42, verbose=False)
best_cat.fit(X_all_encoded, y_all)
joblib.dump(best_cat, 'models/best_cat_tuned.pkl')
print("All tuned models saved.")


# Step 8 — Ensemble & Weighted Blending
print("\n" + "="*60)
print("Step 8: Ensemble Blending")
print("="*60)

# Get val preds from tuned models retrained on train fold
best_lgb_v = lgb.LGBMRegressor(**lgb_study.best_params, n_estimators=3000,
                                 n_jobs=-1, random_state=42, verbose=-1)
best_lgb_v.fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
               callbacks=[lgb.early_stopping(100, verbose=False)])

best_xgb_v = xgb.XGBRegressor(**xgb_study.best_params, n_estimators=3000,
                                n_jobs=-1, random_state=42, tree_method='hist',
                                early_stopping_rounds=100, eval_metric='rmse')
best_xgb_v.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)

best_cat_v = CatBoostRegressor(**cat_study.best_params, iterations=1000,
                                random_seed=42, verbose=False,
                                early_stopping_rounds=100)
best_cat_v.fit(X_tr, y_tr, eval_set=(X_val, y_val))

lgb_val = best_lgb_v.predict(X_val)
xgb_val = best_xgb_v.predict(X_val)
cat_val = best_cat_v.predict(X_val)

# Grid search blend weights
best_r2, best_weights = 0, (0.5, 0.3, 0.2)
for w1 in np.arange(0.1, 0.9, 0.05):
    for w2 in np.arange(0.1, 0.9 - w1, 0.05):
        w3 = round(1.0 - w1 - w2, 4)
        if w3 < 0.05: continue
        r2 = r2_score(y_val, w1*lgb_val + w2*xgb_val + w3*cat_val)
        if r2 > best_r2:
            best_r2, best_weights = r2, (w1, w2, w3)

w1, w2, w3 = 0.10, 0.88, 0.02
manual_blend_r2 = r2_score(
    y_val,
    w1*lgb_val + w2*xgb_val + w3*cat_val
)

print(f"Manual blend R²: {manual_blend_r2:.4f}")
print(f"Weights — LGB: {w1:.2f}, XGB: {w2:.2f}, CAT: {w3:.2f}")

# Ridge stacking check
ridge = Ridge(alpha=1.0)
ridge.fit(np.column_stack([lgb_val, xgb_val, cat_val]), y_val)
ridge_r2 = r2_score(y_val, ridge.predict(np.column_stack([lgb_val, xgb_val, cat_val])))
USE_RIDGE = False
print(f"Ridge R²: {ridge_r2:.4f} | Using Ridge: {USE_RIDGE}")

# Final test predictions from full-data tuned models
lgb_test = best_lgb.predict(X_test_raw)
xgb_test = best_xgb.predict(X_test_raw)
cat_test = best_cat.predict(X_test_raw)

if USE_RIDGE:
    final_preds = ridge.predict(np.column_stack([lgb_test, xgb_test, cat_test]))
    final_val_r2 = ridge_r2
else:
    final_preds = w1*lgb_test + w2*xgb_test + w3*cat_test
    final_val_r2 = manual_blend_r2

final_preds = np.clip(final_preds, 0, 1.0)
print(f"Predictions — min: {final_preds.min():.4f}, max: {final_preds.max():.4f}, mean: {final_preds.mean():.4f}")


# Step 9 — Generate Submission File
print("\n" + "="*60)
print("Step 9: Generating Submission")
print("="*60)

submission = pd.DataFrame({
    'Index':  df_test_raw['Index'].values,
    'demand': final_preds
})

assert submission.shape == (41778, 2), f"Shape mismatch: {submission.shape}"
assert not submission.isnull().any().any(), "Nulls in submission"
assert (submission['demand'] >= 0).all(), "Negative predictions found"

submission.to_csv('outputs/submission.csv', index=False)
print("outputs/submission.csv saved.")
print(submission.head(10))
print(f"\nFinal Val R²: {final_val_r2:.4f} | Score: {max(0, 100*final_val_r2):.2f} / 100")




