# Bengaluru Traffic Demand Prediction

Traffic demand forecasting pipeline for Flipkart Gridlock Hackathon 2.0.

# OBJECTIVE

Predict traffic demand (a continuous value between 0 and 1) at a given
geohash location and timestamp using tabular regression. Evaluation
metric is max(0, 100 * R2_score(actual, predicted)).


# FEATURE ENGINEERING

1. Geohash Decoding
   - Decoded each geohash string into latitude and longitude coordinates
   - Extracted geohash precision length as a feature
   - Created coarser regional groupings (geo_parent at 4 chars, geo_parent5 at 5 chars)

2. Temporal Features
   - Reconstructed full datetime from raw 'day' offset and 'H:M' timestamp string
   - Extracted: hour, minute, day-of-week, month, week, day-of-year
   - Binary flags: is_weekend, is_rush_am (7-9h), is_rush_pm (17-19h), is_night (0-5h)
   - Cyclical sine/cosine encoding for hour, day-of-week, and month to preserve periodicity

3. Lag & Rolling Demand Features (most impactful)
   - Grouped by geohash, sorted by timestamp
   - Lag features: 1, 2, 3, 4, 8, 12, 24 slots back (each slot = 15 minutes)
   - Rolling statistics over 4, 8, and 16 slot windows: mean, std, max
   - Test set lags joined from last known training values per geohash
     to prevent any target leakage

4. Interaction Features
   - road_hour: RoadType x hour combination
   - geo_hour: geohash x hour combination
   - geo_dow: geohash x day-of-week combination
   - lanes_x_rush: NumberofLanes x is_rush interaction
   - weather_road: Weather x RoadType combination


# ENCODING

- High-cardinality columns (geohash, geo_parent, geo_parent5, road_hour,
  geo_hour, geo_dow): Target encoding with smoothing=10, fitted on
  training fold only to prevent leakage
- Low-cardinality columns (RoadType, Weather, LargeVehicles, Landmarks):
  Label/ordinal encoding
- Remaining nulls (from lag features on early rows): median imputation
  using training fold statistics only


# VALIDATION STRATEGY

- Strict temporal split — no random shuffling
- Training fold: 2026-02-18 00:00 to 2026-02-18 17:45
- Validation fold: 2026-02-18 18:00 to 2026-02-19 02:00
- This mirrors the chronological ordering of the test set which spans
  2026-02-19 02:15 to 2026-02-19 13:45


# MODELS

Three gradient boosting models trained independently:

1. LightGBM (LGBMRegressor)
   - Objective: regression (RMSE)
   - Early stopping on validation fold
   - Hyperparameters tuned via Optuna

2. XGBoost (XGBRegressor)
   - tree_method: hist, CUDA GPU acceleration where available
   - Early stopping on validation fold
   - Hyperparameters tuned via Optuna

3. CatBoost (CatBoostRegressor)
   - Early stopping on validation fold
   - Hyperparameters tuned via Optuna


# HYPERPARAMETER TUNING

- Framework: Optuna (TPE sampler, maximize R2)
- Parameters tuned per model: learning_rate, num_leaves/max_depth,
  min_child_samples, subsample, colsample_bytree, reg_alpha, reg_lambda
- Each model retrained on full training data using best found parameters
  with n_estimators=3000


# ENSEMBLE

- Step 1: Grid search over weighted blend of LGB + XGB + CatBoost predictions
- Step 2: Ridge regression meta-learner (alpha=1.0) stacking the three
  model predictions as input features
- Final predictions clipped to [0, 1] to match training target range


# TOOLS & LIBRARIES

- Python 3.13
- pandas, numpy — data processing
- python-geohash — geohash decoding
- category_encoders — target encoding
- lightgbm, xgboost, catboost — gradient boosting models
- optuna — hyperparameter optimization
- scikit-learn — Ridge stacking, R2 metric, label encoding
- joblib — model serialization


# FINAL SCORE

Validation R2: ~91.65
