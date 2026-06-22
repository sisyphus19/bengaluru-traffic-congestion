import pandas as pd
import numpy as np

train = pd.read_csv('dataset/train.csv')
test = pd.read_csv('dataset/test.csv')
ss = pd.read_csv('dataset/sample_submission.csv')

with open('eda_output.txt', 'w') as f:
    f.write(f"TRAIN shape: {train.shape}\n")
    f.write(f"TEST shape: {test.shape}\n")
    f.write(f"SUBMISSION shape: {ss.shape}\n\n")
    
    f.write("=== TRAIN COLUMNS ===\n")
    for c in train.columns:
        f.write(f"  {c}: dtype={train[c].dtype}, nunique={train[c].nunique()}, nulls={train[c].isnull().sum()}\n")
    
    f.write("\n=== TEST COLUMNS ===\n")
    for c in test.columns:
        f.write(f"  {c}: dtype={test[c].dtype}, nunique={test[c].nunique()}, nulls={test[c].isnull().sum()}\n")
    
    f.write(f"\n=== DAY VALUES ===\n")
    f.write(f"Train days: {sorted(train['day'].unique())}\n")
    f.write(f"Test days: {sorted(test['day'].unique())}\n")
    
    f.write(f"\n=== GEOHASH ===\n")
    f.write(f"Train geohash nunique: {train['geohash'].nunique()}\n")
    f.write(f"Test geohash nunique: {test['geohash'].nunique()}\n")
    f.write(f"Geohash sample: {train['geohash'].iloc[:5].tolist()}\n")
    f.write(f"Geohash len: {train['geohash'].str.len().value_counts().to_dict()}\n")
    overlap = set(train['geohash'].unique()) & set(test['geohash'].unique())
    f.write(f"Geohash overlap: {len(overlap)} out of {test['geohash'].nunique()} test geohashes\n")
    
    f.write(f"\n=== TIMESTAMP ===\n")
    f.write(f"Train timestamp nunique: {train['timestamp'].nunique()}\n")
    f.write(f"Test timestamp nunique: {test['timestamp'].nunique()}\n")
    f.write(f"Timestamp samples: {sorted(train['timestamp'].unique())[:10]}\n")
    ts_overlap = set(train['timestamp'].unique()) & set(test['timestamp'].unique())
    f.write(f"Timestamp overlap: {len(ts_overlap)} out of {test['timestamp'].nunique()}\n")
    
    f.write(f"\n=== DEMAND ===\n")
    f.write(f"min: {train['demand'].min()}\n")
    f.write(f"max: {train['demand'].max()}\n")
    f.write(f"mean: {train['demand'].mean()}\n")
    f.write(f"median: {train['demand'].median()}\n")
    f.write(f"std: {train['demand'].std()}\n")
    f.write(f"skew: {train['demand'].skew()}\n")
    f.write(f"percentiles: {train['demand'].quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).to_dict()}\n")
    
    f.write(f"\n=== CATEGORICAL COLS ===\n")
    for c in ['RoadType', 'Weather', 'LargeVehicles', 'Landmarks']:
        if c in train.columns:
            f.write(f"\n{c}:\n{train[c].value_counts().to_string()}\n")
    
    col_lanes = 'NumberOfLanes' if 'NumberOfLanes' in train.columns else 'NumberofLanes'
    f.write(f"\n{col_lanes}:\n{train[col_lanes].value_counts().to_string()}\n")
    
    f.write(f"\n=== TEMPERATURE ===\n")
    f.write(f"min: {train['Temperature'].min()}, max: {train['Temperature'].max()}, mean: {train['Temperature'].mean():.2f}\n")
    f.write(f"nulls: {train['Temperature'].isnull().sum()}\n")
    
    # Day-48 to Day-49 lookup analysis
    f.write(f"\n=== DAY-48 LOOKUP ANALYSIS ===\n")
    train_48 = train[train['day'] == 48]
    test_49 = test[test['day'] == 49] if 49 in test['day'].values else test
    f.write(f"Train day 48 rows: {len(train_48)}\n")
    f.write(f"Test rows: {len(test)}\n")
    
    # Check how many test geohash+timestamp combos exist in day 48
    train_48_keys = set(zip(train_48['geohash'], train_48['timestamp']))
    test_keys = set(zip(test['geohash'], test['timestamp']))
    match = train_48_keys & test_keys
    f.write(f"Day-48 geohash+timestamp matches with test: {len(match)} / {len(test_keys)} ({len(match)/len(test_keys)*100:.1f}%)\n")
    
    # Train head and test head
    f.write(f"\n=== TRAIN HEAD ===\n{train.head(5).to_string()}\n")
    f.write(f"\n=== TEST HEAD ===\n{test.head(5).to_string()}\n")
    f.write(f"\n=== SAMPLE SUBMISSION ===\n{ss.head(5).to_string()}\n")
    
    # Rows per day
    f.write(f"\n=== ROWS PER DAY (TRAIN) ===\n{train.groupby('day').size().to_string()}\n")
    
    # Geohash x timestamp unique combos per day
    for d in sorted(train['day'].unique()):
        sub = train[train['day'] == d]
        f.write(f"Day {d}: {len(sub)} rows, {sub['geohash'].nunique()} geohashes, {sub['timestamp'].nunique()} timestamps\n")

print("EDA written to eda_output.txt")
