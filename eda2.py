import pandas as pd
train = pd.read_csv('dataset/train.csv')
test = pd.read_csv('dataset/test.csv')

with open('eda2_output.txt', 'w') as f:
    t49 = train[train['day']==49]
    t48 = train[train['day']==48]
    
    f.write(f"Day 49 train timestamps: {sorted(t49['timestamp'].unique())}\n")
    f.write(f"Test timestamps: {sorted(test['timestamp'].unique())}\n\n")
    
    f.write(f"Day 49 train ts count: {t49['timestamp'].nunique()}\n")
    f.write(f"Test ts count: {test['timestamp'].nunique()}\n")
    ts_overlap = set(t49['timestamp'].unique()) & set(test['timestamp'].unique())
    f.write(f"Day49 train vs test ts overlap: {len(ts_overlap)} -> {sorted(ts_overlap)}\n\n")
    
    f.write(f"Day 48 ts count: {t48['timestamp'].nunique()}\n")
    
    t48_keys = set(zip(t48['geohash'], t48['timestamp']))
    test_keys = list(zip(test['geohash'], test['timestamp']))
    matches = sum(1 for k in test_keys if k in t48_keys)
    f.write(f"Test rows with day-48 exact geo+ts match: {matches}/{len(test)} ({matches/len(test)*100:.1f}%)\n")
    
    t49_keys = set(zip(t49['geohash'], t49['timestamp']))
    matches49 = sum(1 for k in test_keys if k in t49_keys)
    f.write(f"Test rows with day-49 train exact geo+ts match: {matches49}/{len(test)} ({matches49/len(test)*100:.1f}%)\n\n")
    
    # Check demand correlation day48 vs day49 for same geohash+timestamp
    merged = t49.merge(t48[['geohash','timestamp','demand']], on=['geohash','timestamp'], how='inner', suffixes=('_49','_48'))
    if len(merged) > 0:
        corr = merged['demand_49'].corr(merged['demand_48'])
        f.write(f"Day48->Day49 demand correlation (same geo+ts): {corr:.4f} (n={len(merged)})\n")
    else:
        f.write("No overlapping geo+ts between day48 and day49 train\n")
    
    # Geohash demand stability
    geo_48_mean = t48.groupby('geohash')['demand'].mean()
    geo_49_mean = t49.groupby('geohash')['demand'].mean()
    common = geo_48_mean.index.intersection(geo_49_mean.index)
    if len(common) > 0:
        corr2 = geo_48_mean[common].corr(geo_49_mean[common])
        f.write(f"Geohash mean demand corr day48 vs day49: {corr2:.4f} (n={len(common)})\n")
    
    # Hour-level demand patterns
    def parse_hour(ts):
        return int(str(ts).split(':')[0])
    
    t48_hourly = t48.copy()
    t48_hourly['hour'] = t48_hourly['timestamp'].apply(parse_hour)
    f.write(f"\nDay 48 hourly demand:\n")
    hourly = t48_hourly.groupby('hour')['demand'].agg(['mean','median','std','count'])
    f.write(hourly.to_string() + "\n")
    
    # Test timestamp range
    test_hours = test['timestamp'].apply(parse_hour)
    f.write(f"\nTest hour range: {test_hours.min()} to {test_hours.max()}\n")
    f.write(f"Test hour distribution:\n{test_hours.value_counts().sort_index().to_string()}\n")

print("Written to eda2_output.txt")
