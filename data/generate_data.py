import pandas as pd
import numpy as np

np.random.seed(42)
n = 200

INSTANCE_TYPES = ['t2.micro', 't2.medium', 'm5.large', 'c5.xlarge', 'r5.large']
REGIONS = ['us-east-1', 'ap-south-1', 'eu-west-1']

COST_MAP = {
    't2.micro': 0.0116, 't2.medium': 0.0464,
    'm5.large': 0.096,  'c5.xlarge': 0.17, 'r5.large': 0.126
}

instance_types = np.random.choice(INSTANCE_TYPES, n)
regions        = np.random.choice(REGIONS, n)
running_hours  = np.random.uniform(100, 730, n)

# Beta(2,5) skews low — most instances are idle (realistic cloud waste pattern)
cpu_usage = np.random.beta(2, 5, n) * 100

cost = np.array([
    COST_MAP[t] * h for t, h in zip(instance_types, running_hours)
])

df = pd.DataFrame({
    'instance_id':   [f'i-{i:04d}' for i in range(n)],
    'instance_type': instance_types,
    'region':        regions,
    'cpu_usage_pct': cpu_usage.round(2),
    'running_hours': running_hours.round(1),
    'cost_usd':      cost.round(2),
})

df.to_csv('data/sample_data.csv', index=False)
print(f"Generated {len(df)} records → data/sample_data.csv")
print(df.head())