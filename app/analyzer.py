import pandas as pd


def load_data(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    required = {'instance_id', 'instance_type', 'region',
                 'cpu_usage_pct', 'running_hours', 'cost_usd'}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV missing columns: {required - set(df.columns)}")
    return df


def classify_resource(row: pd.Series) -> str:
    if row['cpu_usage_pct'] < 10:
        return 'idle'
    elif row['cpu_usage_pct'] > 85:
        return 'over-utilized'
    else:
        return 'normal'


def calculate_waste(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['status'] = df.apply(classify_resource, axis=1)

    # Idle instances waste ~90% of their cost (still need to keep them on briefly)
    df['wasted_cost_usd'] = df.apply(
        lambda r: round(r['cost_usd'] * 0.90, 2) if r['status'] == 'idle'
        else (round(r['cost_usd'] * 0.30, 2) if r['status'] == 'over-utilized'
              else 0.0),
        axis=1
    )
    return df


def generate_suggestions(df: pd.DataFrame) -> list[dict]:
    suggestions = []
    for _, row in df.iterrows():
        if row['status'] == 'idle':
            suggestions.append({
                'instance_id':  row['instance_id'],
                'type':         row['instance_type'],
                'action':       'Stop or terminate instance',
                'reason':       f"CPU at {row['cpu_usage_pct']:.1f}% — effectively unused",
                'saving_usd':   row['wasted_cost_usd'],
            })
        elif row['status'] == 'over-utilized':
            suggestions.append({
                'instance_id':  row['instance_id'],
                'type':         row['instance_type'],
                'action':       'Scale up or distribute load',
                'reason':       f"CPU at {row['cpu_usage_pct']:.1f}% — risk of performance issues",
                'saving_usd':   0.0,
            })
    return suggestions


def get_summary(df: pd.DataFrame) -> dict:
    return {
        'total_instances':  len(df),
        'total_cost_usd':   round(df['cost_usd'].sum(), 2),
        'wasted_cost_usd':  round(df['wasted_cost_usd'].sum(), 2),
        'idle_count':       int((df['status'] == 'idle').sum()),
        'over_util_count':  int((df['status'] == 'over-utilized').sum()),
        'normal_count':     int((df['status'] == 'normal').sum()),
    }