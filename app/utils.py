import pandas as pd


def format_currency(value: float) -> str:
    return f"${value:,.2f}"


def format_carbon(kg: float) -> str:
    if kg >= 1000:
        return f"{kg/1000:.2f} tonnes CO₂"
    return f"{kg:.2f} kg CO₂"


def validate_uploaded_csv(df: pd.DataFrame) -> tuple[bool, str]:
    required = {'instance_id', 'instance_type', 'region',
                 'cpu_usage_pct', 'running_hours', 'cost_usd'}
    missing = required - set(df.columns)
    if missing:
        return False, f"Missing columns: {', '.join(missing)}"
    if df.empty:
        return False, "CSV file is empty."
    if df['cpu_usage_pct'].max() > 100 or df['cpu_usage_pct'].min() < 0:
        return False, "cpu_usage_pct must be between 0 and 100."
    return True, "OK"


def status_color(status: str) -> str:
    return {'idle': '#E24B4A', 'over-utilized': '#EF9F27', 'normal': '#1D9E75'}.get(status, '#888')