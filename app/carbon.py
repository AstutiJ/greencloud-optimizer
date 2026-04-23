import pandas as pd

# Carbon intensity by region (gCO2eq per kWh) — source: IEA 2023 Electricity Map
REGION_CARBON_INTENSITY = {
    'us-east-1':  415,
    'ap-south-1': 708,   # India grid is coal-heavy
    'eu-west-1':  316,   # Ireland has good renewables mix
}

# Typical power draw per instance type (watts) — based on Cloud Carbon Footprint data
INSTANCE_WATTS = {
    't2.micro':  3.5,
    't2.medium': 8.0,
    'm5.large':  12.0,
    'c5.xlarge': 25.0,
    'r5.large':  14.0,
}

DEFAULT_WATTS    = 10.0
DEFAULT_INTENSITY = 500


def estimate_carbon(row: pd.Series) -> float:
    """Returns estimated CO2 in kg for one instance."""
    watts     = INSTANCE_WATTS.get(row['instance_type'], DEFAULT_WATTS)
    kwh       = (watts * row['running_hours']) / 1000
    intensity = REGION_CARBON_INTENSITY.get(row['region'], DEFAULT_INTENSITY)
    kg_co2    = (kwh * intensity) / 1000
    return round(kg_co2, 4)


def add_carbon_estimates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['carbon_kg'] = df.apply(estimate_carbon, axis=1)

    # Potential carbon saving if idle instances were stopped
    df['carbon_saving_kg'] = df.apply(
        lambda r: r['carbon_kg'] * 0.90 if r['status'] == 'idle' else 0.0,
        axis=1
    )
    return df