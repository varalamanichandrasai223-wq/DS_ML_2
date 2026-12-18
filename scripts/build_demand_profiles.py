from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'reports'
FIGURES = REPORTS / 'figures'
OUTPUT = ROOT / 'datasets' / 'processed' / 'demand'
BASE_DEMAND = 400.0


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    traffic = pd.read_csv(REPORTS / 'training_traffic_patterns.csv')
    required = {'date', 'day_type', 'interval', 'mean_volume_per_detector'}
    if not required.issubset(traffic.columns):
        raise ValueError('Missing traffic profile columns')
    traffic['date'] = pd.to_datetime(traffic['date'], errors='raise')
    expected = set(pd.date_range('2026-11-01', '2026-11-20'))
    if set(traffic['date']) != expected:
        raise ValueError('Expected exactly the 20 training dates')
    if traffic.duplicated(['date', 'interval']).any():
        raise ValueError('Duplicate daily intervals')
    for date, group in traffic.groupby('date'):
        if set(group['interval']) != set(range(96)):
            raise ValueError(f'Invalid intervals: {date}')
        kind = 'Weekend' if date.day_of_week >= 5 else 'Weekday'
        if not group['day_type'].eq(kind).all():
            raise ValueError(f'Incorrect day type: {date}')
    values = traffic['mean_volume_per_detector'].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Invalid observed volumes')
    profile = (traffic.groupby(['day_type', 'interval'])['mean_volume_per_detector']
               .agg(['mean', 'std', 'count']).reset_index()
               .rename(columns={'mean':'mean_observed_volume', 'std':'observed_volume_std', 'count':'sample_days'}))
    reference = float(profile.loc[profile['day_type'].eq('Weekday'), 'mean_observed_volume'].mean())
    if not np.isfinite(reference) or reference <= 0:
        raise ValueError('Invalid reference volume')
    profile['demand_multiplier'] = profile['mean_observed_volume'] / reference
    profile['demand_veh_per_hour_per_route'] = BASE_DEMAND * profile['demand_multiplier']
    profile['expected_vehicles_per_15min_per_route'] = profile['demand_veh_per_hour_per_route'] / 4
    profile['arrival_probability_per_second'] = profile['demand_veh_per_hour_per_route'] / 3600
    if not profile['arrival_probability_per_second'].between(0, 1).all():
        raise ValueError('Demand exceeds Bernoulli model limits')
    profile['start_second'] = profile['interval'] * 900
    profile['end_second'] = profile['start_second'] + 900
    profile['time'] = profile['interval'].apply(lambda i: f'{int(i)//4:02d}:{int(i)%4*15:02d}')
    profile['source'] = 'SCATS training-derived normalized profile'
    summary = {'base_demand_veh_per_hour_per_route': BASE_DEMAND,
               'reference_weekday_detector_volume': reference,
               'interval_duration_seconds': 900, 'source_split': 'train',
               'physical_detector_mapping': False, 'profiles': {}}
    plt.figure(figsize=(13, 6))
    for day_type in ['Weekday', 'Weekend']:
        data = profile[profile['day_type'].eq(day_type)].sort_values('interval')
        name = day_type.lower()
        data.to_csv(OUTPUT / f'{name}_demand.csv', index=False)
        data.to_parquet(OUTPUT / f'{name}_demand.parquet', compression='zstd', index=False)
        rate = data['demand_veh_per_hour_per_route']
        peak = data.loc[rate.idxmax()]
        summary['profiles'][name] = {'intervals': len(data), 'peak_time': str(peak['time']),
            'peak_demand_veh_per_hour_per_route': round(float(rate.max()), 3),
            'mean_demand_veh_per_hour_per_route': round(float(rate.mean()), 3),
            'minimum_demand_veh_per_hour_per_route': round(float(rate.min()), 3),
            'expected_daily_vehicles_per_route': round(float(data['expected_vehicles_per_15min_per_route'].sum()), 3)}
        plt.plot(data['interval']/4, rate, linewidth=2.5, label=day_type)
        print(f'Generated: {name}_demand.csv and {name}_demand.parquet')
    plt.axhline(BASE_DEMAND, linestyle='--', color='gray', label='Synthetic baseline')
    plt.title('EcoTwin - SCATS-Informed Dynamic Demand')
    plt.xlabel('Hour of day')
    plt.ylabel('Modelled vehicles/hour/route')
    plt.xticks(range(0, 25, 2))
    plt.xlim(0, 24)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES / '07_dynamic_demand_profiles.png', dpi=300, bbox_inches='tight')
    plt.close()
    (REPORTS / 'demand_profile_summary.json').write_text(json.dumps(summary, indent=4), encoding='utf-8')
    print(json.dumps(summary, indent=4))
    print('Demand profiles generated successfully.')


if __name__ == '__main__':
    main()
