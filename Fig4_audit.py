# -*- coding: utf-8 -*-
"""Deep audit of Fig 4 (BAPC/Prophet backtest validation)."""
import pandas as pd
import numpy as np

CSV = "/Users/jinboru/Documents/pyplots/3. GBD/BAPC_YLDs_YLLs_output/backtest_results_2019_2023.csv"
bt = pd.read_csv(CSV)

print("=" * 80)
print("AUDIT 0 — Data inventory")
print("=" * 80)
print(f"  Total rows: {len(bt)}")
print(f"  Measures:   {sorted(bt['measure'].unique())}")
print(f"  Locations:  {sorted(bt['location'].unique())}")
print(f"  Sexes:      {sorted(bt['sex'].unique())}")
print(f"  Ages:       {len(bt['age'].unique())} groups")
print(f"  Years:      {sorted(bt['year'].unique())}")
print(f"  Cells/year: {len(bt) // len(bt['year'].unique())}")

print("\n" + "=" * 80)
print("AUDIT 1 — Sex double-counting risk (Both + Male + Female simultaneously?)")
print("=" * 80)
sex_counts = bt.groupby(['measure', 'location', 'year'])['sex'].nunique()
print(f"  Unique sex strata per (measure × location × year): "
      f"min={sex_counts.min()}  max={sex_counts.max()}  mode={sex_counts.mode().iloc[0]}")
sub = bt[(bt['measure'] == 'Deaths') & (bt['location'] == 'China') &
         (bt['age'] == '80-84 years') & (bt['year'] == 2023)]
print("\n  Example — China Deaths 80–84y 2023, across sex strata:")
print(sub[['sex', 'actual', 'predicted', 'pred_lower', 'pred_upper']].to_string(index=False))
print("  ⇒ If Both, Male, Female all present and simply averaged, that's")
print("    NOT double-counting arithmetically (it's a weighted centroid) but")
print("    also NOT epidemiologically meaningful without explicit weighting.")

print("\n" + "=" * 80)
print("AUDIT 2 — Aggregation method: are we averaging the CI bounds?")
print("=" * 80)
print("  Code line 75–80 groups by year and takes MEAN of pred_lower/pred_upper.")
print("  This is a NAÏVE aggregation — mean of CI bounds ≠ CI of mean.")
print("  Proper aggregation would require either:")
print("    (a) aggregate the point forecasts, then propagate SEs by pooling")
print("        (SE_pool = sqrt(Σ SE²)/n for independent cells), or")
print("    (b) compute coverage at cell level (already done in 'in_CI'), and")
print("        visualise cell-level CI bands as transparent envelopes.")

print("\n" + "=" * 80)
print("AUDIT 3 — MAPE amplification by small-denominator age groups")
print("=" * 80)
print(f"  {'Age':<14s} {'MAPE %':>8s}  {'mean actual (/100k)':>20s}  "
      f"{'N cells':>8s}")
for age in sorted(bt['age'].unique(),
                  key=lambda s: int(s.split('-')[0].replace('+', '').replace(' years', ''))):
    sub = bt[bt['age'] == age]
    print(f"  {age:<14s} {sub['pct_error'].mean():>8.2f}  "
          f"{sub['actual'].mean():>20.2f}  {len(sub):>8d}")
print("  ⇒ Expect MAPE ↑ as age ↓ (smaller actual → larger %-error amplification).")

print("\n" + "=" * 80)
print("AUDIT 4 — Coverage by age and by location")
print("=" * 80)
piv = bt.pivot_table(values='in_CI', index='age', columns='location',
                     aggfunc='mean') * 100
print(piv.round(1).to_string())
print("\n  By location & measure:")
piv2 = bt.pivot_table(values='in_CI', index='measure',
                      columns='location', aggfunc='mean') * 100
print(piv2.round(1).to_string())

print("\n" + "=" * 80)
print("AUDIT 5 — COVID-19 pandemic impact (2020–2022 vs 2019, 2023)")
print("=" * 80)
for meas in ['Deaths', 'YLLs', 'Incidence']:
    sub = bt[bt['measure'] == meas]
    t = sub.groupby('year').agg(MAPE=('pct_error', 'mean'),
                                 Cov=('in_CI', 'mean'))
    t['Cov'] = t['Cov'] * 100
    print(f"\n  {meas}:")
    print(t.round(2).to_string())

print("\n" + "=" * 80)
print("AUDIT 6 — Alternative error metrics (SMAPE, wMAPE)")
print("=" * 80)
print(f"  {'Measure':<12s} {'Loc':<7s} {'MAPE':>6s} {'SMAPE':>6s}  {'wMAPE':>6s}  "
      f"{'Cov%':>5s}")
for meas in bt['measure'].unique():
    for loc in ['China', 'G20']:
        s = bt[(bt['measure'] == meas) & (bt['location'] == loc)]
        if s.empty:
            continue
        mape = s['pct_error'].mean()
        smape = (2 * np.abs(s['predicted'] - s['actual']) /
                 (np.abs(s['predicted']) + np.abs(s['actual']) + 1e-12)).mean() * 100
        wmape = np.abs(s['predicted'] - s['actual']).sum() / \
                (np.abs(s['actual']).sum() + 1e-12) * 100
        cov = s['in_CI'].mean() * 100
        print(f"  {meas:<12s} {loc:<7s} {mape:>6.1f} {smape:>6.1f}  "
              f"{wmape:>6.1f}  {cov:>5.1f}")
print("  ⇒ MAPE > SMAPE ≈ wMAPE means MAPE is inflated by low-rate cells.")
print("    Publication-grade reporting should include both MAPE and wMAPE.")
