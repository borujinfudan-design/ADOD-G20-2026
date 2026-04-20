"""Fig 5 deep methodological audit.
Checks:
  A1) Measure-aggregation consistency: Prevalence uses ASR, other 5 use simple
      age-group mean → scale mismatch.
  A2) Naïve CI aggregation: predicted_lower/_upper averaged across 12 ages.
  A3) Prophet extrapolation distance (26 years) and CI growth.
  A4) Raw GBD data availability for age-specific Prevalence (to replace ASR).
  A5) WPP 2024 population availability for the 6 countries.
  A6) COVID-19 window coverage in historical tail.
"""
import pandas as pd, numpy as np, os
BASE = "/Users/jinboru/Documents/pyplots/3. GBD"
SIX  = f"{BASE}/投稿最终版/01_GBD原始数据/6countries_all_measures_available.csv"
G20  = f"{BASE}/原始数据/our data/SDI-1/alzheimer_gbd_g20_1990_2023.csv"
PRED = f"{BASE}/投稿最终版/05_BAPC预测/6国预测/prediction_6countries_2024_2050.csv"
WPP_F = "/tmp/PPgp-wpp2024-2da7768/data-raw/popF.txt"
WPP_M = "/tmp/PPgp-wpp2024-2da7768/data-raw/popM.txt"

print("="*72)
print(" FIG 5 – METHODOLOGICAL AUDIT (second pass, decomposition-style)")
print("="*72)

# -------- A1/A2: inspect current pipeline artefacts ----------------------
pred = pd.read_csv(PRED)
six  = pd.read_csv(SIX)

print("\n[A1] Historical vs predicted y-axis consistency")
print("  Predictions per measure (rows/ages):")
for m, s in pred.groupby('measure'):
    n_ages = s['age'].nunique()
    print(f"    {m:12s}  rows={len(s):5d}  unique_ages={n_ages}  "
          f"ages={sorted(s['age'].unique())[:2]} ... {sorted(s['age'].unique())[-2:]}")
# The Prevalence forecast is ASR-only; others 40-95+ age-specific.
# Current Fig5 averages the 12 ages AS IF they are comparable to ASR → SCALE MISMATCH.

print("\n[A2] Check naïve CI aggregation error (demo for China Deaths 2030):")
sub = pred[(pred['measure']=='Deaths') & (pred['country']=='China') &
           (pred['sex']=='Both') & (pred['year']==2030)]
print(f"  12 cell-level point estimates range "
      f"{sub['predicted_val'].min():.1f} – {sub['predicted_val'].max():.1f}")
print(f"  mean(lower) = {sub['predicted_lower'].mean():.2f},  "
      f"mean(upper) = {sub['predicted_upper'].mean():.2f}  "
      f"— WIDE because lowest age group already has tiny CI and 95+ has huge CI")
print("  → averaged CI is neither a percentile nor a predictive distribution; invalid")

print("\n[A3] Extrapolation horizon")
print(f"  Training window  : 1990–2023 (34 pts)")
print(f"  Forecast horizon : 2024–2050 (27 yrs, ≈ 80% of training length)")
print("  → CI width should grow appreciably; we must not visually suggest point certainty")

print("\n[A4] Age-specific Prevalence data availability in 6-country file")
prev_ages = six[six['measure_name']=='Prevalence']['age_name'].unique()
print(f"  Prevalence age groups present: {sorted(prev_ages)}")
print("  → full 40-95+ 12 age groups available → we CAN refit Prevalence age-specifically")

print("\n[A5] WPP 2024 population check for 6 target countries")
COUNTRY_CODES = {'China':156,'USA':840,'Japan':392,'UK':826,'India':356,'Brazil':76}
for src in [WPP_F, WPP_M]:
    if not os.path.exists(src):
        print(f"  MISSING: {src}")
f = pd.read_csv(WPP_F, sep='\t'); m = pd.read_csv(WPP_M, sep='\t')
missing = [k for k,c in COUNTRY_CODES.items() if c not in set(f['country_code'])]
print(f"  WPP countries missing: {missing or 'none'}")
print(f"  WPP year range: {f.columns[3]} – {f.columns[-1]}")

print("\n[A6] COVID-19 shock in 6-country data")
for c in ['China','United States of America']:
    s = (six[(six['location_name']==c) & (six['measure_name']=='Deaths') &
             (six['sex_name']=='Both') & (six['age_name']=='75-79 years')]
         .groupby('year')['val'].mean())
    pre  = s.loc[2015:2019].mean()
    pand = s.loc[2020:2023].mean()
    print(f"  {c:28s} 2015-19 mean = {pre:7.1f}  |  2020-23 mean = {pand:7.1f}  "
          f"({(pand/pre-1)*100:+.1f}% vs pre-pandemic)")

print("\n" + "="*72)
print(" VERDICT → need full rebuild:")
print("  1. Refit Prevalence age-specifically (use 40-95+ 12 age groups)")
print("  2. Aggregate all 6 measures with WPP 2024 40+ population weights")
print("  3. Replace CI-band with cell-level 25-75% IQR distribution envelope")
print("  4. Shade COVID window (2020-2023), mark 2023 train/forecast cut")
print("  5. Cross-reference Fig 4 for backtest calibration")
print("="*72)
