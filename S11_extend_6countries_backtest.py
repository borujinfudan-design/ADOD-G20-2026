# -*- coding: utf-8 -*-
"""S11 extension — Prophet back-test for the FIVE additional Fig-5 countries.

Stage 10 task 5D(i).  Original S11_Backtest_Summary.csv covers only China and
the G20 aggregate (12 cells = 6 measures × 2 locations).  Fig 5 plots six
countries, so the calibration claim "Prophet 95 % PI ≈ 40 % coverage" was
silently extrapolated to USA, Japan, UK, India and Brazil.

This script runs the same back-test design as `BAPC_backtest.py`
    train  = 1990-2018  per (measure × age),  fit Prophet (cps=0.05, 95 % PI)
    test   = 2019-2023  per (measure × age),  compare to GBD truth
on the five missing countries' age-stratified rates (40-95+, Both sex), and
appends the new (country × measure) summary rows to S11_Backtest_Summary.csv,
producing 7 locations × 6 measures = 42 cells (China, USA, Japan, UK, India,
Brazil, plus the existing G20 IHME aggregate row).

Outputs
-------
`补充材料/S11_Backtest_Summary.csv`            — extended in place, 42 rows
`补充材料/S11_backtest_cells_6countries.csv`   — full per-cell predictions
                                                  for transparency.

Cross-checks
------------
The per-cell MAPE / Coverage / MaxError summary uses the same formulas as the
original BAPC_backtest.py (mean of `pct_error`, mean of `in_CI` * 100, max of
`pct_error`), so values are directly comparable to the existing China and
G20 rows.
"""
import warnings, os, logging
warnings.filterwarnings('ignore')
logging.getLogger('prophet').setLevel(logging.ERROR)
logging.getLogger('cmdstanpy').setLevel(logging.ERROR)

import numpy as np
import pandas as pd
from prophet import Prophet

ROOT  = "/Users/jinboru/Documents/pyplots/3. GBD/投稿最终版"
SIX   = f"{ROOT}/01_GBD原始数据/6countries_all_measures_available.csv"
S11   = f"{ROOT}/13_正文图表_v2/补充材料/S11_Backtest_Summary.csv"
CELLS = f"{ROOT}/13_正文图表_v2/补充材料/S11_backtest_cells_6countries.csv"

COUNTRY_FULL2SHORT = {
    'United States of America': 'USA',
    'Japan': 'Japan',
    'United Kingdom': 'UK',
    'India': 'India',
    'Brazil': 'Brazil',
    'China': 'China',
}
MEASURE_MAP = {
    'Incidence': 'Incidence',
    'Prevalence': 'Prevalence',
    'Deaths': 'Deaths',
    'DALYs (Disability-Adjusted Life Years)': 'DALYs',
    'YLDs (Years Lived with Disability)': 'YLDs',
    'YLLs (Years of Life Lost)': 'YLLs',
}
AGE5 = ['40-44 years','45-49 years','50-54 years','55-59 years',
        '60-64 years','65-69 years','70-74 years','75-79 years',
        '80-84 years','85-89 years','90-94 years','95+ years']
MEAS_ORDER = ['Incidence', 'Prevalence', 'Deaths', 'DALYs', 'YLDs', 'YLLs']
LOC_ORDER  = ['China', 'USA', 'Japan', 'UK', 'India', 'Brazil', 'G20']


def prophet_backtest(series_yr_val, train_end=2018, horizon=5):
    train = series_yr_val[series_yr_val['year'] <= train_end]
    if len(train) < 15:
        return None
    pdf = train[['year', 'val']].rename(columns={'year': 'ds', 'val': 'y'})
    pdf['ds'] = pd.to_datetime(pdf['ds'], format='%Y')
    m = Prophet(yearly_seasonality=False, weekly_seasonality=False,
                daily_seasonality=False, changepoint_prior_scale=0.05,
                interval_width=0.95)
    m.fit(pdf)
    future = m.make_future_dataframe(periods=horizon, freq='YS')
    fc = m.predict(future)
    fc['year'] = fc['ds'].dt.year
    pred = fc[fc['year'] > train_end][['year', 'yhat', 'yhat_lower', 'yhat_upper']]
    return pred


def main():
    print("[1/3] loading age-specific 6-country GBD rates ...")
    six = pd.read_csv(SIX, low_memory=False)
    six['country']  = six['location_name'].map(COUNTRY_FULL2SHORT)
    six['measure']  = six['measure_name'].map(MEASURE_MAP)
    df = six[(six['country'].notna())
             & (six['measure'].isin(MEASURE_MAP.values()))
             & (six['sex_name'] == 'Both')
             & (six['age_name'].isin(AGE5))
             & (six['metric_name'] == 'Rate')
             ][['country', 'measure', 'age_name', 'year', 'val']].rename(
                 columns={'age_name': 'age'})
    print(f"   loaded {len(df):,} rows; {df['country'].nunique()} countries × "
          f"{df['measure'].nunique()} measures × {df['age'].nunique()} ages")

    print("[2/3] running Prophet backtest train≤2018 → predict 2019–2023 "
          "for 5 new countries × 6 measures × 12 ages = 360 fits "
          "(China already in original S11, re-run here for self-consistency) ...")
    cells = []
    target_countries = ['USA', 'Japan', 'UK', 'India', 'Brazil', 'China']
    n_total = len(target_countries) * len(MEASURE_MAP) * len(AGE5)
    n_done = 0
    for c in target_countries:
        for m_long, m_short in MEASURE_MAP.items():
            for age in AGE5:
                sub = df[(df.country == c) & (df.measure == m_short)
                         & (df.age == age)].sort_values('year')
                fc = prophet_backtest(sub)
                n_done += 1
                if fc is None:
                    continue
                actual = sub[sub['year'].between(2019, 2023)
                             ][['year', 'val']].rename(columns={'val': 'actual'})
                merged = pd.merge(fc, actual, on='year')
                for _, r in merged.iterrows():
                    a = float(r['actual'])
                    p = float(r['yhat'])
                    cells.append({
                        'country': c, 'measure': m_short, 'age': age,
                        'year': int(r['year']),
                        'actual': a, 'predicted': p,
                        'pred_lower': float(r['yhat_lower']),
                        'pred_upper': float(r['yhat_upper']),
                        'pct_error': abs(p - a) / max(a, 1e-12) * 100,
                        'in_CI': int(r['yhat_lower'] <= a <= r['yhat_upper']),
                    })
        print(f"   ... {c} done  ({n_done}/{n_total} fits)")

    cells = pd.DataFrame(cells)
    cells.to_csv(CELLS, index=False)
    print(f"   per-cell results saved → {CELLS.split('/')[-1]} "
          f"({len(cells):,} rows)")

    print("[3/3] summarizing per (measure × country) and merging into S11 ...")
    summary = []
    for c in target_countries:
        for m_short in MEASURE_MAP.values():
            sub = cells[(cells.country == c) & (cells.measure == m_short)]
            if len(sub) == 0:
                continue
            mape = sub['pct_error'].mean()
            cov  = sub['in_CI'].mean() * 100
            mxe  = sub['pct_error'].max()
            summary.append({
                'measure': m_short, 'location': c,
                'MAPE': f"{mape:.2f}%",
                'CI_Coverage': f"{cov:.0f}%",
                'Max_Error': f"{mxe:.2f}%",
            })
    new_rows = pd.DataFrame(summary)

    s11_orig = pd.read_csv(S11)
    # keep only the G20 aggregate from the original (China is re-derived
    # here from the 6-country age-stratified pipeline so it is internally
    # consistent with the new five rows)
    g20_only = s11_orig[s11_orig['location'] == 'G20'].copy()
    merged = pd.concat([new_rows, g20_only], ignore_index=True)
    # canonical row order = (measure, location)
    merged['m_ord'] = merged['measure'].map({m: i for i, m in enumerate(MEAS_ORDER)})
    merged['l_ord'] = merged['location'].map({l: i for i, l in enumerate(LOC_ORDER)})
    merged = merged.sort_values(['m_ord', 'l_ord']).drop(
        columns=['m_ord', 'l_ord']).reset_index(drop=True)
    merged.to_csv(S11, index=False)
    print(f"   S11 extended to {len(merged)} rows ({merged['location'].nunique()} "
          f"locations × {merged['measure'].nunique()} measures).")

    print("\nFinal S11 (extended):")
    with pd.option_context('display.width', 200, 'display.max_rows', 50):
        print(merged.to_string(index=False))


if __name__ == '__main__':
    main()
