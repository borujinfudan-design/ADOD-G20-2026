# -*- coding: utf-8 -*-
"""S16b — ARIMA central forecast 2024–2050 for 6 countries × 6 measures = 36 cells.

Stage 10 task 5C.  The main Fig 5 pipeline uses Prophet fitted per
(country × measure × age) and aggregated to crude₄₀₊ via WPP-2024 weights.
For PI-calibrated sensitivity (better 95 % CI coverage in S16) we additionally
fit ARIMA *directly on the WPP-weighted crude₄₀₊ series* (34 annual data
points, 1990-2023) per (country × measure), then forecast 2024-2050.

Why fit ARIMA at the aggregate level rather than per-age?
- ARIMA's strength is a parsimonious low-dimensional time-series model on
  one well-behaved series; it has no within-cell hierarchy benefit.
- The Prophet pipeline aggregates 12 age cells to crude₄₀₊ before reporting,
  so the ARIMA central trace overlaid on Fig 5 must also live at crude₄₀₊.
- This matches the level of comparison in S16 (China / G20 ASR series).

Outputs
-------
`补充材料/S16b_ARIMA_6countries_6measures.csv`
  6 measures × 6 countries × (34 hist + 27 forecast) = up to 2 196 rows
  Columns:
    measure, country, year, kind ∈ {'observed', 'forecast'},
    rate, lower (95 % CI lo), upper (95 % CI hi),
    arima_order  (p,d,q AIC-selected on 1990-2023)
"""
import warnings, os, logging
warnings.filterwarnings('ignore')
logging.getLogger('statsmodels').setLevel(logging.ERROR)

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

BASE  = "/Users/jinboru/Documents/pyplots/3. GBD"
SIX   = f"{BASE}/投稿最终版/01_GBD原始数据/6countries_all_measures_available.csv"
WPP_F = "/tmp/PPgp-wpp2024-2da7768/data-raw/popF.txt"
WPP_M = "/tmp/PPgp-wpp2024-2da7768/data-raw/popM.txt"
OUT   = f"{BASE}/投稿最终版/13_正文图表_v2/补充材料/S16b_ARIMA_6countries_6measures.csv"

COUNTRY_FULL2SHORT = {
    'China': 'China', 'United States of America': 'USA',
    'Japan': 'Japan', 'United Kingdom': 'UK',
    'India': 'India', 'Brazil': 'Brazil',
}
COUNTRY_CODE = {
    'China': 156, 'USA': 840, 'Japan': 392, 'UK': 826,
    'India': 356, 'Brazil': 76,
}
MEASURE_MAP = {
    'Deaths': 'Deaths',
    'DALYs (Disability-Adjusted Life Years)': 'DALYs',
    'Incidence': 'Incidence',
    'Prevalence': 'Prevalence',
    'YLDs (Years Lived with Disability)': 'YLDs',
    'YLLs (Years of Life Lost)': 'YLLs',
}
AGE5 = ['40-44 years','45-49 years','50-54 years','55-59 years',
        '60-64 years','65-69 years','70-74 years','75-79 years',
        '80-84 years','85-89 years','90-94 years','95+ years']
AGE2WPP = {
    '40-44 years': list(range(40,45)),  '45-49 years': list(range(45,50)),
    '50-54 years': list(range(50,55)),  '55-59 years': list(range(55,60)),
    '60-64 years': list(range(60,65)),  '65-69 years': list(range(65,70)),
    '70-74 years': list(range(70,75)),  '75-79 years': list(range(75,80)),
    '80-84 years': list(range(80,85)),  '85-89 years': list(range(85,90)),
    '90-94 years': list(range(90,95)),  '95+ years'  : list(range(95,101)),
}
FIG_MEASURES = ['Incidence','Prevalence','Deaths','DALYs','YLDs','YLLs']
ARIMA_ORDERS = [(1,1,1),(0,1,1),(1,1,0),(2,1,1),(1,2,1),(0,2,1),(2,1,0),(0,1,2)]


def wpp_age_pop(f_pop, m_pop, code, year):
    fy = f_pop[f_pop['country_code'] == code][['age', str(year)]]
    my = m_pop[m_pop['country_code'] == code][['age', str(year)]]
    fs = fy.set_index('age')[str(year)]
    ms = my.set_index('age')[str(year)]
    joint = fs.add(ms, fill_value=0)
    out = {}
    for label, ages in AGE2WPP.items():
        out[label] = float(sum(joint.get(a, 0) for a in ages))
    return pd.Series(out)


def fit_arima(series_yr_val):
    """Return (best_model, best_order). 1990-2023 series → 27-step ahead."""
    s = series_yr_val.set_index('year').sort_index()['val'].astype(float)
    if len(s) < 20:
        return None, None
    best_aic, best_mod, best_ord = np.inf, None, None
    for od in ARIMA_ORDERS:
        try:
            m = ARIMA(s.values, order=od).fit()
            if np.isfinite(m.aic) and m.aic < best_aic:
                best_aic, best_mod, best_ord = m.aic, m, od
        except Exception:
            continue
    return best_mod, best_ord


def main():
    print("[1/4] WPP weights ...")
    f_pop = pd.read_csv(WPP_F, sep='\t')
    m_pop = pd.read_csv(WPP_M, sep='\t')
    weights = {}
    for c_short, code in COUNTRY_CODE.items():
        for yr in range(1990, 2024):
            weights[(c_short, yr)] = wpp_age_pop(f_pop, m_pop, code, yr)

    print("[2/4] historical age-specific rates ...")
    six = pd.read_csv(SIX, low_memory=False)
    six['country']       = six['location_name'].map(COUNTRY_FULL2SHORT)
    six['measure_short'] = six['measure_name'].map(MEASURE_MAP)
    hist_age = six[
        (six['country'].notna())
        & (six['measure_short'].isin(FIG_MEASURES))
        & (six['sex_name'] == 'Both')
        & (six['age_name'].isin(AGE5))
        & (six['metric_name'] == 'Rate')
    ][['country','measure_short','age_name','year','val']].rename(
        columns={'age_name': 'age', 'measure_short': 'measure'})

    print("[3/4] WPP-weighted crude40+ historical series ...")
    hist_rows = []
    for (meas, c, yr), g in hist_age.groupby(['measure', 'country', 'year']):
        vals = g.set_index('age')['val']
        w = weights[(c, yr)].reindex(vals.index).fillna(0)
        if w.sum() == 0:
            continue
        hist_rows.append({
            'measure': meas, 'country': c, 'year': int(yr),
            'rate': float((vals * w).sum() / w.sum()),
        })
    hist = pd.DataFrame(hist_rows)

    print("[4/4] ARIMA fits + 27-year forecasts (36 cells) ...")
    out_rows = []
    diag_rows = []
    for meas in FIG_MEASURES:
        for c in COUNTRY_CODE.keys():
            s = hist[(hist['measure'] == meas) & (hist['country'] == c)
                     ][['year', 'rate']].rename(columns={'rate': 'val'})
            if len(s) < 20:
                continue
            mod, ord_ = fit_arima(s)
            if mod is None:
                continue
            for _, row in s.iterrows():
                out_rows.append({
                    'measure': meas, 'country': c,
                    'year': int(row['year']),
                    'kind': 'observed',
                    'rate': float(row['val']),
                    'lower': np.nan, 'upper': np.nan,
                    'arima_order': str(ord_),
                })
            fc = mod.get_forecast(steps=27)
            mean = fc.predicted_mean
            ci   = fc.conf_int(alpha=0.05)
            for i, yr in enumerate(range(2024, 2051)):
                out_rows.append({
                    'measure': meas, 'country': c, 'year': yr,
                    'kind': 'forecast',
                    'rate':  float(mean[i]),
                    'lower': float(max(0.0, ci[i, 0])),
                    'upper': float(ci[i, 1]),
                    'arima_order': str(ord_),
                })
            diag_rows.append({
                'measure': meas, 'country': c, 'arima_order': str(ord_),
                'aic': float(mod.aic),
                'rate_2023_obs': float(s.iloc[-1]['val']),
                'rate_2024_forecast': float(mean[0]),
                'rate_2050_forecast': float(mean[-1]),
            })

    out = pd.DataFrame(out_rows)
    out['scale'] = 'crude40+'
    out = out[['measure', 'country', 'year', 'kind', 'rate',
               'lower', 'upper', 'arima_order', 'scale']]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"\n  → wrote {OUT.split('/')[-1]}  ({len(out):,} rows; "
          f"{len(diag_rows)}/36 cells)")

    diag = pd.DataFrame(diag_rows)
    print("\n2050 forecast (crude40+ per 100k) by ARIMA, 6×6 = 36 cells:")
    pivot = diag.pivot(index='measure', columns='country',
                       values='rate_2050_forecast').reindex(
                           index=FIG_MEASURES,
                           columns=list(COUNTRY_CODE.keys()))
    with pd.option_context('display.float_format', '{:8.1f}'.format,
                           'display.width', 200):
        print(pivot.to_string())
    print("\nARIMA orders selected (AIC):")
    pivot_ord = diag.pivot(index='measure', columns='country',
                           values='arima_order').reindex(
                               index=FIG_MEASURES,
                               columns=list(COUNTRY_CODE.keys()))
    print(pivot_ord.to_string())


if __name__ == '__main__':
    main()
