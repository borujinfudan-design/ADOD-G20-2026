"""
B10 — ARIMA vs. Prophet backtesting comparison
For each (measure × country) aggregate ASMR/ASDR we:
  1. Fit ARIMA on 1990-2015 ASR
  2. Forecast 2016-2023 (8-year horizon)
  3. Compute MAPE, CI coverage vs held-out truth
  4. Compare to Prophet S11 backtest results
Output: S16_ARIMA_vs_Prophet.csv
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, os
from statsmodels.tsa.arima.model import ARIMA

ROOT = "/Users/jinboru/Documents/pyplots/3. GBD/投稿最终版"
DATA = f"{ROOT}/01_GBD原始数据/alzheimer_gbd_g20_1990_2023.csv"
S11 = f"{ROOT}/13_正文图表_v2/补充材料/S11_Backtest_Summary.csv"
OUT = f"{ROOT}/13_正文图表_v2/补充材料/S16_ARIMA_vs_Prophet.csv"

TARGET_MEASURES = ['Deaths', 'DALYs (Disability-Adjusted Life Years)']
TARGET_COUNTRIES = ['China','United States of America','Japan','United Kingdom',
                    'India','Brazil']

def fit_arima_backtest(series_yr_val):
    series = series_yr_val.set_index('year').sort_index()['val']
    train = series.loc[:2015]
    test  = series.loc[2016:2023]
    if len(train) < 15 or len(test) < 4: return None
    best_aic, best_mod = np.inf, None
    for p,d,q in [(1,1,1),(0,1,1),(1,1,0),(2,1,1),(1,2,1),(0,2,1)]:
        try:
            m = ARIMA(train.values, order=(p,d,q)).fit()
            if m.aic < best_aic:
                best_aic, best_mod, best_ord = m.aic, m, (p,d,q)
        except Exception: continue
    if best_mod is None: return None
    fc = best_mod.get_forecast(steps=len(test))
    mean = fc.predicted_mean
    ci = fc.conf_int(alpha=0.05)
    lo, hi = ci[:,0], ci[:,1]
    truth = test.values
    mape = np.mean(np.abs((mean-truth)/truth))*100
    max_err = np.max(np.abs((mean-truth)/truth))*100
    cov = np.mean((truth>=lo)&(truth<=hi))*100
    return dict(order=str(best_ord), mape_pct=mape, max_err_pct=max_err,
                ci_coverage_pct=cov, n_test=len(test))


def main():
    df = pd.read_csv(DATA)
    df = df[df.metric_name=='Rate']
    df = df[df.age_name=='Age-standardized']
    df = df[df.sex_name=='Both']
    rows = []
    for meas in TARGET_MEASURES:
        for loc in TARGET_COUNTRIES + ['G20']:
            if loc == 'G20':
                # Approximate G20 as mean across countries
                sub = df[df.measure_name==meas]
                agg = sub.groupby('year')['val'].mean().reset_index()
                r = fit_arima_backtest(agg)
            else:
                sub = df[(df.measure_name==meas)&(df.location_name==loc)]
                r = fit_arima_backtest(sub)
            if r is None: continue
            r.update(measure='Deaths' if meas=='Deaths' else 'DALYs', location=loc)
            rows.append(r)
    res = pd.DataFrame(rows)

    # Merge Prophet results (S11)
    s11 = pd.read_csv(S11)
    s11['MAPE_n'] = s11['MAPE'].str.rstrip('%').astype(float)
    s11['CI_n']   = s11['CI_Coverage'].str.rstrip('%').astype(float)
    s11['MAX_n']  = s11['Max_Error'].str.rstrip('%').astype(float)
    cmp = res.merge(s11, on=['measure','location'], how='left')
    cmp = cmp.rename(columns={
        'mape_pct':'ARIMA_MAPE_pct',
        'ci_coverage_pct':'ARIMA_CIcov_pct',
        'max_err_pct':'ARIMA_MaxErr_pct',
        'MAPE_n':'Prophet_MAPE_pct',
        'CI_n':'Prophet_CIcov_pct',
        'MAX_n':'Prophet_MaxErr_pct'})
    cmp['winner_MAPE'] = np.where(cmp['ARIMA_MAPE_pct']<cmp['Prophet_MAPE_pct'],
                                   'ARIMA', 'Prophet')
    cmp = cmp[['measure','location','order','n_test','ARIMA_MAPE_pct',
               'ARIMA_MaxErr_pct','ARIMA_CIcov_pct','Prophet_MAPE_pct',
               'Prophet_MaxErr_pct','Prophet_CIcov_pct','winner_MAPE']]
    cmp.to_csv(OUT, index=False)
    print(f"Wrote: {OUT}")
    print(cmp.to_string(index=False))


if __name__ == '__main__':
    main()
