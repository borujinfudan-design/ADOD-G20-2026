# -*- coding: utf-8 -*-
"""Regenerate Fig5 (6-country prediction) as 2×3 with Prevalence added.
- For Prevalence: use SDI-1 age-standardized data (1990-2023, 34 yr) + Prophet forecast.
- For other 5 measures (Deaths, DALYs, Incidence, YLDs, YLLs): reuse existing predictions
  aggregated across age groups (as original Fig5 did).
"""
import warnings
warnings.filterwarnings('ignore')
import logging
logging.getLogger('prophet').setLevel(logging.WARNING)
logging.getLogger('cmdstanpy').setLevel(logging.WARNING)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from prophet import Prophet
import os

BASE = "/Users/jinboru/Documents/pyplots/3. GBD/投稿最终版"
SIX_DATA = f"{BASE}/01_GBD原始数据/6countries_all_measures_available.csv"
G20_ASR = "/Users/jinboru/Documents/pyplots/3. GBD/原始数据/our data/SDI-1/alzheimer_gbd_g20_1990_2023.csv"
PRED_FILE = f"{BASE}/05_BAPC预测/6国预测/prediction_6countries_2024_2050.csv"
OUT_DIR = f"{BASE}/13_正文图表_v2"

COUNTRY_SHORT = {
    'China': 'China', 'United States of America': 'USA',
    'Japan': 'Japan', 'United Kingdom': 'UK',
    'India': 'India', 'Brazil': 'Brazil',
}
MEASURE_MAP = {
    'Deaths': 'Deaths',
    'DALYs (Disability-Adjusted Life Years)': 'DALYs',
    'Incidence': 'Incidence',
    'Prevalence': 'Prevalence',
    'YLDs (Years Lived with Disability)': 'YLDs',
    'YLLs (Years of Life Lost)': 'YLLs',
}
AGE_5YR = ['40-44 years', '45-49 years', '50-54 years', '55-59 years',
           '60-64 years', '65-69 years', '70-74 years', '75-79 years',
           '80-84 years', '85-89 years', '90-94 years', '95+ years']
COLORS = {'China': '#E41A1C', 'USA': '#377EB8', 'Japan': '#4DAF4A',
          'UK': '#984EA3', 'India': '#FF7F00', 'Brazil': '#A65628'}


def prophet_forecast(series, years_ahead=27):
    if len(series) < 15:
        return None
    pdf = series[['year', 'val']].rename(columns={'year': 'ds', 'val': 'y'})
    pdf['ds'] = pd.to_datetime(pdf['ds'], format='%Y')
    m = Prophet(yearly_seasonality=False, weekly_seasonality=False,
                daily_seasonality=False, changepoint_prior_scale=0.05,
                interval_width=0.95)
    m.fit(pdf)
    try:
        future = m.make_future_dataframe(periods=years_ahead, freq='YS')
    except Exception:
        future = m.make_future_dataframe(periods=years_ahead, freq='Y')
    fc = m.predict(future)
    fc['year'] = fc['ds'].dt.year
    return fc[['year', 'yhat', 'yhat_lower', 'yhat_upper']]


# ===== Historical data =====
# Age-avg rates for 5 non-Prevalence measures
six_df = pd.read_csv(SIX_DATA)
six_df = six_df[six_df['age_name'].isin(AGE_5YR)]
six_df['country'] = six_df['location_name'].map(COUNTRY_SHORT)
six_df['measure_short'] = six_df['measure_name'].map(MEASURE_MAP)
six_df = six_df[six_df['country'].notna() & six_df['measure_short'].notna()]

# ASR for Prevalence from G20 SDI-1 file
g20_df = pd.read_csv(G20_ASR)
g20_df = g20_df[(g20_df['age_name'] == 'Age-standardized') &
                (g20_df['measure_name'] == 'Prevalence') &
                (g20_df['sex_name'] == 'Both') &
                (g20_df['metric_name'] == 'Rate')]
g20_df['country'] = g20_df['location_name'].map(COUNTRY_SHORT)
g20_df = g20_df[g20_df['country'].notna()][['country', 'year', 'val']]

print(f"Prevalence ASR rows: {len(g20_df)}, countries: {g20_df['country'].nunique()}")

# ===== Predictions =====
existing_pred = pd.read_csv(PRED_FILE)
existing_pred = existing_pred[existing_pred['measure'] != 'Prevalence']

# Prevalence prediction from ASR
prev_preds = []
for country_short in COUNTRY_SHORT.values():
    sub = g20_df[g20_df['country'] == country_short].sort_values('year')
    fc = prophet_forecast(sub)
    if fc is not None:
        pred = fc[fc['year'] > 2023].copy()
        pred['measure'] = 'Prevalence'
        pred['country'] = country_short
        pred['sex'] = 'Both'
        pred['age'] = 'Age-standardized'
        pred = pred.rename(columns={'yhat': 'predicted_val',
                                     'yhat_lower': 'predicted_lower',
                                     'yhat_upper': 'predicted_upper'})
        prev_preds.append(pred[['measure', 'country', 'sex', 'age', 'year',
                                 'predicted_val', 'predicted_lower', 'predicted_upper']])
new_prev = pd.concat(prev_preds, ignore_index=True)
print(f"Prevalence predictions: {len(new_prev)} rows")

merged = pd.concat([existing_pred, new_prev], ignore_index=True)
merged.to_csv(PRED_FILE, index=False)
print(f"Total predictions now: {len(merged)}, measures: {sorted(merged['measure'].unique())}")

# ===== Plot =====
plt.rcParams.update({'font.family': 'Arial', 'font.size': 9,
                      'axes.linewidth': 0.6, 'figure.dpi': 300,
                      'savefig.dpi': 300, 'savefig.bbox': 'tight'})

fig_measures = ['Incidence', 'Prevalence', 'Deaths', 'DALYs', 'YLDs', 'YLLs']

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.subplots_adjust(hspace=0.30, wspace=0.25, top=0.92)
fig.suptitle('Projected ADOD Burden in 6 Countries (1990–2050)\n'
             'Solid: Historical (GBD 2023)  |  Dashed: Predicted (Prophet)',
             fontsize=13, fontweight='bold', y=0.97)

for idx, measure in enumerate(fig_measures):
    row, col = divmod(idx, 3)
    ax = axes[row][col]
    for c_full, c_short in COUNTRY_SHORT.items():
        if measure == 'Prevalence':
            hist = g20_df[g20_df['country'] == c_short].groupby('year')['val'].mean().reset_index()
        else:
            hist = six_df[(six_df['measure_short'] == measure) &
                          (six_df['country'] == c_short) &
                          (six_df['sex_name'] == 'Both')].groupby('year')['val'].mean().reset_index()
        pred = merged[(merged['measure'] == measure) &
                      (merged['country'] == c_short) &
                      (merged['sex'] == 'Both')].groupby('year').agg(
            predicted_val=('predicted_val', 'mean'),
            predicted_lower=('predicted_lower', 'mean'),
            predicted_upper=('predicted_upper', 'mean'),
        ).reset_index()
        if len(hist) > 0:
            ax.plot(hist['year'], hist['val'], color=COLORS[c_short],
                    linewidth=1.5, label=c_short, zorder=3)
        if len(pred) > 0:
            ax.plot(pred['year'], pred['predicted_val'], color=COLORS[c_short],
                    linewidth=1.5, linestyle='--', zorder=3)
            ax.fill_between(pred['year'], pred['predicted_lower'],
                             pred['predicted_upper'], color=COLORS[c_short],
                             alpha=0.12, zorder=1)
    ax.axvline(x=2023, color='gray', linewidth=0.7, linestyle=':', alpha=0.7)
    ax.set_title(measure + (' (ASR)' if measure == 'Prevalence' else ''),
                 fontsize=11, fontweight='bold', pad=6)
    ax.set_xlabel('Year', fontsize=9)
    if col == 0:
        ax.set_ylabel('Rate per 100,000', fontsize=9)
    if idx == 0:
        ax.legend(fontsize=7, loc='upper left', ncol=2, framealpha=0.9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_facecolor('#FAFAFA')
    ax.grid(True, axis='y', color='white', linewidth=0.8, zorder=0)
    ax.text(-0.06, 1.05, chr(65 + idx), transform=ax.transAxes,
            fontsize=14, fontweight='bold', va='top')

for fmt in ['png', 'tiff']:
    out_path = os.path.join(OUT_DIR, f'Fig5_6countries_Prediction.{fmt}')
    fig.savefig(out_path, format=fmt, dpi=300, facecolor='white')
    print(f"Saved: {out_path}")
plt.close()
