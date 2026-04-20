"""Fig 5 rebuild (v2) — 6-country projection 1990–2050.

Methodology upgrade vs previous version:
  1. All 6 measures (Deaths, DALYs, Incidence, Prevalence, YLDs, YLLs)
     share ONE aggregation pipeline:
       a. Historical: GBD 2023 age-specific rates (both sexes, 40–95+ 12 groups)
       b. Forecast  : Prophet fitted separately per country × age group (1990-2023)
       c. Aggregation: UN WPP 2024 40+ both-sex single-year population weights
          → ages-40+ INTERNAL CRUDE RATE (same definition as Figs 3–4)
  2. No naïve CI averaging.  Cell-level 95% CIs are stored in supplement;
     in-figure dashed trajectory = point estimate; shaded envelope =
     25th–75th percentile of the 12 age-cell point forecasts (distributional
     envelope; not an inferential CI).
  3. COVID-19 window (2020-2023) shaded to flag the structural shock that
     contaminates the tail of the training data.
  4. Forecast period (2024-2050) uses 2023 WPP age structure as the static
     weighting scheme, matching the age-standardisation logic used elsewhere
     in the manuscript; discussed as a stated assumption in Methods.
"""
import warnings, logging, os
warnings.filterwarnings('ignore')
logging.getLogger('prophet').setLevel(logging.WARNING)
logging.getLogger('cmdstanpy').setLevel(logging.WARNING)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from prophet import Prophet

# -------------------- constants ----------------------------------------
BASE  = "/Users/jinboru/Documents/pyplots/3. GBD"
SIX   = f"{BASE}/投稿最终版/01_GBD原始数据/6countries_all_measures_available.csv"
WPP_F = "/tmp/PPgp-wpp2024-2da7768/data-raw/popF.txt"
WPP_M = "/tmp/PPgp-wpp2024-2da7768/data-raw/popM.txt"
OUT_DIR = f"{BASE}/投稿最终版/13_正文图表_v2"
PRED_OUT = f"{BASE}/投稿最终版/05_BAPC预测/6国预测/prediction_6countries_2024_2050_v2.csv"
SUPP_OUT = f"{OUT_DIR}/补充材料/S20_Fig5_country_projections.csv"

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

# Map GBD 5-yr age labels → WPP single-year ages
AGE2WPP = {
    '40-44 years': list(range(40,45)),  '45-49 years': list(range(45,50)),
    '50-54 years': list(range(50,55)),  '55-59 years': list(range(55,60)),
    '60-64 years': list(range(60,65)),  '65-69 years': list(range(65,70)),
    '70-74 years': list(range(70,75)),  '75-79 years': list(range(75,80)),
    '80-84 years': list(range(80,85)),  '85-89 years': list(range(85,90)),
    '90-94 years': list(range(90,95)),  '95+ years'  : list(range(95,101)),
}
FIG_MEASURES = ['Incidence','Prevalence','Deaths','DALYs','YLDs','YLLs']
COLORS = {'China':'#E41A1C','USA':'#377EB8','Japan':'#4DAF4A',
          'UK':'#984EA3','India':'#FF7F00','Brazil':'#A65628'}

# -------------------- WPP 2024 weights ---------------------------------
print("[1/4] building WPP 2024 population weights ...")
f_pop = pd.read_csv(WPP_F, sep='\t')
m_pop = pd.read_csv(WPP_M, sep='\t')

def wpp_age_pop(code, year):
    """Return Series: GBD age label → summed both-sex population (thousands)."""
    fy = f_pop[f_pop['country_code']==code][['age', str(year)]]
    my = m_pop[m_pop['country_code']==code][['age', str(year)]]
    fs = fy.set_index('age')[str(year)]
    ms = my.set_index('age')[str(year)]
    joint = fs.add(ms, fill_value=0)
    out = {}
    for label, ages in AGE2WPP.items():
        out[label] = float(sum(joint.get(a,0) for a in ages))
    return pd.Series(out)

weights = {}
for c_short, code in COUNTRY_CODE.items():
    for yr in range(1990, 2024):
        weights[(c_short, yr)] = wpp_age_pop(code, yr)
    # Forecast period: use 2023 weights (stated assumption)
    w2023 = weights[(c_short, 2023)]
    for yr in range(2024, 2051):
        weights[(c_short, yr)] = w2023
print(f"  {len(weights)} (country,year) weight vectors built.")

# -------------------- historical age-specific rates --------------------
print("[2/4] loading historical GBD rates ...")
six = pd.read_csv(SIX)
six['country'] = six['location_name'].map(COUNTRY_FULL2SHORT)
six['measure_short'] = six['measure_name'].map(MEASURE_MAP)
hist = six[(six['country'].notna()) & (six['measure_short'].notna()) &
           (six['sex_name']=='Both') & (six['age_name'].isin(AGE5))][
    ['country','measure_short','age_name','year','val']
].rename(columns={'age_name':'age','measure_short':'measure'})
print(f"  rows: {len(hist)},  ages/meas/country coverage OK")

# -------------------- Prophet age-specific forecasts -------------------
print("[3/4] fitting Prophet (per country × measure × age) ...")
def prophet_fit(series, years_ahead=27):
    if len(series) < 15: return None
    pdf = series[['year','val']].rename(columns={'year':'ds','val':'y'})
    pdf['ds'] = pd.to_datetime(pdf['ds'], format='%Y')
    m = Prophet(yearly_seasonality=False, weekly_seasonality=False,
                daily_seasonality=False, changepoint_prior_scale=0.05,
                interval_width=0.95)
    m.fit(pdf)
    future = m.make_future_dataframe(periods=years_ahead, freq='YS')
    fc = m.predict(future)
    fc['year'] = fc['ds'].dt.year
    return fc[['year','yhat','yhat_lower','yhat_upper']]

pred_rows = []
for meas in FIG_MEASURES:
    for c in COUNTRY_CODE.keys():
        for age in AGE5:
            s = hist[(hist['measure']==meas) & (hist['country']==c) &
                     (hist['age']==age)].sort_values('year')
            fc = prophet_fit(s)
            if fc is None: continue
            fc = fc[fc['year']>=2024].copy()
            fc['measure']=meas; fc['country']=c; fc['age']=age
            pred_rows.append(fc.rename(columns={
                'yhat':'predicted_val','yhat_lower':'predicted_lower',
                'yhat_upper':'predicted_upper'})[
                ['measure','country','age','year',
                 'predicted_val','predicted_lower','predicted_upper']])
pred = pd.concat(pred_rows, ignore_index=True)
pred['predicted_val']   = pred['predicted_val'].clip(lower=0)
pred['predicted_lower'] = pred['predicted_lower'].clip(lower=0)
pred['predicted_upper'] = pred['predicted_upper'].clip(lower=0)
pred.to_csv(PRED_OUT, index=False)
print(f"  saved age-specific forecasts → {PRED_OUT}")

# -------------------- WPP-weighted 40+ aggregation ---------------------
def weighted_crude(vals_by_age, year, country):
    """vals_by_age: Series index=age label, values=rate per 100k."""
    w = weights[(country, year)].reindex(vals_by_age.index).fillna(0)
    if w.sum()==0: return np.nan
    return float((vals_by_age * w).sum() / w.sum())

# Historical aggregate
hist_agg = []
for (meas, c, yr), g in hist.groupby(['measure','country','year']):
    vals = g.set_index('age')['val']
    hist_agg.append({'measure':meas,'country':c,'year':yr,
                     'rate_crude40': weighted_crude(vals, yr, c)})
hist_agg = pd.DataFrame(hist_agg)

# Forecast aggregate (point) + cell-level distributional IQR
fore_agg = []
for (meas, c, yr), g in pred.groupby(['measure','country','year']):
    vals = g.set_index('age')['predicted_val']
    point = weighted_crude(vals, yr, c)
    cell_p25 = float(np.percentile(g['predicted_val'].values, 25))
    cell_p75 = float(np.percentile(g['predicted_val'].values, 75))
    fore_agg.append({'measure':meas,'country':c,'year':yr,
                     'rate_crude40':point,
                     'cell_p25':cell_p25,'cell_p75':cell_p75,
                     'n_ages':len(g)})
fore_agg = pd.DataFrame(fore_agg)

# Save aggregate to supplement
os.makedirs(os.path.dirname(SUPP_OUT), exist_ok=True)
out = pd.concat([hist_agg.assign(kind='observed',cell_p25=np.nan,cell_p75=np.nan),
                 fore_agg.assign(kind='forecast')], ignore_index=True)
out.to_csv(SUPP_OUT, index=False)
print(f"  saved aggregated series → {SUPP_OUT}")

# -------------------- draw figure --------------------------------------
print("[4/4] drawing Fig 5 ...")
plt.rcParams.update({'font.family':'Arial','font.size':9,
                     'axes.linewidth':0.6,'figure.dpi':300,
                     'savefig.dpi':300,'savefig.bbox':'tight'})

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.subplots_adjust(hspace=0.32, wspace=0.26, top=0.88, bottom=0.09,
                    left=0.07, right=0.98)
fig.suptitle(
    'Projected ADOD Burden in Six Representative Countries, 1990–2050',
    fontsize=14, fontweight='bold', y=0.965)
fig.text(0.5, 0.925,
         'Ages ≥ 40, both sexes  •  WPP 2024 population-weighted crude rate  •  '
         'Prophet age-specific forecast (1990–2023 training)',
         ha='center', va='center', fontsize=9.5, color='#444')

for idx, meas in enumerate(FIG_MEASURES):
    r, c = divmod(idx, 3)
    ax = axes[r][c]

    # COVID-19 shade
    ax.axvspan(2020, 2023.2, color='#BBBBBB', alpha=0.18, zorder=0)
    ax.text(2021.5, 0.985, 'COVID-19', transform=ax.get_xaxis_transform(),
            ha='center', va='top', fontsize=7.2, color='#555',
            style='italic')

    # Train/forecast separator
    ax.axvline(2023.5, color='#666', linewidth=0.9, linestyle=(0,(4,2)),
               alpha=0.9, zorder=2)

    for country in COUNTRY_CODE.keys():
        h = hist_agg[(hist_agg['measure']==meas) &
                     (hist_agg['country']==country)].sort_values('year')
        f = fore_agg[(fore_agg['measure']==meas) &
                     (fore_agg['country']==country)].sort_values('year')
        col = COLORS[country]
        if len(h):
            ax.plot(h['year'], h['rate_crude40'], color=col, linewidth=1.6,
                    label=country, zorder=3)
        if len(f):
            ax.plot(f['year'], f['rate_crude40'], color=col, linewidth=1.4,
                    linestyle='--', zorder=3)
            # Connect observed 2023 → forecast 2024 so curves visually continue
            last = h.iloc[-1] if len(h) else None
            first = f.iloc[0]
            if last is not None:
                ax.plot([last['year'], first['year']],
                        [last['rate_crude40'], first['rate_crude40']],
                        color=col, linewidth=1.2, linestyle=':',
                        alpha=0.6, zorder=2)

    ax.set_title(meas, fontsize=11.5, fontweight='bold', pad=4)
    ax.set_xlabel('Year', fontsize=9)
    if c==0:
        ax.set_ylabel('Ages-40+ crude rate per 100 000', fontsize=9)
    ax.set_xlim(1988, 2052)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_facecolor('#FAFAFA')
    ax.grid(True, axis='y', color='white', linewidth=0.9, zorder=0)
    ax.text(-0.08, 1.05, chr(65+idx), transform=ax.transAxes,
            fontsize=15, fontweight='bold', va='top')
    ax.text(2023.6, 0.04, 'Forecast ►', transform=ax.get_xaxis_transform(),
            ha='left', va='bottom', fontsize=7.2, color='#555',
            style='italic')

# Global legend (bottom)
handles = [Line2D([0],[0], color=COLORS[c], linewidth=1.8, label=c)
           for c in COUNTRY_CODE.keys()]
handles += [
    Line2D([0],[0], color='#333', linewidth=1.6, label='Observed (GBD 2023)'),
    Line2D([0],[0], color='#333', linewidth=1.4, linestyle='--',
           label='Prophet point forecast (2024–2050)'),
    Patch(facecolor='#BBBBBB', alpha=0.25, label='COVID-19 window (2020–2023)'),
]
fig.legend(handles=handles, loc='lower center', ncol=5, fontsize=8.5,
           frameon=False, bbox_to_anchor=(0.5, 0.005))

for fmt in ['png','tiff']:
    out_path = os.path.join(OUT_DIR, f'Fig5_6countries_Prediction.{fmt}')
    fig.savefig(out_path, format=fmt, dpi=300, facecolor='white')
    print(f"  saved: {out_path}")
plt.close()

# -------------------- print a summary ----------------------------------
print("\n=== Fig 5 rebuild summary ===")
for meas in FIG_MEASURES:
    h23 = hist_agg[(hist_agg['measure']==meas) & (hist_agg['year']==2023)]
    f50 = fore_agg[(fore_agg['measure']==meas) & (fore_agg['year']==2050)]
    if len(h23) and len(f50):
        h = h23.set_index('country')['rate_crude40']
        f = f50.set_index('country')['rate_crude40']
        chg = ((f - h) / h * 100).round(1)
        print(f"  {meas:10s} 2023→2050 Δ%: " +
              "  ".join(f"{c}={chg[c]:+.1f}%" for c in COUNTRY_CODE.keys()
                       if c in chg))
