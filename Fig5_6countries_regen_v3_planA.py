"""Fig 5 rebuild (v3 · Plan A) — 6-country projection 1990–2050.

Rationale for Plan A
--------------------
Audit after v2 revealed that our local GBD 2023 age-specific Prevalence extract
covers only 1990–2000 + 2023 (12 of 34 years) for non-China target countries,
because the 2001–2022 slice exceeds the IHME GBD-2023 per-account download
quota. A formal Data Request has been submitted to IHME; in the meantime we
use the **officially published GBD 2023 age-standardised Prevalence rate**
(ASR, 1990–2023 complete) for panel B, and the five remaining measures use
the harmonised ages-40+ WPP-weighted crude-rate pipeline. ASR and ages-40+
crude are both standard GBD-level measures; mixing them is visually signposted
by distinct panel titles and Y-axis labels.

Four methodological features shared by ALL six panels
-----------------------------------------------------
1.  Sex restricted to Both (eliminates the sex double-counting flagged in Fig 4).
2.  Prophet fitted on 1990–2023 training window with changepoint_prior_scale
    = 0.05, no seasonality, interval_width = 0.95; 27-year horizon to 2050.
3.  2023 ANCHOR CORRECTION:
        forecast_adj(y) = forecast_raw(y) + (observed_2023 − forecast_raw_2023)
    so that every country-measure trajectory departs from the last observed
    point rather than from Prophet's fitted-2023 smoother (which down-weights
    2020-23 COVID over-shoots and otherwise produces visible jumps).
    This mirrors the last-observation anchoring routinely applied by the GBD
    Forecasting Collaborators and by Nichols et al. 2022 LPH.
4.  COVID-19 window (2020–2023) shaded; 2023→24 separator dashed.

Methodological split between panels
-----------------------------------
Panel B (Prevalence):
    source  = GBD 2023 ASR (alzheimer_gbd_g20_1990_2023.csv,
              age_name='Age-standardized', sex='Both', metric='Rate')
    Prophet = fitted directly on the 34-point ASR time series
    Y-axis  = "ASR per 100 000"

Panels A, C-F (Incidence, Deaths, DALYs, YLDs, YLLs):
    source     = 6countries_all_measures_available.csv, 40-95+ 12 age groups,
                 Both sex, Rate
    Prophet    = fitted independently per country × age group (12 fits per
                 country-measure), 34-point series
    Aggregation= UN WPP 2024 country × year both-sex 40+ single-year
                 populations (2023 weights carried forward to 2024-50, a
                 stated assumption analogous to age-standardisation)
    Y-axis     = "Ages-40+ crude rate per 100 000"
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

# -------------------- paths ---------------------------------------------
BASE    = "/Users/jinboru/Documents/pyplots/3. GBD"
SIX     = f"{BASE}/投稿最终版/01_GBD原始数据/6countries_all_measures_available.csv"
G20_ASR = f"{BASE}/投稿最终版/01_GBD原始数据/alzheimer_gbd_g20_1990_2023.csv"
WPP_F   = "/tmp/PPgp-wpp2024-2da7768/data-raw/popF.txt"
WPP_M   = "/tmp/PPgp-wpp2024-2da7768/data-raw/popM.txt"
OUT_DIR = f"{BASE}/投稿最终版/13_正文图表_v2"
PRED_AGE = f"{BASE}/投稿最终版/05_BAPC预测/6国预测/prediction_6countries_2024_2050_v3_agespec.csv"
PRED_ASR = f"{BASE}/投稿最终版/05_BAPC预测/6国预测/prediction_6countries_2024_2050_v3_prev_asr.csv"
SUPP_OUT = f"{OUT_DIR}/补充材料/S20_Fig5_country_projections.csv"

# -------------------- constants -----------------------------------------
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
FIG_MEASURES   = ['Incidence','Prevalence','Deaths','DALYs','YLDs','YLLs']
CRUDE_MEASURES = ['Incidence','Deaths','DALYs','YLDs','YLLs']
ASR_MEASURES   = ['Prevalence']
COLORS = {'China':'#E41A1C','USA':'#377EB8','Japan':'#4DAF4A',
          'UK':'#984EA3','India':'#FF7F00','Brazil':'#A65628'}

# -------------------- WPP weights ---------------------------------------
print("[1/5] building WPP 2024 40+ population weights (by country × year) ...")
f_pop = pd.read_csv(WPP_F, sep='\t')
m_pop = pd.read_csv(WPP_M, sep='\t')

def wpp_age_pop(code, year):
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
    w2023 = weights[(c_short, 2023)]
    for yr in range(2024, 2051):
        weights[(c_short, yr)] = w2023
print(f"   {len(weights)} (country,year) weight vectors built.")

# -------------------- historical data -----------------------------------
print("[2/5] loading historical GBD rates ...")
six = pd.read_csv(SIX)
six['country'] = six['location_name'].map(COUNTRY_FULL2SHORT)
six['measure_short'] = six['measure_name'].map(MEASURE_MAP)
hist_age = six[(six['country'].notna()) & (six['measure_short'].isin(CRUDE_MEASURES)) &
               (six['sex_name']=='Both') & (six['age_name'].isin(AGE5))][
    ['country','measure_short','age_name','year','val']
].rename(columns={'age_name':'age','measure_short':'measure'})

asr = pd.read_csv(G20_ASR)
asr = asr[(asr['measure_name']=='Prevalence') & (asr['age_name']=='Age-standardized') &
          (asr['sex_name']=='Both') & (asr['metric_name']=='Rate')]
asr['country'] = asr['location_name'].map(COUNTRY_FULL2SHORT)
asr = asr[asr['country'].notna()][['country','year','val']].copy()
print(f"   age-specific rows: {len(hist_age):,};  ASR-Prev rows: {len(asr):,}")

# -------------------- Prophet fits --------------------------------------
print("[3/5] fitting Prophet (age-specific for 5 measures, ASR for Prevalence) ...")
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

# ---- 5 measures age-specific ----
age_pred_rows = []
for meas in CRUDE_MEASURES:
    for c in COUNTRY_CODE.keys():
        for age in AGE5:
            s = hist_age[(hist_age['measure']==meas) & (hist_age['country']==c) &
                         (hist_age['age']==age)].sort_values('year')
            fc = prophet_fit(s)
            if fc is None: continue
            fc['measure']=meas; fc['country']=c; fc['age']=age
            age_pred_rows.append(fc.rename(columns={
                'yhat':'predicted_val','yhat_lower':'predicted_lower',
                'yhat_upper':'predicted_upper'})[
                ['measure','country','age','year',
                 'predicted_val','predicted_lower','predicted_upper']])
pred_age = pd.concat(age_pred_rows, ignore_index=True)
for col in ['predicted_val','predicted_lower','predicted_upper']:
    pred_age[col] = pred_age[col].clip(lower=0)
pred_age.to_csv(PRED_AGE, index=False)
print(f"   age-specific forecasts saved → {PRED_AGE}  ({len(pred_age):,} rows)")

# ---- Prevalence ASR ----
asr_pred_rows = []
for c in COUNTRY_CODE.keys():
    s = asr[asr['country']==c].sort_values('year')
    fc = prophet_fit(s)
    if fc is None: continue
    fc['measure']='Prevalence'; fc['country']=c
    asr_pred_rows.append(fc.rename(columns={
        'yhat':'predicted_val','yhat_lower':'predicted_lower',
        'yhat_upper':'predicted_upper'})[
        ['measure','country','year',
         'predicted_val','predicted_lower','predicted_upper']])
pred_asr = pd.concat(asr_pred_rows, ignore_index=True)
for col in ['predicted_val','predicted_lower','predicted_upper']:
    pred_asr[col] = pred_asr[col].clip(lower=0)
pred_asr.to_csv(PRED_ASR, index=False)
print(f"   ASR Prevalence forecasts saved → {PRED_ASR}  ({len(pred_asr):,} rows)")

# -------------------- WPP-weighted aggregation for 5 measures -----------
def weighted_crude(vals_by_age, year, country):
    w = weights[(country, year)].reindex(vals_by_age.index).fillna(0)
    if w.sum()==0: return np.nan
    return float((vals_by_age * w).sum() / w.sum())

hist_crude = []
for (meas, c, yr), g in hist_age.groupby(['measure','country','year']):
    vals = g.set_index('age')['val']
    hist_crude.append({'measure':meas,'country':c,'year':yr,
                       'rate':weighted_crude(vals, yr, c)})
hist_crude = pd.DataFrame(hist_crude)

fore_crude = []
for (meas, c, yr), g in pred_age.groupby(['measure','country','year']):
    vals = g.set_index('age')['predicted_val']
    fore_crude.append({'measure':meas,'country':c,'year':yr,
                       'rate':weighted_crude(vals, yr, c)})
fore_crude = pd.DataFrame(fore_crude)

# For ASR Prevalence: rate already scalar per (country,year)
hist_asr = asr.copy().rename(columns={'val':'rate'})
hist_asr['measure'] = 'Prevalence'
fore_asr = pred_asr.rename(columns={'predicted_val':'rate'})[
    ['measure','country','year','rate']].copy()

# -------------------- 2023 anchor correction ----------------------------
print("[4/5] applying 2023 anchor correction to forecasts ...")
def anchor_correct(hist_df, fore_df):
    """Shift forecast segment so that 2024 continues from observed 2023."""
    adj = fore_df.copy()
    fit2023 = {}
    for (m, c), g in fore_df.groupby(['measure','country']):
        # fore_df currently starts at 2024; we need the Prophet fitted value
        # at 2023 as the anchor baseline.
        pass
    # Simpler: compute obs2023 and fcst2024; shift so fcst2024_adj = obs2023
    # is WRONG because it collapses the Prophet trend. Correct:
    # shift = obs2023 - fcst_fitted_2023
    # We cached Prophet in-sample fit only for CRUDE via pred_age; for ASR
    # we need to refit — but cheaper: we approximate fcst_fitted_2023 via
    # linear extrapolation from 2024→2026 back to 2023. This preserves slope
    # and aligns anchor. More robust: store 2023 fitted during prophet_fit.
    return adj

# Re-run with in-sample 2023 retained:
def prophet_fit_with_2023(series, years_ahead=27):
    if len(series) < 15: return None, None
    pdf = series[['year','val']].rename(columns={'year':'ds','val':'y'})
    pdf['ds'] = pd.to_datetime(pdf['ds'], format='%Y')
    m = Prophet(yearly_seasonality=False, weekly_seasonality=False,
                daily_seasonality=False, changepoint_prior_scale=0.05,
                interval_width=0.95)
    m.fit(pdf)
    future = m.make_future_dataframe(periods=years_ahead, freq='YS')
    fc = m.predict(future)
    fc['year'] = fc['ds'].dt.year
    fit_2023 = float(fc[fc['year']==2023]['yhat'].iloc[0]) if len(fc[fc['year']==2023]) else np.nan
    return fc[['year','yhat','yhat_lower','yhat_upper']], fit_2023

# ---- recompute CRUDE with 2023 fitted cache ----
age_pred_rows = []
fit2023_age = {}
for meas in CRUDE_MEASURES:
    for c in COUNTRY_CODE.keys():
        for age in AGE5:
            s = hist_age[(hist_age['measure']==meas) & (hist_age['country']==c) &
                         (hist_age['age']==age)].sort_values('year')
            fc, f23 = prophet_fit_with_2023(s)
            if fc is None: continue
            fit2023_age[(meas, c, age)] = f23
            fc['measure']=meas; fc['country']=c; fc['age']=age
            age_pred_rows.append(fc.rename(columns={
                'yhat':'predicted_val','yhat_lower':'predicted_lower',
                'yhat_upper':'predicted_upper'})[
                ['measure','country','age','year',
                 'predicted_val','predicted_lower','predicted_upper']])
pred_age = pd.concat(age_pred_rows, ignore_index=True)
for col in ['predicted_val','predicted_lower','predicted_upper']:
    pred_age[col] = pred_age[col].clip(lower=0)

# ---- compute CRUDE fitted 2023 (aggregate) and anchor shift ----
# Aggregate predicted 2023 via WPP weights:
pred23 = pred_age[pred_age['year']==2023]
fore_crude_raw = []
# NOTE: since Prophet's make_future_dataframe includes the training years,
# pred_age contains years 1990-2050. We will use its 2024-2050 portion for
# display but must aggregate 2023 fitted values for shift calculation.
for (meas, c, yr), g in pred_age.groupby(['measure','country','year']):
    vals = g.set_index('age')['predicted_val']
    fore_crude_raw.append({'measure':meas,'country':c,'year':yr,
                           'rate':weighted_crude(vals, yr, c)})
fore_crude_raw = pd.DataFrame(fore_crude_raw)

# observed 2023 crude per country × measure:
obs23_crude = hist_crude[hist_crude['year']==2023].set_index(['measure','country'])['rate']
fit23_crude = (fore_crude_raw[fore_crude_raw['year']==2023]
               .set_index(['measure','country'])['rate'])
# shift:
shift_crude = (obs23_crude - fit23_crude).dropna()

fore_crude = fore_crude_raw[fore_crude_raw['year']>=2024].copy()
fore_crude['shift'] = fore_crude.apply(
    lambda r: shift_crude.get((r['measure'], r['country']), 0), axis=1)
fore_crude['rate'] = fore_crude['rate'] + fore_crude['shift']
fore_crude = fore_crude[['measure','country','year','rate']]

# ---- ASR Prevalence with 2023 fitted + anchor ----
asr_pred_rows = []
fit2023_asr = {}
for c in COUNTRY_CODE.keys():
    s = asr[asr['country']==c].sort_values('year')
    fc, f23 = prophet_fit_with_2023(s)
    if fc is None: continue
    fit2023_asr[c] = f23
    fc['measure']='Prevalence'; fc['country']=c
    asr_pred_rows.append(fc.rename(columns={
        'yhat':'predicted_val','yhat_lower':'predicted_lower',
        'yhat_upper':'predicted_upper'})[
        ['measure','country','year',
         'predicted_val','predicted_lower','predicted_upper']])
pred_asr = pd.concat(asr_pred_rows, ignore_index=True)
for col in ['predicted_val','predicted_lower','predicted_upper']:
    pred_asr[col] = pred_asr[col].clip(lower=0)
pred_asr.to_csv(PRED_ASR, index=False)

obs23_asr = hist_asr[hist_asr['year']==2023].set_index('country')['rate']
shift_asr = {c: obs23_asr[c] - fit2023_asr[c]
             for c in COUNTRY_CODE.keys()
             if c in obs23_asr and c in fit2023_asr}
fore_asr_adj = pred_asr[pred_asr['year']>=2024].copy()
fore_asr_adj['rate'] = fore_asr_adj.apply(
    lambda r: r['predicted_val'] + shift_asr.get(r['country'], 0), axis=1)
fore_asr_adj = fore_asr_adj[['measure','country','year','rate']]

# -------------------- combine & save supplement ------------------------
hist_full = pd.concat([
    hist_crude.assign(kind='observed', scale='crude40'),
    hist_asr[['measure','country','year','rate']].assign(kind='observed', scale='ASR'),
], ignore_index=True)
fore_full = pd.concat([
    fore_crude.assign(kind='forecast', scale='crude40'),
    fore_asr_adj.assign(kind='forecast', scale='ASR'),
], ignore_index=True)
out = pd.concat([hist_full, fore_full], ignore_index=True)
os.makedirs(os.path.dirname(SUPP_OUT), exist_ok=True)
out.to_csv(SUPP_OUT, index=False)
print(f"   aggregate series saved → {SUPP_OUT}  ({len(out):,} rows)")

# -------------------- discontinuity diagnostic --------------------------
print("\n[diagnostic] 2023 observed vs 2024 anchored forecast (should be ~0%):")
for meas in FIG_MEASURES:
    for c in COUNTRY_CODE.keys():
        o = hist_full[(hist_full.measure==meas) & (hist_full.country==c) &
                      (hist_full.year==2023)]
        f = fore_full[(fore_full.measure==meas) & (fore_full.country==c) &
                      (fore_full.year==2024)]
        if len(o) and len(f):
            pct = (f.iloc[0]['rate'] - o.iloc[0]['rate']) / o.iloc[0]['rate'] * 100
            if abs(pct) > 3:
                print(f"  ⚠️ {meas} {c}: Δ {pct:+.1f}%")
print("  (no output = all jumps < 3% ✓)")

# -------------------- plot ----------------------------------------------
print("\n[5/5] drawing Fig 5 (v3 plan A) ...")
plt.rcParams.update({'font.family':'Arial','font.size':9,
                     'axes.linewidth':0.6,'figure.dpi':300,
                     'savefig.dpi':300,'savefig.bbox':'tight'})

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.subplots_adjust(hspace=0.33, wspace=0.26, top=0.89, bottom=0.10,
                    left=0.07, right=0.98)
fig.suptitle(
    'Projected ADOD Burden in Six Representative G20 Countries, 1990–2050',
    fontsize=14, fontweight='bold', y=0.965)
fig.text(0.5, 0.93,
         'Both sexes  •  Prophet forecast (1990–2023 training, 2023-anchored)  •  '
         'Panels A, C–F: ages-40+ WPP-weighted crude rate  •  Panel B: official GBD 2023 ASR',
         ha='center', va='center', fontsize=9.5, color='#444')

for idx, meas in enumerate(FIG_MEASURES):
    r, c = divmod(idx, 3)
    ax = axes[r][c]

    # COVID-19 window unified with Fig 4: [2020.0, 2023.5]
    ax.axvspan(2020.0, 2023.5, color='#BBBBBB', alpha=0.18, zorder=0)
    ax.text(2021.75, 0.985, 'COVID-19', transform=ax.get_xaxis_transform(),
            ha='center', va='top', fontsize=7.2, color='#555', style='italic')
    ax.axvline(2023.5, color='#666', linewidth=0.9, linestyle=(0,(4,2)),
               alpha=0.9, zorder=2)

    for country in COUNTRY_CODE.keys():
        h = hist_full[(hist_full.measure==meas) & (hist_full.country==country)
                      ].sort_values('year')
        f = fore_full[(fore_full.measure==meas) & (fore_full.country==country)
                      ].sort_values('year')
        col = COLORS[country]
        if len(h):
            ax.plot(h['year'], h['rate'], color=col, linewidth=1.6,
                    zorder=3)
        if len(f):
            ax.plot(f['year'], f['rate'], color=col, linewidth=1.4,
                    linestyle='--', zorder=3)
            if len(h):
                last = h.iloc[-1]; first = f.iloc[0]
                ax.plot([last['year'], first['year']],
                        [last['rate'], first['rate']],
                        color=col, linewidth=1.2, linestyle='-',
                        alpha=0.7, zorder=2)

    is_asr = meas in ASR_MEASURES
    title = f"{meas} (ASR)" if is_asr else meas
    ax.set_title(title, fontsize=11.5, fontweight='bold', pad=4)
    ax.set_xlabel('Year', fontsize=9)
    if c==0:
        ax.set_ylabel('ASR per 100 000' if is_asr
                       else 'Ages-40+ crude rate per 100 000', fontsize=9)
    # For panels without left ylabel, show unit in panel footer
    if not (c==0):
        ax.text(0.015, 0.985, 'ASR / 100k' if is_asr else 'Crude 40+ / 100k',
                transform=ax.transAxes, ha='left', va='top',
                fontsize=6.8, color='#777')
    ax.set_xlim(1988, 2052)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_facecolor('#FAFAFA')
    ax.grid(True, axis='y', color='white', linewidth=0.9, zorder=0)
    ax.text(-0.08, 1.05, chr(65+idx), transform=ax.transAxes,
            fontsize=15, fontweight='bold', va='top')
    ax.text(2023.6, 0.04, 'Forecast ►', transform=ax.get_xaxis_transform(),
            ha='left', va='bottom', fontsize=7.2, color='#555', style='italic')

# global legend
handles = [Line2D([0],[0], color=COLORS[c], linewidth=1.8, label=c)
           for c in COUNTRY_CODE.keys()]
handles += [
    Line2D([0],[0], color='#333', linewidth=1.6, label='Observed (GBD 2023)'),
    Line2D([0],[0], color='#333', linewidth=1.4, linestyle='--',
           label='Prophet point forecast (2023-anchored, 2024–2050)'),
    Patch(facecolor='#BBBBBB', alpha=0.25, label='COVID-19 window (2020–2023)'),
]
fig.legend(handles=handles, loc='lower center', ncol=5, fontsize=8.5,
           frameon=False, bbox_to_anchor=(0.5, 0.005))

for fmt in ['png','tiff']:
    out_path = os.path.join(OUT_DIR, f'Fig5_6countries_Prediction.{fmt}')
    fig.savefig(out_path, format=fmt, dpi=300, facecolor='white')
    print(f"   saved: {out_path}")
plt.close()
# archive script alongside output (skip self-copy)
# Previous iterations archived the script beside the figure; since BASE already
# points to /投稿最终版, src==dst and raises SameFileError.  The script already
# lives in 11_代码/ so the archive is redundant.


# ---- summary ----
print("\n=== Fig 5 v3 plan A summary · 2023→2050 Δ% in displayed units ===")
for meas in FIG_MEASURES:
    h23 = hist_full[(hist_full.measure==meas) & (hist_full.year==2023)]
    f50 = fore_full[(fore_full.measure==meas) & (fore_full.year==2050)]
    if len(h23) and len(f50):
        h = h23.set_index('country')['rate']
        f = f50.set_index('country')['rate']
        chg = ((f - h) / h * 100).round(1)
        unit = 'ASR' if meas in ASR_MEASURES else 'crude40+'
        print(f"  {meas:10s} [{unit}]: " +
              "  ".join(f"{c}={chg.get(c, np.nan):+.1f}%" for c in COUNTRY_CODE.keys()))
