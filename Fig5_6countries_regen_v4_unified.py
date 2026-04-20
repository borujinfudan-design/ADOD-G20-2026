# -*- coding: utf-8 -*-
"""Fig 5 rebuild (v4 · UNIFIED) — 6-country projection 1990–2050
===============================================================
Supersedes v3 Plan A (which had to use ASR for Prevalence because age-specific
Prevalence data for 2001-2022 were not available locally). With the 2026-04-20
IHME supplementary downloads (raw_downloads/B1_* and B2_*) we now have the full
1990-2023 age-specific Prevalence data for all 6 target countries. We therefore
unify all six panels under a single pipeline:

  * 6 measures × 6 countries × 12 age groups (40-95+) × 34 years 1990-2023
  * sex = Both
  * Prophet fitted independently per (country × measure × age group),
    changepoint_prior_scale = 0.05, 27-year horizon 2024-2050.
  * UN WPP 2024 country-by-year both-sex 40+ single-year populations used as
    weights; 2023 weights carried forward to 2024-2050.
  * 2023 ANCHOR CORRECTION applied so forecast_2024 continues smoothly from
    observed_2023 (shift = observed_2023 − Prophet-fitted_2023).
  * COVID-19 window (2020-2023) shaded; 2023→24 separator dashed.

All six panels now share a single y-axis semantics
("Ages-40+ crude rate per 100 000") and a single data pipeline.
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
WPP_F   = "/tmp/PPgp-wpp2024-2da7768/data-raw/popF.txt"
WPP_M   = "/tmp/PPgp-wpp2024-2da7768/data-raw/popM.txt"
OUT_DIR = f"{BASE}/投稿最终版/13_正文图表_v2"
PRED_AGE = f"{BASE}/投稿最终版/05_BAPC预测/6国预测/prediction_6countries_2024_2050_v4_agespec.csv"
SUPP_OUT = f"{OUT_DIR}/补充材料/S20_Fig5_country_projections.csv"
ARIMA_S16B = f"{OUT_DIR}/补充材料/S16b_ARIMA_6countries_6measures.csv"
os.makedirs(os.path.dirname(PRED_AGE), exist_ok=True)
os.makedirs(os.path.dirname(SUPP_OUT), exist_ok=True)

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
FIG_MEASURES = ['Incidence','Prevalence','Deaths','DALYs','YLDs','YLLs']
COLORS = {'China':'#E41A1C','USA':'#377EB8','Japan':'#4DAF4A',
          'UK':'#984EA3','India':'#FF7F00','Brazil':'#A65628'}

# -------------------- WPP weights ---------------------------------------
print("[1/5] building WPP 2024 40+ population weights (country × year) ...")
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
        out[label] = float(sum(joint.get(a, 0) for a in ages))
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
six = pd.read_csv(SIX, low_memory=False)
six['country']       = six['location_name'].map(COUNTRY_FULL2SHORT)
six['measure_short'] = six['measure_name'].map(MEASURE_MAP)
hist_age = six[
    (six['country'].notna()) &
    (six['measure_short'].isin(FIG_MEASURES)) &
    (six['sex_name']=='Both') &
    (six['age_name'].isin(AGE5)) &
    (six['metric_name']=='Rate')
][['country','measure_short','age_name','year','val']].rename(
    columns={'age_name':'age','measure_short':'measure'})
print(f"   age-specific rows: {len(hist_age):,}")
# sanity: each (country × measure × age) should have 34 unique years
cov = hist_age.groupby(['country','measure','age'])['year'].nunique()
if (cov != 34).any():
    bad = cov[cov!=34]
    print(f"   ⚠️ incomplete series: {len(bad)} (country,measure,age) combos")
    print(bad.head(10))
else:
    print("   ✅ complete coverage 1990-2023 (34 years × 6 measures × 6 countries × 12 ages)")

# -------------------- Prophet fits (all 6 measures, unified) ------------
print("[3/5] fitting Prophet (age-specific for all 6 measures) ...")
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

age_pred_rows = []
total_fits = len(FIG_MEASURES) * len(COUNTRY_CODE) * len(AGE5)
done = 0
for meas in FIG_MEASURES:
    for c in COUNTRY_CODE.keys():
        for age in AGE5:
            s = hist_age[(hist_age['measure']==meas) & (hist_age['country']==c) &
                         (hist_age['age']==age)].sort_values('year')
            fc, _ = prophet_fit_with_2023(s)
            done += 1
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
print(f"   {done}/{total_fits} Prophet fits complete; wrote {PRED_AGE}")

# -------------------- WPP-weighted aggregation --------------------------
def weighted_crude(vals_by_age, year, country):
    w = weights[(country, year)].reindex(vals_by_age.index).fillna(0)
    if w.sum()==0: return np.nan
    return float((vals_by_age * w).sum() / w.sum())

def weighted_crude_with_pi(vals_by_age, sigma_by_age, year, country):
    """Propagate cell-level Prophet 95% PI to the WPP-weighted crude40+
    aggregate under an independent-normal assumption:

        μ_crude   = Σᵢ (wᵢ / W) · μᵢ
        σ_crude²  = Σᵢ (wᵢ / W)² · σᵢ²
        95 % PI   = μ_crude ± 1.96 · σ_crude

    `sigma_by_age` is the per-cell σ obtained from Prophet's 95% PI:
        σᵢ = (upperᵢ − lowerᵢ) / (2 · 1.96) ≈ (upperᵢ − lowerᵢ) / 3.92
    """
    w = weights[(country, year)].reindex(vals_by_age.index).fillna(0)
    W = w.sum()
    if W == 0: return np.nan, np.nan, np.nan
    wrel = (w / W).values
    mu = float((wrel * vals_by_age.values).sum())
    var = float((wrel**2 * sigma_by_age.reindex(vals_by_age.index).fillna(0).values**2).sum())
    sig = np.sqrt(var)
    return mu, mu - 1.96*sig, mu + 1.96*sig

print("[4/5] aggregating ages-40+ WPP-weighted crude rates + 2023 anchor ...")
hist_crude = []
for (meas, c, yr), g in hist_age.groupby(['measure','country','year']):
    vals = g.set_index('age')['val']
    hist_crude.append({'measure':meas,'country':c,'year':yr,
                       'rate':weighted_crude(vals, yr, c)})
hist_crude = pd.DataFrame(hist_crude)

# forecast: aggregate central + upper/lower (95% PI) in one pass
pred_age['sigma'] = (pred_age['predicted_upper']
                     - pred_age['predicted_lower']).clip(lower=0) / 3.92
fore_crude_raw = []
for (meas, c, yr), g in pred_age.groupby(['measure','country','year']):
    vals = g.set_index('age')['predicted_val']
    sigs = g.set_index('age')['sigma']
    mu, lo, hi = weighted_crude_with_pi(vals, sigs, yr, c)
    fore_crude_raw.append({'measure':meas,'country':c,'year':yr,
                           'rate':mu,'lower':lo,'upper':hi})
fore_crude_raw = pd.DataFrame(fore_crude_raw)

# ---- 2023 anchor correction (shift = obs_23 − fitted_23) ----
# The shift is additive so it translates the central estimate AND the 95% PI
# by the same amount (band width is preserved).
obs23 = hist_crude[hist_crude['year']==2023].set_index(['measure','country'])['rate']
fit23 = fore_crude_raw[fore_crude_raw['year']==2023].set_index(['measure','country'])['rate']
shift = (obs23 - fit23).rename('shift').reset_index()

fore_crude = fore_crude_raw[fore_crude_raw['year']>=2024].merge(
    shift, on=['measure','country'], how='left')
for col in ['rate','lower','upper']:
    fore_crude[col] = fore_crude[col] + fore_crude['shift'].fillna(0)
fore_crude['lower'] = fore_crude['lower'].clip(lower=0)
fore_crude = fore_crude[['measure','country','year','rate','lower','upper']]

# ---- combine & save supplement ----
hist_full = hist_crude.assign(kind='observed', lower=np.nan, upper=np.nan)
fore_full = fore_crude.assign(kind='forecast')
out = pd.concat([hist_full, fore_full], ignore_index=True,
                sort=False)[['measure','country','year','rate',
                              'lower','upper','kind']]
out['scale'] = 'crude40+'
out.to_csv(SUPP_OUT, index=False)
print(f"   supplement saved → {SUPP_OUT}  ({len(out):,} rows)")

# ---- discontinuity diagnostic ----
print("\n[diagnostic] 2023 observed vs 2024 anchored forecast (should be ~0%):")
all_ok = True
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
                all_ok = False
if all_ok: print("  ✅ all jumps < 3%")

# -------------------- ARIMA sensitivity overlay (S16b) ------------------
arima_fore = None
if os.path.exists(ARIMA_S16B):
    _arima = pd.read_csv(ARIMA_S16B)
    arima_fore = _arima[_arima['kind'] == 'forecast'][
        ['measure', 'country', 'year', 'rate']].rename(
            columns={'rate': 'arima_rate'})
    print(f"   ARIMA overlay loaded from S16b: {len(arima_fore):,} forecast rows "
          f"({arima_fore.groupby(['measure','country']).ngroups}/36 cells)")
else:
    print(f"   ⚠️ ARIMA overlay file missing: {ARIMA_S16B} (run "
          f"S16b_ARIMA_6countries_6measures.py first)")

# -------------------- plot ----------------------------------------------
print("\n[5/5] drawing Fig 5 (v4 unified) ...")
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
         'Ages-40+ WPP-weighted crude rate per 100 000 (unified pipeline, all six measures)',
         ha='center', va='center', fontsize=9.5, color='#444')

for idx, meas in enumerate(FIG_MEASURES):
    r, c = divmod(idx, 3)
    ax = axes[r][c]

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
        # 95 % PI ribbon — plotted only over the forecast horizon (2024-2050).
        # Previous version forced an artificial width-0 vertex at 2023 to
        # visually "anchor" the ribbon at the last observed point; this created
        # a cinch artefact that was not methodologically honest (Prophet's
        # first-step PI is not zero). v8 instead starts the ribbon at the
        # first forecast year (2024) with the Prophet-propagated PI and lets
        # it widen naturally with the horizon.
        if len(f):
            ax.fill_between(f['year'], f['lower'], f['upper'],
                            color=col, alpha=0.13, linewidth=0, zorder=1)
        if len(h):
            ax.plot(h['year'], h['rate'], color=col, linewidth=1.6, zorder=3)
        if len(f):
            ax.plot(f['year'], f['rate'], color=col, linewidth=1.4,
                    linestyle='--', zorder=3)
            if len(h):
                last = h.iloc[-1]; first = f.iloc[0]
                ax.plot([last['year'], first['year']],
                        [last['rate'], first['rate']],
                        color=col, linewidth=1.2, linestyle='-',
                        alpha=0.7, zorder=2)
        if arima_fore is not None:
            af = arima_fore[(arima_fore.measure == meas)
                            & (arima_fore.country == country)
                            ].sort_values('year')
            if len(af):
                ax.plot(af['year'], af['arima_rate'], color=col,
                        linewidth=0.9, linestyle=(0, (1.5, 1.5)),
                        alpha=0.85, zorder=2.5)

    ax.set_title(meas, fontsize=11.5, fontweight='bold', pad=4)
    ax.set_xlabel('Year', fontsize=9)
    if c==0:
        ax.set_ylabel('Ages-40+ crude rate per 100 000', fontsize=9)
    else:
        ax.text(0.015, 0.985, 'Crude 40+ / 100k',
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
    Line2D([0],[0], color='#333', linewidth=0.9, linestyle=(0, (1.5, 1.5)),
           label='ARIMA sensitivity (S16b, AIC-selected per cell)'),
    Patch(facecolor='#777777', alpha=0.22,
          label='Propagated 95 % PI (cell σ → crude40+, independent-normal)'),
    Patch(facecolor='#BBBBBB', alpha=0.25, label='COVID-19 window (2020–2023)'),
]
fig.legend(handles=handles, loc='lower center', ncol=6, fontsize=8.2,
           frameon=False, bbox_to_anchor=(0.5, 0.005))

for fmt in ['png','tiff']:
    out_path = os.path.join(OUT_DIR, f'Fig5_6countries_Prediction.{fmt}')
    fig.savefig(out_path, format=fmt, dpi=300, facecolor='white')
    print(f"   saved: {out_path}")
plt.close()

# ---- summary ----
print("\n=== Fig 5 v4 unified summary · 2023→2050 Δ% (ages-40+ crude) ===")
for meas in FIG_MEASURES:
    h23 = hist_full[(hist_full.measure==meas) & (hist_full.year==2023)]
    f50 = fore_full[(fore_full.measure==meas) & (fore_full.year==2050)]
    if len(h23) and len(f50):
        h = h23.set_index('country')['rate']
        f = f50.set_index('country')['rate']
        chg = ((f - h) / h * 100).round(1)
        print(f"  {meas:10s}: " +
              "  ".join(f"{c}={chg.get(c, np.nan):+.1f}%" for c in COUNTRY_CODE.keys()))
