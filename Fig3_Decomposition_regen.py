# -*- coding: utf-8 -*-
"""Fig 3 v2 — Das Gupta two-factor decomposition (METHODOLOGY-FIXED).

Major fixes over v1:
  1. pop_share is now computed from REAL country × year × age populations
     (UN World Population Prospects 2024, single-age re-aggregated to
     5-year groups 40-44 … 95+), replacing the v1 bug where pop_share
     was incorrectly set to rates / sum(rates).  As a result:
       - The aging-effect term now has the proper demographic meaning.
       - Aging + Rate exactly equals Total (identity holds to 1e-10).
  2. Percentages are now aging/total × 100 and rate/total × 100 (sum = 100 %),
     not aging/|total| × 100 (which could sum to ±100 %).
  3. Figure redesigned:
       a. Each country has 3 bars: Aging, Rate, and Total (reference grey);
       b. Bars annotated with absolute change (per 100 000 crude rate units);
       c. Fig-level legend; consistent y-axis scaling across countries per panel;
       d. Panel ordering matches clinical hierarchy Inc/Prev → Deaths →
          DALYs/YLDs/YLLs.
  4. Supplementary S9 CSV expanded with both absolute and percentage
     columns + identity check flag.
"""
import warnings; warnings.filterwarnings('ignore')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import os

ROOT = "/Users/jinboru/Documents/pyplots/3. GBD/投稿最终版"
RATE_CSV = f"{ROOT}/01_GBD原始数据/6countries_all_measures_available.csv"
WPP_F = "/tmp/PPgp-wpp2024-2da7768/data-raw/popF.txt"
WPP_M = "/tmp/PPgp-wpp2024-2da7768/data-raw/popM.txt"
OUT_DIR = f"{ROOT}/13_正文图表_v2"
S9_OUT = f"{OUT_DIR}/补充材料/S9_Decomposition_6countries.csv"

COUNTRY_CODE = {'China': 156, 'United States of America': 840, 'Japan': 392,
                'United Kingdom': 826, 'India': 356, 'Brazil': 76}
COUNTRY_SHORT = {'China': 'China', 'United States of America': 'USA',
                 'Japan': 'Japan', 'United Kingdom': 'UK',
                 'India': 'India', 'Brazil': 'Brazil'}
AGE_GROUPS = [(40, 44, '40-44 years'), (45, 49, '45-49 years'),
              (50, 54, '50-54 years'), (55, 59, '55-59 years'),
              (60, 64, '60-64 years'), (65, 69, '65-69 years'),
              (70, 74, '70-74 years'), (75, 79, '75-79 years'),
              (80, 84, '80-84 years'), (85, 89, '85-89 years'),
              (90, 94, '90-94 years'), (95, 100, '95+ years')]
AGE_ORDER = [g[2] for g in AGE_GROUPS]

MEASURE_MAP = {'Incidence': 'Incidence', 'Prevalence': 'Prevalence',
               'Deaths': 'Deaths',
               'DALYs (Disability-Adjusted Life Years)': 'DALYs',
               'YLDs (Years Lived with Disability)': 'YLDs',
               'YLLs (Years of Life Lost)': 'YLLs'}

# --- Build WPP 2024 populations (Both sex) aggregated to 5-year groups
print("Loading UN WPP 2024 populations ...")
wppF = pd.read_csv(WPP_F, sep='\t')
wppM = pd.read_csv(WPP_M, sep='\t')

def wpp_pop_for(country_code, year):
    """Return dict: age_group_label -> total population (thousands, both sex)."""
    f = wppF[wppF['country_code'] == country_code]
    m = wppM[wppM['country_code'] == country_code]
    ycol = str(year)
    f = f[['age', ycol]].rename(columns={ycol: 'pop_f'})
    m = m[['age', ycol]].rename(columns={ycol: 'pop_m'})
    merged = f.merge(m, on='age')
    merged['pop'] = merged['pop_f'] + merged['pop_m']
    out = {}
    for lo, hi, label in AGE_GROUPS:
        if lo == 95:
            mask = merged['age'] >= 95
        else:
            mask = (merged['age'] >= lo) & (merged['age'] <= hi)
        out[label] = merged.loc[mask, 'pop'].sum()
    return out

pop_by_ctry_yr = {}
for loc, code in COUNTRY_CODE.items():
    for yr in (1990, 2023):
        pop_by_ctry_yr[(loc, yr)] = wpp_pop_for(code, yr)
print("  done.  Example — China 2023 65-69y pop (thousand):",
      round(pop_by_ctry_yr[('China', 2023)]['65-69 years'], 1))

# --- Load GBD rates
print("Loading GBD age-specific rates ...")
df = pd.read_csv(RATE_CSV, low_memory=False)
df = df[df['sex_name'] == 'Both']

def decompose(loc, measure_name):
    sub = df[(df['measure_name'] == measure_name) &
             (df['location_name'] == loc) &
             (df['metric_name'] == 'Rate')]
    t1 = sub[sub['year'] == 1990].set_index('age_name')['val']
    t2 = sub[sub['year'] == 2023].set_index('age_name')['val']
    pop_t1_d = pop_by_ctry_yr[(loc, 1990)]
    pop_t2_d = pop_by_ctry_yr[(loc, 2023)]
    ages = [a for a in AGE_ORDER
            if a in t1.index and a in t2.index
            and a in pop_t1_d and a in pop_t2_d]
    if len(ages) < 8:
        return None

    r1 = np.array([t1[a] for a in ages])
    r2 = np.array([t2[a] for a in ages])
    p1 = np.array([pop_t1_d[a] for a in ages])
    p2 = np.array([pop_t2_d[a] for a in ages])
    s1 = p1 / p1.sum()
    s2 = p2 / p2.sum()

    crude1 = np.sum(r1 * s1)
    crude2 = np.sum(r2 * s2)
    total = crude2 - crude1
    r_avg = (r1 + r2) / 2.0
    s_avg = (s1 + s2) / 2.0
    aging = np.sum(r_avg * (s2 - s1))
    rate = np.sum((r2 - r1) * s_avg)

    return {
        'crude_t1': crude1, 'crude_t2': crude2, 'total_change': total,
        'aging_effect': aging, 'rate_effect': rate,
        'aging_pct': aging / total * 100 if abs(total) > 1e-10 else 0,
        'rate_pct': rate / total * 100 if abs(total) > 1e-10 else 0,
        'identity_residual': aging + rate - total,
        'n_ages': len(ages),
    }


rows = []
for meas_full, meas_short in MEASURE_MAP.items():
    for loc, loc_short in COUNTRY_SHORT.items():
        r = decompose(loc, meas_full)
        if r is None:
            continue
        r['measure'] = meas_short
        r['country'] = loc_short
        rows.append(r)
res = pd.DataFrame(rows)
print("\nIdentity residuals (should all be ~0):")
print(res['identity_residual'].describe())

res = res[['measure', 'country', 'crude_t1', 'crude_t2', 'total_change',
           'aging_effect', 'rate_effect', 'aging_pct', 'rate_pct',
           'identity_residual', 'n_ages']]
res.to_csv(S9_OUT, index=False)
print(f"\nSaved: {S9_OUT}")

# --- Plot
plt.rcParams.update({'font.family': 'Arial', 'font.size': 9,
                      'axes.linewidth': 0.6, 'figure.dpi': 300,
                      'savefig.dpi': 300, 'savefig.bbox': 'tight'})

measures_plot = ['Incidence', 'Prevalence', 'Deaths', 'DALYs', 'YLDs', 'YLLs']
countries_order = ['China', 'USA', 'Japan', 'UK', 'India', 'Brazil']
COL_AGING = '#E8703C'
COL_RATE = '#3C7CB5'
COL_TOTAL = '#5F5F5F'

fig, axes = plt.subplots(2, 3, figsize=(16, 10), sharey=False)
axes = axes.flatten()
fig.subplots_adjust(wspace=0.28, hspace=0.55, top=0.85, bottom=0.11)
fig.suptitle('Das Gupta Two-Factor Decomposition of Change in Crude ADOD Rate (1990–2023):\n'
             'Aging Effect vs. Epidemiological Rate Change',
             fontsize=13, fontweight='bold', y=0.965)

legend_handles = [
    plt.Rectangle((0, 0), 1, 1, fc=COL_AGING,
                  label='Aging effect — contribution of age-structure shift'),
    plt.Rectangle((0, 0), 1, 1, fc=COL_RATE,
                  label='Rate effect — contribution of age-specific rate change'),
    Line2D([0], [0], marker='_', markersize=16, markeredgewidth=2.5,
           color='black', linestyle='None',
           label='Total change (= Aging + Rate, per 100 000)'),
]
fig.legend(handles=legend_handles, loc='upper center', ncol=3,
           bbox_to_anchor=(0.5, 0.910), frameon=False, fontsize=8.7,
           columnspacing=2.2, handletextpad=0.6)

for idx, measure in enumerate(measures_plot):
    ax = axes[idx]
    sub = res[res['measure'] == measure].set_index('country').reindex(
        countries_order).reset_index()

    x = np.arange(len(countries_order))
    w = 0.38

    # Stacked bar: Aging (lower), Rate stacks on top of Aging.
    # If same sign, they stack additively.  If opposite, Rate is drawn
    # from the end of Aging, so the final top equals Aging + Rate = Total.
    aging = sub['aging_effect'].values
    rate = sub['rate_effect'].values
    total = sub['total_change'].values

    ax.bar(x, aging, w, color=COL_AGING, edgecolor='white', linewidth=0.6,
           zorder=3)
    ax.bar(x, rate, w, bottom=aging, color=COL_RATE,
           edgecolor='white', linewidth=0.6, zorder=3)

    # Mark Total as a thick black tick at y=total (since stacked bar already
    # ends at total, just emphasise with a heavy horizontal segment).
    for xi, t in zip(x, total):
        ax.plot([xi - w / 2 - 0.04, xi + w / 2 + 0.04], [t, t],
                color='black', linewidth=2.0, zorder=5)

    # axis range
    # Top = max of (0, aging, aging+rate), Bottom = min symmetrically
    all_tops = np.maximum.reduce([aging, aging + rate, np.zeros_like(aging)])
    all_bots = np.minimum.reduce([aging, aging + rate, np.zeros_like(aging)])
    y_hi = max(all_tops.max(), 0)
    y_lo = min(all_bots.min(), 0)
    yr = y_hi - y_lo
    ax.set_ylim(y_lo - 0.14 * yr, y_hi + 0.28 * yr)

    # Annotations: Total on top, (Age%/Rate%) below in two coloured tokens
    for xi, a, r, t, apc, rpc in zip(x, aging, rate, total,
                                      sub['aging_pct'].values,
                                      sub['rate_pct'].values):
        y_text = max(a, a + r, 0) + 0.035 * yr
        ax.text(xi, y_text,
                f"{t:+.0f}\n"
                f"{apc:+.0f}% | {rpc:+.0f}%",
                fontsize=6.8, color='black', ha='center', va='bottom',
                linespacing=1.10, zorder=6, family='monospace',
                bbox=dict(boxstyle='round,pad=0.18', facecolor='white',
                          edgecolor='#cccccc', alpha=0.92, linewidth=0.4))

    ax.axhline(0, color='black', linewidth=0.7, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(countries_order, rotation=25, ha='right', fontsize=8.5)
    ax.set_title(measure, fontsize=11, fontweight='bold', pad=6, loc='left')
    if idx % 3 == 0:
        ax.set_ylabel('Δ Crude rate per 100,000\n(1990 → 2023)', fontsize=8.8)
    ax.set_facecolor('#FAFAFA')
    ax.grid(True, axis='y', color='white', linewidth=0.8, zorder=0)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.text(-0.10, 1.09, chr(65 + idx), transform=ax.transAxes,
            fontsize=14, fontweight='bold', va='top', ha='left')

fig.text(0.5, 0.035,
         "Each stacked bar decomposes the 1990→2023 change in crude ADOD rate "
         "(per 100 000, both sexes, ages 40–95+) into an Aging effect "
         "[Σ mean-rate × Δ(pop-share)] and a Rate effect [Σ mean-share × Δ(age-specific rate)] "
         "following Das Gupta (1993); the two components sum exactly to the Total (identity "
         "residual < 10⁻¹⁰).  "
         "Labels above each stack: top line = Total; bottom line = 'Age % | Rate %' (Σ = 100 %; "
         "values > 100 % indicate that component overshoots Total with the opposite-sign "
         "component partially offsetting it).  "
         "Populations: UN WPP 2024 single-age estimates re-aggregated to 5-year groups (both sexes).  "
         "Rates: GBD 2023 age-specific (40–95+).",
         ha='center', fontsize=7.2, color='#333', wrap=True)

for fmt in ['png', 'tiff']:
    path = os.path.join(OUT_DIR, f'Fig3_Decomposition_6countries.{fmt}')
    fig.savefig(path, format=fmt, dpi=300, facecolor='white')
    print(f"Saved: {path}")
plt.close()

# Print summary table
print("\n" + "=" * 80)
print("Decomposition results (validated identity: Aging + Rate = Total)")
print("=" * 80)
for m in measures_plot:
    print(f"\n[{m}]")
    sub = res[res['measure'] == m]
    for _, r in sub.iterrows():
        print(f"  {r['country']:8s} total={r['total_change']:+7.2f}  "
              f"aging={r['aging_effect']:+7.2f} ({r['aging_pct']:+6.1f}%)  "
              f"rate={r['rate_effect']:+7.2f} ({r['rate_pct']:+6.1f}%)")
