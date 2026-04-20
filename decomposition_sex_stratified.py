# -*- coding: utf-8 -*-
"""Sex-stratified Das Gupta decomposition — METHODOLOGY-FIXED v2.

Replaces the rate-based proxy for pop_share used in the original
`decomposition_sex_stratified.py` with real sex- and year-specific population
weights from UN WPP 2024 (popM.txt, popF.txt, re-aggregated to 5-year groups).
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, matplotlib.pyplot as plt, os
from matplotlib.lines import Line2D

ROOT = "/Users/jinboru/Documents/pyplots/3. GBD/投稿最终版"
DATA = f"{ROOT}/01_GBD原始数据/6countries_all_measures_available.csv"
WPP_F = "/tmp/PPgp-wpp2024-2da7768/data-raw/popF.txt"
WPP_M = "/tmp/PPgp-wpp2024-2da7768/data-raw/popM.txt"
OUT_CSV = f"{ROOT}/13_正文图表_v2/补充材料/S15_Decomposition_by_sex.csv"
FIG = f"{ROOT}/13_正文图表_v2"

plt.rcParams.update({'font.family': 'Arial', 'font.size': 9, 'axes.linewidth': 0.6,
                     'figure.dpi': 300, 'savefig.dpi': 300, 'savefig.bbox': 'tight'})

AGE_GROUPS = [(40, 44, '40-44 years'), (45, 49, '45-49 years'),
              (50, 54, '50-54 years'), (55, 59, '55-59 years'),
              (60, 64, '60-64 years'), (65, 69, '65-69 years'),
              (70, 74, '70-74 years'), (75, 79, '75-79 years'),
              (80, 84, '80-84 years'), (85, 89, '85-89 years'),
              (90, 94, '90-94 years'), (95, 100, '95+ years')]
AGE_ORDER = [g[2] for g in AGE_GROUPS]

COUNTRY_CODE = {'China': 156, 'United States of America': 840, 'Japan': 392,
                'United Kingdom': 826, 'India': 356, 'Brazil': 76}
COUNTRIES = {'China': 'China', 'United States of America': 'USA',
             'Japan': 'Japan', 'United Kingdom': 'UK',
             'India': 'India', 'Brazil': 'Brazil'}
MEASURES = {'Incidence': 'Incidence', 'Prevalence': 'Prevalence',
            'Deaths': 'Deaths',
            'DALYs (Disability-Adjusted Life Years)': 'DALYs',
            'YLDs (Years Lived with Disability)': 'YLDs',
            'YLLs (Years of Life Lost)': 'YLLs'}

print("Loading UN WPP 2024 populations (sex-specific)...")
wppF = pd.read_csv(WPP_F, sep='\t')
wppM = pd.read_csv(WPP_M, sep='\t')


def wpp_pop_sex(country_code, year, sex):
    src = wppF if sex == 'Female' else wppM
    sub = src[src['country_code'] == country_code][['age', str(year)]].rename(
        columns={str(year): 'pop'})
    out = {}
    for lo, hi, label in AGE_GROUPS:
        mask = sub['age'] >= 95 if lo == 95 else ((sub['age'] >= lo) & (sub['age'] <= hi))
        out[label] = sub.loc[mask, 'pop'].sum()
    return out


pop_by_ctry_yr_sex = {}
for loc, code in COUNTRY_CODE.items():
    for yr in (1990, 2023):
        for sex in ('Male', 'Female'):
            pop_by_ctry_yr_sex[(loc, yr, sex)] = wpp_pop_sex(code, yr, sex)

df = pd.read_csv(DATA, low_memory=False)
df = df[df['metric_name'] == 'Rate']

rows = []
for meas_full, meas in MEASURES.items():
    for sex in ('Male', 'Female'):
        for loc_full, loc in COUNTRIES.items():
            sub = df[(df['measure_name'] == meas_full) & (df['location_name'] == loc_full) &
                    (df['sex_name'] == sex)]
            t1 = sub[sub['year'] == 1990].set_index('age_name')['val']
            t2 = sub[sub['year'] == 2023].set_index('age_name')['val']
            pop_t1 = pop_by_ctry_yr_sex[(loc_full, 1990, sex)]
            pop_t2 = pop_by_ctry_yr_sex[(loc_full, 2023, sex)]
            ages = [a for a in AGE_ORDER if a in t1.index and a in t2.index
                    and a in pop_t1 and a in pop_t2]
            if len(ages) < 8:
                continue
            r1 = np.array([t1[a] for a in ages])
            r2 = np.array([t2[a] for a in ages])
            p1a = np.array([pop_t1[a] for a in ages])
            p2a = np.array([pop_t2[a] for a in ages])
            s1 = p1a / p1a.sum(); s2 = p2a / p2a.sum()
            c1 = np.sum(r1 * s1); c2 = np.sum(r2 * s2); tot = c2 - c1
            r_avg = (r1 + r2) / 2; s_avg = (s1 + s2) / 2
            aging = np.sum(r_avg * (s2 - s1))
            rate = np.sum((r2 - r1) * s_avg)
            rows.append(dict(measure=meas, sex=sex, country=loc,
                             crude_t1=c1, crude_t2=c2, total_change=tot,
                             aging_effect=aging, rate_effect=rate,
                             aging_pct=aging / tot * 100 if abs(tot) > 1e-10 else 0,
                             rate_pct=rate / tot * 100 if abs(tot) > 1e-10 else 0,
                             identity_residual=aging + rate - tot,
                             n_ages=len(ages)))

res = pd.DataFrame(rows)
os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
res.to_csv(OUT_CSV, index=False)
print(f"Wrote: {OUT_CSV}  ({len(res)} rows)")
print("Max identity residual:", res['identity_residual'].abs().max())

# --- Figure
COL_MA = '#3C7CB5'; COL_FA = '#A8C2E0'
COL_MR = '#E8703C'; COL_FR = '#F4B08C'
fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
axes = axes.flatten()
fig.subplots_adjust(wspace=0.28, hspace=0.50, top=0.87, bottom=0.12)
fig.suptitle('Sex-stratified Das Gupta Decomposition of Change in Crude ADOD Rate (1990–2023):\n'
             'Aging vs. Epidemiological Rate Effect by Sex',
             fontsize=13, fontweight='bold', y=0.965)
country_order = ['China', 'USA', 'Japan', 'UK', 'India', 'Brazil']
# Prevalence is omitted because GBD 2023 age-/sex-specific Prevalence is
# available only for 2023 in the public data extract; 1990 baseline cannot
# be reconstructed for sex-stratified decomposition.  The five tractable
# measures are plotted in a 2×3 grid with the final cell used for a
# summary table of Total changes.
meas_order = ['Incidence', 'Deaths', 'DALYs', 'YLDs', 'YLLs']

legend_handles = [
    plt.Rectangle((0, 0), 1, 1, fc=COL_MA, label='Male — Aging effect'),
    plt.Rectangle((0, 0), 1, 1, fc=COL_FA, label='Female — Aging effect'),
    plt.Rectangle((0, 0), 1, 1, fc=COL_MR, label='Male — Rate effect'),
    plt.Rectangle((0, 0), 1, 1, fc=COL_FR, label='Female — Rate effect'),
]
fig.legend(handles=legend_handles, loc='upper center', ncol=4,
           bbox_to_anchor=(0.5, 0.920), frameon=False, fontsize=8.5,
           columnspacing=1.8, handletextpad=0.6)

for idx, m in enumerate(meas_order):
    ax = axes[idx]
    sub = res[res['measure'] == m]
    male = sub[sub['sex'] == 'Male'].set_index('country').reindex(country_order)
    fem = sub[sub['sex'] == 'Female'].set_index('country').reindex(country_order)
    x = np.arange(len(country_order))
    w = 0.19

    # Stacked for each sex: aging (bottom) + rate (top)
    ax.bar(x - w / 2 - w * 0.55, male['aging_effect'], w, color=COL_MA,
           edgecolor='white', linewidth=0.4)
    ax.bar(x - w / 2 - w * 0.55, male['rate_effect'], w,
           bottom=male['aging_effect'], color=COL_MR,
           edgecolor='white', linewidth=0.4)
    ax.bar(x + w / 2 + w * 0.55, fem['aging_effect'], w, color=COL_FA,
           edgecolor='white', linewidth=0.4)
    ax.bar(x + w / 2 + w * 0.55, fem['rate_effect'], w,
           bottom=fem['aging_effect'], color=COL_FR,
           edgecolor='white', linewidth=0.4)

    # total ticks
    for xi, mrow, frow in zip(x, male.itertuples(), fem.itertuples()):
        for off, tot in [(-w / 2 - w * 0.55, mrow.total_change),
                          (w / 2 + w * 0.55, frow.total_change)]:
            ax.plot([xi + off - w / 2 - 0.02, xi + off + w / 2 + 0.02],
                    [tot, tot], color='black', linewidth=1.4, zorder=5)
    ax.axhline(0, color='black', linewidth=0.6, zorder=2)
    ax.set_xticks(x); ax.set_xticklabels(country_order, rotation=25, ha='right', fontsize=8.5)
    ax.set_title(m, fontsize=11, fontweight='bold', pad=6, loc='left')
    if idx % 3 == 0:
        ax.set_ylabel('Δ Crude rate per 100,000\n(1990 → 2023)', fontsize=8.8)
    ax.set_facecolor('#FAFAFA')
    ax.grid(True, axis='y', color='white', linewidth=0.8, zorder=0)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.text(-0.08, 1.08, chr(65 + idx), transform=ax.transAxes,
            fontsize=14, fontweight='bold', va='top', ha='left')

# Use the 6th cell for a compact summary table (Deaths, by sex, total change)
ax_s = axes[5]
ax_s.set_axis_off()
ax_s.text(0.5, 1.05, 'Summary — Δ crude Deaths rate per 100 000, 1990→2023',
          transform=ax_s.transAxes, ha='center', va='top',
          fontsize=10, fontweight='bold')
tab = res[res['measure'] == 'Deaths'].pivot_table(
    index='country', columns='sex', values='total_change').reindex(country_order)
tab_aging = res[res['measure'] == 'Deaths'].pivot_table(
    index='country', columns='sex', values='aging_pct').reindex(country_order)
table_txt = [f"{'Country':<8s}{'ΔF':>8s}{'ΔM':>8s}{'AgeF%':>8s}{'AgeM%':>8s}"]
for c in country_order:
    table_txt.append(
        f"{c:<8s}"
        f"{tab.loc[c, 'Female']:>+8.1f}"
        f"{tab.loc[c, 'Male']:>+8.1f}"
        f"{tab_aging.loc[c, 'Female']:>+8.0f}"
        f"{tab_aging.loc[c, 'Male']:>+8.0f}")
ax_s.text(0.04, 0.95, '\n'.join(table_txt), transform=ax_s.transAxes,
          family='monospace', fontsize=9, va='top', ha='left',
          bbox=dict(boxstyle='round,pad=0.5', facecolor='#FAFAFA',
                    edgecolor='#BBB', linewidth=0.8))

fig.text(0.5, 0.035,
         "Sex-specific Das Gupta two-factor decomposition of the 1990→2023 change in crude "
         "ADOD rate (per 100 000, ages 40–95+).  Each country has two stacked bars, for Male "
         "(left, darker) and Female (right, lighter); each stack is Aging effect (upper block) "
         "plus Rate effect (lower block), with the black tick marking the Total (= Aging + Rate).  "
         "Populations: UN WPP 2024 single-age, sex-specific, re-aggregated to 5-year groups.  "
         "Rates: GBD 2023 age- and sex-specific (40–95+).",
         ha='center', fontsize=7.2, color='#333', wrap=True)

for fmt in ['png', 'tiff']:
    plt.savefig(f"{FIG}/SFig_Decomposition_by_sex.{fmt}", dpi=300, facecolor='white')
plt.close()
print(f"Figure: {FIG}/SFig_Decomposition_by_sex.png/tiff")
