# -*- coding: utf-8 -*-
"""Regenerate Fig 1 v6 (methodology-hardened).

Fixes over v5:
  1. Overall AAPC: now read directly from NCI Joinpoint v5.1.0.0 canonical
     output (02_Joinpoint回归/<Loc>/<Measure>_AAPC.csv) instead of log-linear
     slope approximation.  Includes 95 % CI from Joinpoint.
  2. Legend text corrected: 'population-weighted mean of 19 G20 members'
     (was incorrectly labelled 'mean of 19 members' in v5).
  3. APC label collision avoidance for short segments (<=4y):
       - vertical ladder offset by half-line
       - leader lines connecting label to segment midpoint when offset is large
  4. COVID-19 label: horizontal text above 2020 line (outside data region),
     not rotated vertical (which collided with panels C).
  5. Joinpoint diamond markers enlarged (36pt) and outlined.
  6. Y-axis extended in top panels to accommodate the horizontal COVID text
     at the top without collision with trend/UI band.
"""
import warnings; warnings.filterwarnings('ignore')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import re
import os

BASE = "/Users/jinboru/Documents/pyplots/3. GBD/投稿最终版"
G20_FILE = f"{BASE}/01_GBD原始数据/alzheimer_gbd_g20_1990_2023.csv"
IHME_TOTAL = f"{BASE}/01_GBD原始数据/gbd_total_data.csv"   # IHME-provided 'G20' aggregate
JOINPOINT_APC = f"{BASE}/13_正文图表_v2/补充材料/S3_Joinpoint_APC.csv"
JOINPOINT_DIR = f"{BASE}/02_Joinpoint回归"
OUT_DIR = f"{BASE}/13_正文图表_v2"

G20_MEMBERS = [
    'United States of America', 'Germany', 'United Kingdom', 'Japan',
    'Canada', 'Australia', 'France', 'Italy', 'Republic of Korea',
    'Saudi Arabia', 'Argentina', 'Türkiye', 'Russian Federation',
    'China', 'Brazil', 'Mexico', 'South Africa', 'Indonesia', 'India',
]

# v7 (2026-04-20) — unified the G20 series with Fig 4 / Fig 5:
#   v6 computed "G20 ASR" as population-weighted mean of the 19 member ASRs
#   using each country's All-ages population as weight. That is a simplified
#   pooling device but is NOT identical to IHME's official G20 aggregate,
#   which is computed at age-specific resolution (aggregate_cases ÷ aggregate
#   population) with WHO 2000 standard age weighting. Both Fig 4 (backtest)
#   and Fig 5 (forecast) rely on the IHME G20 aggregate directly, so keeping
#   Fig 1 on the simplified pooling formula introduced a ~8–10% numerical
#   inconsistency with the downstream figures (e.g. 2023 ASIR 115.7 vs
#   IHME 126.3). v7 therefore adopts the IHME G20 aggregate series for Fig 1
#   so all three figures share one canonical definition of "G20".

MEASURES_DISPLAY = [
    ('Incidence', 'Incidence', 'A', 'E', 'Incidence ASR', 'Incidence APC'),
    ('Prevalence', 'Prevalence', 'B', 'F', 'Prevalence ASR', 'Prevalence APC'),
    ('Deaths', 'Deaths', 'C', 'G', 'Mortality ASR', 'Mortality APC'),
    ('DALYs (Disability-Adjusted Life Years)', 'DALYs', 'D', 'H',
     'DALYs ASR', 'DALYs APC'),
]
# map our Measure code to Joinpoint folder filename stem
JP_FILE_STEM = {'Incidence': 'Incidence', 'Prevalence': 'Prevalence',
                'Deaths': 'Deaths', 'DALYs': 'DALYs'}

COL = {'China': '#D62728', 'G20': '#4C72B0'}


# --- Load GBD ASR data
df = pd.read_csv(G20_FILE)
asr = df[(df['age_name'] == 'Age-standardized') &
        (df['sex_name'] == 'Both') & (df['metric_name'] == 'Rate')].copy()
china = asr[asr['location_name'] == 'China']

# --- Load IHME official G20 aggregate (v7: replaces simplified pop-weighted mean)
ihme = pd.read_csv(IHME_TOTAL, low_memory=False)
measure_alias = {
    'Incidence': 'Incidence',
    'Prevalence': 'Prevalence',
    'Deaths': 'Deaths',
    'DALYs (Disability-Adjusted Life Years)': 'DALYs',
}
g20_rows = ihme[(ihme['location'] == 'G20') &
                (ihme['age'] == 'Age-standardized') &
                (ihme['sex'] == 'Both') &
                (ihme['metric'] == 'Rate')].copy()
g20_rows = g20_rows[g20_rows['measure'].isin(measure_alias.values())]
g20_rows['measure_name'] = g20_rows['measure'].map(
    {v: k for k, v in measure_alias.items()})
g20 = g20_rows[['measure_name', 'year', 'val', 'upper', 'lower']].sort_values(
    ['measure_name', 'year']).reset_index(drop=True)
assert (g20.groupby('measure_name')['year'].nunique() == 34).all(), \
    "IHME G20 aggregate: expected 34 years per measure"


# --- Load APC segments
jp = pd.read_csv(JOINPOINT_APC)
jp = jp[jp['Sex'] == 'Both'].copy()


def parse_period(s):
    m = re.match(r'(\d{4})[–-](\d{4})', s)
    return int(m.group(1)), int(m.group(2))

def parse_apc(s):
    m = re.match(r'([-+]?\d+\.?\d*)\s*\(\s*([-+]?\d+\.?\d*)\s*-\s*([-+]?\d+\.?\d*)\s*\)(\*?)', s)
    if m:
        return float(m.group(1)), float(m.group(2)), float(m.group(3)), (m.group(4) == '*')
    return np.nan, np.nan, np.nan, False

jp[['start', 'end']] = jp['Period'].apply(lambda s: pd.Series(parse_period(s)))
jp[['apc', 'apc_lo', 'apc_hi', 'sig']] = jp['APC (95% CI)'].apply(
    lambda s: pd.Series(parse_apc(s)))


# --- Load NCI Joinpoint canonical AAPC 95% CI
def load_canonical_aapc(loc, measure):
    folder = 'China' if loc == 'China' else 'G20'
    fn = f"{JOINPOINT_DIR}/{folder}/{JP_FILE_STEM[measure]}_AAPC.csv"
    tab = pd.read_csv(fn)
    row = tab[tab['sex'] == 'Both'].iloc[0]
    return float(row['AAPC']), float(row['AAPC_LCI']), float(row['AAPC_UCI']), \
           int(row['Statistically Significant (0=No  1=Yes)'])


# --- Plot
plt.rcParams.update({'font.family': 'Arial', 'font.size': 9,
                      'axes.linewidth': 0.6, 'figure.dpi': 300,
                      'savefig.dpi': 300, 'savefig.bbox': 'tight'})

fig, axes = plt.subplots(2, 4, figsize=(18, 10))
fig.subplots_adjust(hspace=0.45, wspace=0.30, top=0.86, bottom=0.09)
fig.suptitle('Age-standardized Rate Trends (1990–2023) and Joinpoint APC Analysis '
             'for ADOD: China vs G20 Aggregate',
             fontsize=13, fontweight='bold', y=0.965)

from matplotlib.patches import Patch
legend_handles = [
    Line2D([0], [0], color=COL['China'], linewidth=1.8, label='China'),
    Line2D([0], [0], color=COL['G20'], linestyle='--', linewidth=1.6,
           label='G20 aggregate (IHME official, 19 members)'),
    Line2D([0], [0], marker='D', color='w', markerfacecolor='#444',
           markeredgecolor='white', markersize=8.5, label='Joinpoint breakpoint'),
    Patch(facecolor='#888', alpha=0.25,
          label='95% UI (top row) / 95% CI of APC (bottom row)'),
    Line2D([0], [0], color='#555', linestyle=':', linewidth=0.9,
           label='COVID-19 onset (2020)'),
    Line2D([0], [0], marker=r'$\ast$', color='#333', linestyle='None',
           markersize=9, label='APC / AAPC P < 0.05'),
]
fig.legend(handles=legend_handles, loc='upper center', ncol=3,
           bbox_to_anchor=(0.5, 0.935), frameon=False, fontsize=8.7,
           columnspacing=2.0, handletextpad=0.8)


def plot_trend(ax, measure_asr, measure_jp, title, panel_id):
    sub_c = china[china['measure_name'] == measure_asr].sort_values('year')
    sub_g = g20[g20['measure_name'] == measure_asr].sort_values('year')

    ax.fill_between(sub_c['year'], sub_c['lower'], sub_c['upper'],
                    color=COL['China'], alpha=0.10, zorder=1, linewidth=0)
    ax.fill_between(sub_g['year'], sub_g['lower'], sub_g['upper'],
                    color=COL['G20'], alpha=0.10, zorder=1, linewidth=0)

    ax.plot(sub_c['year'], sub_c['val'], color=COL['China'],
            linewidth=1.8, zorder=3)
    ax.plot(sub_g['year'], sub_g['val'], color=COL['G20'], linestyle='--',
            linewidth=1.5, zorder=3)

    y_min = min(sub_c['val'].min(), sub_g['val'].min())
    y_max = max(sub_c['val'].max(), sub_g['val'].max())
    yr = y_max - y_min
    # top headroom for horizontal COVID label
    ax.set_ylim(y_min - 0.10 * yr, y_max + 0.32 * yr)
    ax.set_xlim(1989, 2024)

    for loc, sub in [('China', sub_c), ('G20', sub_g)]:
        jp_sub = jp[(jp['Location'] == loc) & (jp['Measure'] == measure_jp)]
        breakpoints = sorted(set(jp_sub['start'].tolist() + jp_sub['end'].tolist()))
        breakpoints = [b for b in breakpoints if 1990 < b < 2023]
        for bp in breakpoints:
            row = sub[sub['year'] == bp]
            if len(row):
                ax.scatter(bp, row['val'].iloc[0], marker='D',
                           s=46, facecolor=COL[loc], edgecolor='white',
                           linewidth=1.0, zorder=5)

    # COVID line + HORIZONTAL label at top
    ax.axvline(2020, color='#555', linestyle=':', linewidth=0.9,
               alpha=0.65, zorder=2)
    y_top = ax.get_ylim()[1]
    ax.text(2020, y_top - 0.03 * yr, 'COVID-19',
            color='#555', fontsize=6.8, va='top', ha='center', alpha=0.85,
            bbox=dict(boxstyle='round,pad=0.15', facecolor='white',
                      edgecolor='none', alpha=0.75))

    ax.set_title(title, fontsize=10.5, fontweight='bold', loc='left', pad=4)
    ax.set_xlabel('Year', fontsize=9)
    ax.set_ylabel('ASR per 100,000', fontsize=9)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.grid(True, axis='y', color='#EFEFEF', linewidth=0.5, zorder=0)
    ax.text(-0.15, 1.08, panel_id, transform=ax.transAxes,
            fontsize=14, fontweight='bold', va='top')


def place_apc_label(ax, x, y, text, color, yr_range, occupied, prefer_dir=+1):
    """Place label at (x,y) with vertical offset avoiding occupied bboxes.
    prefer_dir=+1 (above), -1 (below) bias."""
    base_off = 0.055 * yr_range
    # ladder biased in preferred direction
    if prefer_dir > 0:
        ladder = [base_off, 2.0 * base_off, 3.0 * base_off,
                  -base_off, -2.0 * base_off, -3.0 * base_off, 4.0 * base_off]
    else:
        ladder = [-base_off, -2.0 * base_off, -3.0 * base_off,
                  base_off, 2.0 * base_off, 3.0 * base_off, -4.0 * base_off]
    final_y = y + ladder[0]
    for off in ladder:
        cand_y = y + off
        conflict = any(abs(cand_y - oy) < 0.045 * yr_range
                       and abs(x - ox) < 3.0 for (ox, oy) in occupied)
        if not conflict:
            final_y = cand_y
            break

    va = 'bottom' if final_y > y else 'top'
    if abs(final_y - y) > 1.6 * base_off:
        ax.plot([x, x], [y, final_y - np.sign(final_y - y) * 0.015 * yr_range],
                color=color, linewidth=0.5, alpha=0.55, zorder=5)
    ax.text(x, final_y, text, color=color, fontsize=7.0,
            ha='center', va=va,
            fontweight='bold' if '*' in text else 'normal',
            bbox=dict(boxstyle='round,pad=0.12',
                      facecolor='white', edgecolor='none', alpha=0.92),
            zorder=7)
    occupied.append((x, final_y))


def plot_apc_step(ax, measure_asr, measure_jp, title, panel_id):
    all_apc_ci = []; jp_by_loc = {}
    for loc in ['China', 'G20']:
        sub = jp[(jp['Location'] == loc) &
                 (jp['Measure'] == measure_jp)].sort_values('start')
        jp_by_loc[loc] = sub
        all_apc_ci.extend(sub['apc_lo'].tolist())
        all_apc_ci.extend(sub['apc_hi'].tolist())
    if all_apc_ci:
        y_lo = min(all_apc_ci + [0]) - 0.3
        y_hi = max(all_apc_ci + [0])
        yr = y_hi - y_lo
        ax.set_ylim(y_lo - 0.1 * yr, y_hi + 0.70 * yr)

    ax.axhline(0, color='#333', linewidth=0.7, zorder=2, alpha=0.6)
    yr_range = ax.get_ylim()[1] - ax.get_ylim()[0]
    occupied = []

    # plot lines first (both locs)
    for loc, col, linestyle in [('China', COL['China'], '-'),
                                 ('G20', COL['G20'], '--')]:
        sub = jp_by_loc[loc]
        if len(sub) == 0:
            continue
        for _, r in sub.iterrows():
            xs = np.array([r['start'], r['end']])
            ax.fill_between(xs, [r['apc_lo']] * 2, [r['apc_hi']] * 2,
                            color=col, alpha=0.13, zorder=3, linewidth=0)
            ax.plot(xs, [r['apc']] * 2, color=col, linestyle=linestyle,
                    linewidth=2.4, zorder=5,
                    alpha=(1.0 if r['sig'] else 0.50))
    # labels — China biased above, G20 biased below
    for loc, col, dir_bias in [('China', COL['China'], +1),
                                ('G20', COL['G20'], -1)]:
        sub = jp_by_loc[loc]
        for _, r in sub.iterrows():
            mid_x = (r['start'] + r['end']) / 2
            flag = '*' if r['sig'] else ''
            place_apc_label(ax, mid_x, r['apc'],
                            f"{r['apc']:+.2f}{flag}",
                            col, yr_range, occupied,
                            prefer_dir=dir_bias)

    ax.axvline(2020, color='#555', linestyle=':', linewidth=0.9,
               alpha=0.65, zorder=2)

    # NCI canonical AAPC 95% CI
    c_a, c_lo, c_hi, c_sig = load_canonical_aapc('China', measure_jp)
    g_a, g_lo, g_hi, g_sig = load_canonical_aapc('G20', measure_jp)
    c_flag = '*' if c_sig else ''
    g_flag = '*' if g_sig else ''
    ax.text(0.02, 0.98,
            f'Overall AAPC 1990–2023 (NCI Joinpoint v5.1)\n'
            f'  China: {c_a:+.2f}% [{c_lo:+.2f}, {c_hi:+.2f}]{c_flag}\n'
            f'  G20  : {g_a:+.2f}% [{g_lo:+.2f}, {g_hi:+.2f}]{g_flag}',
            transform=ax.transAxes, ha='left', va='top', fontsize=7.3,
            family='monospace',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                      edgecolor='#cccccc', alpha=0.95))

    ax.set_xlim(1989, 2024)
    ax.set_title(title, fontsize=10.5, fontweight='bold', loc='left', pad=4)
    ax.set_xlabel('Year', fontsize=9)
    ax.set_ylabel('APC (% per year)', fontsize=9)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.grid(True, axis='y', color='#EFEFEF', linewidth=0.5, zorder=0)
    ax.text(-0.15, 1.08, panel_id, transform=ax.transAxes,
            fontsize=14, fontweight='bold', va='top')


for idx, (m_asr, m_jp, top_id, bot_id, ttop, tbot) in enumerate(MEASURES_DISPLAY):
    plot_trend(axes[0][idx], m_asr, m_jp, ttop, top_id)
    plot_apc_step(axes[1][idx], m_asr, m_jp, tbot, bot_id)


fig.text(0.5, 0.01,
         "Top row: Age-standardized rates (ASR per 100,000) with 95 % uncertainty intervals "
         "(shaded); diamonds = Joinpoint breakpoints (NCI Joinpoint v5.1.0.0, Monte-Carlo "
         "permutation, ≤4 joinpoints).  "
         "Bottom row: Joinpoint APC step-plot with 95 % CI ribbons; overall AAPC (1990–2023) "
         "with 95 % CI is taken directly from NCI Joinpoint canonical output "
         "(segment-weighted geometric mean, not log-linear slope).  "
         "G20 aggregate = IHME official regional aggregate (age-specific cases ÷ population, WHO 2000-weighted); identical to the series used in Fig 4 and the aggregate referenced in Fig 5 methodology.  "
         "*APC / AAPC P < 0.05.  Vertical dotted line = 2020 (COVID-19 onset).",
         ha='center', fontsize=7.3, color='#333', wrap=True)

for fmt in ['png', 'tiff']:
    out_path = os.path.join(OUT_DIR, f'Fig1_ASR_Trends_Joinpoint.{fmt}')
    fig.savefig(out_path, format=fmt, dpi=300, facecolor='white')
    print(f"Saved: {out_path}")
plt.close()
