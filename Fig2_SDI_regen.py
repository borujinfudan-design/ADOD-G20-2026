# -*- coding: utf-8 -*-
"""Regenerate Fig2 — v6 (second audit-fixed):

Second-round audit fixes:
  1. Unified annotation-box position (top-left on ALL panels) and expanded
     y-axis upper margin by 35 % so the box never collides with data.
  2. Winsorised marker-size encoding (clip population at the 90th percentile
     and reduce s_max) to prevent China/India from visually dominating.
  3. Added a 1 000-resample bootstrap 95 % CI to Spearman R.
  4. Documented Bonferroni-corrected threshold (alpha = 0.05/8 = 6.25e-3) in
     each panel and added a '+' flag to associations that survive it.
  5. Added Cook's distance diagnostics (written to
     supplementary Table S2b); observations with D > 4/n are
     plotted with a red outline.
  6. Clipped the bootstrap CI band to the central 98 % of the SDI range to
     avoid visually misleading end-point fan-out.
  7. More aggressive adjustText (force_text=1.0) to resolve any remaining
     label collisions.
  8. Size-legend now reports absolute population values.
"""
import warnings
warnings.filterwarnings('ignore')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import spearmanr, f as f_dist
from adjustText import adjust_text
import os

BASE = "/Users/jinboru/Documents/pyplots/3. GBD/投稿最终版"
# Unified with Fig1 — single canonical data source under 01_GBD原始数据/.
# (Previously pointed at .../原始数据/our data/SDI-1/; file is byte-identical but
#  the split path caused confusion for replication reviewers.)
G20_ASR = f"{BASE}/01_GBD原始数据/alzheimer_gbd_g20_1990_2023.csv"
OUT_DIR = f"{BASE}/13_正文图表_v2"

# G20 SDI values: GBD 2021 Socio-demographic Index (1950-2021 dataset, IHME GHDx).
# Country-level values; "South Africa" replaces earlier placeholder "Southern Africa".
# Source: Global Burden of Disease 2021 SDI 1950-2021 (IHME, Seattle).
G20_SDI = {
    'United States of America': 0.920, 'Germany': 0.911, 'United Kingdom': 0.909,
    'Japan': 0.909, 'Canada': 0.913, 'Australia': 0.912, 'France': 0.902,
    'Italy': 0.882, 'Republic of Korea': 0.877,
    'Saudi Arabia': 0.759, 'Argentina': 0.750, 'Türkiye': 0.733,
    'Russian Federation': 0.722, 'China': 0.701, 'Brazil': 0.670,
    'Mexico': 0.669, 'South Africa': 0.626, 'Indonesia': 0.614, 'India': 0.552,
}

# G20 population (millions) 2023 — UN WPP 2024 mid-year estimates.
G20_POP_MIL = {
    'United States of America': 334.9, 'Germany': 83.3, 'United Kingdom': 67.3,
    'Japan': 125.4, 'Canada': 39.1, 'Australia': 26.3, 'France': 64.8,
    'Italy': 58.9, 'Republic of Korea': 51.7, 'Saudi Arabia': 36.9,
    'Argentina': 46.2, 'Türkiye': 85.3, 'Russian Federation': 143.4,
    'China': 1410.7, 'Brazil': 215.3, 'Mexico': 128.5,
    'South Africa': 60.4, 'Indonesia': 277.5, 'India': 1417.2,
}

COUNTRY_CODE = {
    'United States of America': 'USA', 'Germany': 'DEU', 'United Kingdom': 'UK',
    'Japan': 'JPN', 'Canada': 'CAN', 'Australia': 'AUS', 'France': 'FRA',
    'Italy': 'ITA', 'Republic of Korea': 'KOR', 'Saudi Arabia': 'SAU',
    'Argentina': 'ARG', 'Türkiye': 'TUR', 'Russian Federation': 'RUS',
    'China': 'CHN', 'Brazil': 'BRA', 'Mexico': 'MEX', 'South Africa': 'ZAF',
    'Indonesia': 'IDN', 'India': 'IND',
}

HIGHLIGHT = {
    'China': '#E41A1C', 'United States of America': '#377EB8',
    'Japan': '#4DAF4A', 'United Kingdom': '#984EA3',
    'India': '#FF7F00', 'Brazil': '#A65628',
}

MEASURES = [
    ('Prevalence', 'A', 'E'),
    ('Incidence', 'B', 'F'),
    ('Deaths', 'C', 'G'),
    ('DALYs (Disability-Adjusted Life Years)', 'D', 'H'),
]
MEASURE_LABEL = {
    'Prevalence': 'Prevalence',
    'Incidence': 'Incidence',
    'Deaths': 'Mortality',
    'DALYs (Disability-Adjusted Life Years)': 'DALYs',
}

# Bonferroni threshold: 2 rows x 4 measures = 8 Spearman tests
BONF_ALPHA = 0.05 / 8


# --- Load data ---
df = pd.read_csv(G20_ASR)
df_asr = df[(df['age_name'] == 'Age-standardized') &
            (df['sex_name'] == 'Both') &
            (df['metric_name'] == 'Rate')].copy()


def compute_aapc(series):
    series = series.sort_values('year')
    if len(series) < 2:
        return np.nan
    y = np.log(series['val'].values)
    x = series['year'].values
    slope = np.polyfit(x, y, 1)[0]
    return (np.exp(slope) - 1) * 100


rows = []
for loc in G20_SDI:
    for mfull, _, _ in MEASURES:
        sub = df_asr[(df_asr['location_name'] == loc) & (df_asr['measure_name'] == mfull)]
        if len(sub) < 2:
            continue
        asr_2023 = sub[sub['year'] == 2023]['val'].iloc[0] if len(sub[sub['year'] == 2023]) else np.nan
        aapc = compute_aapc(sub)
        rows.append(dict(location=loc, measure=mfull, sdi=G20_SDI[loc],
                         asr_2023=asr_2023, aapc=aapc,
                         pop=G20_POP_MIL.get(loc, np.nan)))
data = pd.DataFrame(rows)
print(f"n countries: {data['location'].nunique()}")


# --- Statistics ---
def weighted_spearman(x, y, w):
    rx = pd.Series(x).rank().values
    ry = pd.Series(y).rank().values
    w = np.asarray(w, float)
    w = w / w.sum()
    mx = np.sum(w * rx); my = np.sum(w * ry)
    cov = np.sum(w * (rx - mx) * (ry - my))
    vx = np.sum(w * (rx - mx) ** 2)
    vy = np.sum(w * (ry - my) ** 2)
    return cov / np.sqrt(vx * vy) if vx > 0 and vy > 0 else np.nan


def poly_ftest(x, y, deg):
    n = len(x)
    if n <= deg + 1:
        return np.nan, np.nan
    X = np.vander(x, deg + 1, increasing=True)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X @ coef
    ss_res = np.sum((y - yhat) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    if ss_tot == 0:
        return np.nan, np.nan
    r2 = 1 - ss_res / ss_tot
    adj = 1 - (1 - r2) * (n - 1) / (n - deg - 1)
    k = deg
    if ss_res <= 0:
        return adj, 0.0
    F = (r2 / k) / ((1 - r2) / (n - k - 1))
    p = 1 - f_dist.cdf(F, k, n - k - 1)
    return adj, p


def bootstrap_spearman_ci(x, y, n_boot=1000, seed=123):
    rng = np.random.default_rng(seed)
    n = len(x)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        r, _ = spearmanr(x[idx], y[idx])
        if np.isfinite(r):
            boots.append(r)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return lo, hi


def cooks_distance(x, y, deg):
    """Cook's distance for OLS polynomial of given degree."""
    X = np.vander(x, deg + 1, increasing=True)
    p = X.shape[1]
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X @ coef
    resid = y - yhat
    mse = np.sum(resid ** 2) / (len(y) - p)
    # Hat matrix diagonals
    try:
        H = X @ np.linalg.inv(X.T @ X) @ X.T
        h = np.diag(H)
    except np.linalg.LinAlgError:
        return np.full_like(y, np.nan, dtype=float)
    D = (resid ** 2 / (p * mse)) * (h / (1 - h) ** 2)
    return D


stat_records = []
cooks_records = []
for mfull, _, _ in MEASURES:
    sub = data[data['measure'] == mfull].dropna(subset=['asr_2023', 'aapc', 'pop'])
    x = sub['sdi'].values
    # ASR analyses
    y_asr = sub['asr_2023'].values
    sR_asr, sp_asr = spearmanr(x, y_asr)
    lo_asr, hi_asr = bootstrap_spearman_ci(x, y_asr)
    wR_asr = weighted_spearman(x, y_asr, sub['pop'])
    adj2_asr, p2_asr = poly_ftest(x, y_asr, 2)
    # AAPC analyses
    y_aapc = sub['aapc'].values
    sR_aapc, sp_aapc = spearmanr(x, y_aapc)
    lo_aapc, hi_aapc = bootstrap_spearman_ci(x, y_aapc)
    wR_aapc = weighted_spearman(x, y_aapc, sub['pop'])
    adj1_aapc, p1_aapc = poly_ftest(x, y_aapc, 1)
    # Cook's distance
    D_asr = cooks_distance(x, y_asr, 2)
    D_aapc = cooks_distance(x, y_aapc, 1)
    for i, loc in enumerate(sub['location'].values):
        cooks_records.append(dict(measure=MEASURE_LABEL[mfull], location=loc,
                                   cook_D_ASR_quadratic=round(float(D_asr[i]), 4),
                                   cook_D_AAPC_linear=round(float(D_aapc[i]), 4)))
    stat_records.append(dict(
        measure=MEASURE_LABEL[mfull],
        spearman_R_ASR=round(sR_asr, 3),
        spearman_R_ASR_95CI=f"[{lo_asr:.3f}, {hi_asr:.3f}]",
        P_ASR=round(sp_asr, 4),
        bonferroni_pass_ASR=('yes' if sp_asr < BONF_ALPHA else 'no'),
        pop_weighted_R_ASR=round(wR_asr, 3),
        quadratic_adjR2_ASR=round(adj2_asr, 3),
        quadratic_Ftest_P_ASR=round(p2_asr, 4),
        spearman_R_AAPC=round(sR_aapc, 3),
        spearman_R_AAPC_95CI=f"[{lo_aapc:.3f}, {hi_aapc:.3f}]",
        P_AAPC=round(sp_aapc, 4),
        bonferroni_pass_AAPC=('yes' if sp_aapc < BONF_ALPHA else 'no'),
        pop_weighted_R_AAPC=round(wR_aapc, 3),
        linear_adjR2_AAPC=round(adj1_aapc, 3),
        linear_Ftest_P_AAPC=round(p1_aapc, 4),
    ))
stat_df = pd.DataFrame(stat_records)
cooks_df = pd.DataFrame(cooks_records)
os.makedirs(f"{OUT_DIR}/补充材料", exist_ok=True)
stat_df.to_csv(f"{OUT_DIR}/补充材料/S2b_SDI_weighted_Spearman.csv", index=False)
cooks_df.to_csv(f"{OUT_DIR}/补充材料/S2c_SDI_Cooks_distance.csv", index=False)
print(f"\nBonferroni threshold alpha = 0.05/8 = {BONF_ALPHA:.4f}\n")
print(stat_df.to_string())
print("\nCook's distance threshold = 4/19 =", round(4 / 19, 4))
print(cooks_df[cooks_df[['cook_D_ASR_quadratic', 'cook_D_AAPC_linear']].max(axis=1) > 4 / 19])


# --- Polynomial fit with bootstrap 95% CI ---
def polyfit_boot(x, y, deg, n_boot=1000, n_grid=100, seed=42):
    # CI only within central 98% of SDI range to avoid end-point fanning
    lo_x, hi_x = np.percentile(x, [1, 99])
    xs_full = np.linspace(x.min(), x.max(), n_grid)
    xs_ci = np.linspace(lo_x, hi_x, n_grid)
    c = np.polyfit(x, y, deg)
    yhat_full = np.polyval(c, xs_full)
    yhat_ci = np.polyval(c, xs_ci)
    rng = np.random.default_rng(seed)
    boot = np.empty((n_boot, n_grid))
    n = len(x)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        try:
            cb = np.polyfit(x[idx], y[idx], deg)
            boot[b] = np.polyval(cb, xs_ci)
        except Exception:
            boot[b] = yhat_ci
    lo = np.nanpercentile(boot, 2.5, axis=0)
    hi = np.nanpercentile(boot, 97.5, axis=0)
    return xs_full, yhat_full, xs_ci, lo, hi


def size_scale_winsor(p_arr, s_min=40, s_max=170, winsor_pct=90):
    """Winsorise pop at given percentile to avoid CHN/IND domination."""
    p = np.asarray(p_arr, float)
    cap = np.nanpercentile(p, winsor_pct)
    p_w = np.clip(p, None, cap)
    s = np.sqrt(p_w)
    s = (s - s.min()) / (s.max() - s.min() + 1e-9)
    return s_min + s * (s_max - s_min)


def plot_one(ax, xcol, ycol, title, panel_id, subset, ylabel, deg, cook_col_key):
    sub = subset.dropna(subset=[xcol, ycol, 'pop']).copy()
    x = sub[xcol].values
    y = sub[ycol].values
    pop = sub['pop'].values
    sizes = size_scale_winsor(pop)

    # Cook's distance outlier flag
    D = cooks_distance(x, y, deg)
    cook_thresh = 4 / len(x)
    outlier_mask = D > cook_thresh

    xr = x.max() - x.min()
    yr = y.max() - y.min()
    xlim = (x.min() - 0.05 * xr, x.max() + 0.05 * xr)
    # Fixed 35% top headroom so stats box in top-left never collides with data
    ylim = (y.min() - 0.12 * yr, y.max() + 0.42 * yr)
    ax.set_xlim(xlim); ax.set_ylim(ylim)

    # Polynomial fit (full range) with bootstrap CI (clipped to central 98%)
    if len(x) >= max(5, deg + 2):
        xs_full, yh_full, xs_ci, lo, hi = polyfit_boot(x, y, deg, n_boot=1000)
        ax.fill_between(xs_ci, lo, hi, color='#999999', alpha=0.18,
                        zorder=2, linewidth=0)
        ax.plot(xs_full, yh_full, color='#222', linewidth=1.3, zorder=3,
                linestyle='-')
        # Dashed extension outside CI range
        mask_out = (xs_full < xs_ci.min()) | (xs_full > xs_ci.max())
        if mask_out.any():
            ax.plot(xs_full[mask_out], yh_full[mask_out],
                    color='#222', linewidth=1.0, zorder=3, linestyle=':')

    # Scatter: non-highlight grey, highlight coloured, Cook's-D outliers red-ringed
    is_h = sub['location'].isin(HIGHLIGHT).values
    # Non-highlight
    ax.scatter(x[~is_h], y[~is_h], s=sizes[~is_h],
               facecolor='#CCCCCC', edgecolor='white', linewidth=0.6,
               alpha=0.85, zorder=4)
    # Cook-outlier ring (behind markers)
    if outlier_mask.any():
        ax.scatter(x[outlier_mask], y[outlier_mask], s=sizes[outlier_mask] * 1.5,
                   facecolor='none', edgecolor='#D62728', linewidth=1.2,
                   linestyle='--', zorder=3.5)
    # Highlight countries
    for loc, col in HIGHLIGHT.items():
        mask = (sub['location'] == loc).values
        if mask.any():
            ax.scatter(x[mask], y[mask], s=sizes[mask],
                       facecolor=col, edgecolor='white', linewidth=1.1,
                       alpha=0.95, zorder=5)

    # Labels for 6 highlight countries (adjustText)
    texts = []
    for loc, col in HIGHLIGHT.items():
        row = sub[sub['location'] == loc]
        if len(row) == 0:
            continue
        xi = row[xcol].iloc[0]; yi = row[ycol].iloc[0]
        code = COUNTRY_CODE[loc]
        texts.append(ax.text(xi, yi, code, fontsize=9, fontweight='bold',
                              color=col, zorder=7,
                              bbox=dict(boxstyle='round,pad=0.18',
                                        facecolor='white', edgecolor='none',
                                        alpha=0.85)))
    if texts:
        adjust_text(
            texts, ax=ax,
            arrowprops=dict(arrowstyle='-', color='#777', lw=0.5, alpha=0.55,
                            shrinkA=6, shrinkB=4),
            expand_points=(1.8, 2.0), expand_text=(1.3, 1.5),
            force_text=(1.0, 1.2), force_points=(0.6, 0.9),
            only_move={'points': 'xy', 'text': 'xy'},
        )

    # Unified TOP-LEFT annotation box (Spearman + bootstrap CI + F-test)
    r, p = spearmanr(x, y)
    r_lo, r_hi = bootstrap_spearman_ci(x, y)
    # Significance flags: * (<0.05), ** (<0.01), +Bonferroni
    flags = ''
    if p < 0.01: flags += '**'
    elif p < 0.05: flags += '*'
    else: flags += 'ns'
    if p < BONF_ALPHA: flags += '†'
    adjR2, fp = poly_ftest(x, y, deg)
    fsig = '**' if fp < 0.01 else ('*' if fp < 0.05 else 'ns')
    label_deg = 'Quadratic' if deg == 2 else 'Linear'

    ax.text(0.02, 0.98,
            f'Spearman R = {r:+.3f} {flags}\n'
            f'  95% CI [{r_lo:+.3f}, {r_hi:+.3f}]\n'
            f'  P = {p:.3f}  (Bonf. α = {BONF_ALPHA:.4f})\n'
            f'{label_deg} fit: adj R² = {adjR2:.3f}\n'
            f'  F-test P = {fp:.3f} {fsig}\n'
            f'n = {len(sub)}',
            transform=ax.transAxes, ha='left', va='top', fontsize=8.3,
            family='DejaVu Sans',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                      edgecolor='#bbbbbb', alpha=0.96, linewidth=0.5))

    ax.set_title(title, fontsize=11, fontweight='bold', pad=6)
    ax.set_xlabel('Socio-demographic Index (SDI)', fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_facecolor('white')
    ax.grid(True, axis='y', color='#EFEFEF', linewidth=0.6, zorder=0)
    ax.text(-0.13, 1.08, panel_id, transform=ax.transAxes,
            fontsize=14, fontweight='bold', va='top')


plt.rcParams.update({'font.family': 'Arial', 'font.size': 9,
                      'axes.linewidth': 0.6, 'figure.dpi': 300,
                      'savefig.dpi': 300, 'savefig.bbox': 'tight'})

fig, axes = plt.subplots(2, 4, figsize=(19, 10.5))
fig.subplots_adjust(hspace=0.42, wspace=0.30, top=0.86, bottom=0.08)
fig.suptitle('ADOD Burden in G20 Countries: Association with Socio-demographic Development',
             fontsize=14, fontweight='bold', y=0.965)

# Unified figure-level legend (now with numeric population values)
legend_h = [
    Line2D([0], [0], marker='o', color='w', markerfacecolor=col,
           markeredgecolor='white', markeredgewidth=0.9,
           markersize=10, label=COUNTRY_CODE[loc])
    for loc, col in HIGHLIGHT.items()
] + [
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#CCCCCC',
           markeredgecolor='white', markersize=8, label='Other G20'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#999999',
           markeredgecolor='white', markersize=5, label='Pop ≈ 50 M'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#999999',
           markeredgecolor='white', markersize=8, label='Pop ≈ 250 M'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#999999',
           markeredgecolor='white', markersize=11,
           label='Pop ≥ 500 M (winsorised)'),
    Line2D([0], [0], color='#222', linewidth=1.3, label='Polynomial fit'),
    Line2D([0], [0], color='#222', linewidth=1.0, linestyle=':',
           label='Fit outside CI range'),
    Line2D([0], [0], marker='s', color='w', markerfacecolor='#999999',
           markeredgecolor='none', markersize=10, alpha=0.35,
           label='95% CI (1 k bootstrap)'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='none',
           markeredgecolor='#D62728', markeredgewidth=1.2, markersize=10,
           label="Cook's D > 4/n"),
]
fig.legend(handles=legend_h, loc='upper center', ncol=8,
           bbox_to_anchor=(0.5, 0.935), frameon=False, fontsize=7.8)

for idx, (mfull, top_id, bot_id) in enumerate(MEASURES):
    sub = data[data['measure'] == mfull]
    lbl = MEASURE_LABEL[mfull]
    plot_one(axes[0][idx], 'sdi', 'asr_2023', f'{lbl} (2023 ASR)',
             top_id, sub, 'ASR per 100,000', deg=2,
             cook_col_key='cook_D_ASR_quadratic')
    plot_one(axes[1][idx], 'sdi', 'aapc', f'{lbl} AAPC (1990–2023)',
             bot_id, sub, 'AAPC (% per year)', deg=1,
             cook_col_key='cook_D_AAPC_linear')

# Global footnote on multiple-testing / flags
fig.text(0.5, 0.015,
         ('Annotation flags: * P < 0.05; ** P < 0.01; '
          '† survives Bonferroni correction (α = 0.05/8 = 6.25 × 10⁻³); '
          'ns = not significant.  '
          "Bootstrap 95 % CI clipped to central 98 % of SDI range; "
          "dashed line = extrapolation."),
         ha='center', fontsize=8, color='#333')

for fmt in ['png', 'tiff']:
    out_path = os.path.join(OUT_DIR, f'Fig2_SDI_Correlation.{fmt}')
    fig.savefig(out_path, format=fmt, dpi=300, facecolor='white')
    print(f"Saved: {out_path}")
plt.close()
