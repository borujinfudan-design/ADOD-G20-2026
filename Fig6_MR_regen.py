"""Fig 6 rebuild (v2) — MR of 14 Lancet-aligned modifiable risk factors.

Fixes relative to the prior `MR_v4_plots.py` version:
  M-1.  Three-tier significance colouring in Panel A:
          • Bonferroni-passed (P < 0.05/14 = 3.57e-3) — saturated red/blue
          • Nominal-only     (0.05/14 ≤ P < 0.05)     — muted red/blue
          • Non-significant  (P ≥ 0.05)               — neutral grey
  M-2.  Panels A / B / C share one Y-axis ordering (Panel A's OR-ascending).
  M-3.  Bonferroni threshold annotated in Panel A.

  V-1.  X-axis log scale uses scalar labels (0.5, 0.7, 1.0, 1.5, 2.0).
  V-2.  Panel B colorbar is horizontal under the heatmap with signed ticks.
  V-3.  Font harmonised with Fig 1–5 (Arial).
  V-4.  Tight layout; suptitle removed in favour of large panel letters.
  V-5.  Star-significance legend footer.

  E-1.  Panel C highlights the 5 exposures directionally concordant with
        Bellenguez in FinnGen R10 (star marker on the FinnGen point).
"""
import os, numpy as np, pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = "/Users/jinboru/Documents/pyplots/3. GBD"
MR   = f"{ROOT}/MR_v3_Bellenguez_output"
OUT  = f"{ROOT}/投稿最终版/13_正文图表_v2"

plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 9.5,
    'axes.linewidth': 0.7,
    'axes.spines.top': False, 'axes.spines.right': False,
    'savefig.dpi': 300, 'savefig.bbox': 'tight',
    'pdf.fonttype': 42, 'ps.fonttype': 42,
    'mathtext.default': 'regular',
})

# --- colour palette (NEJM-inspired, slightly muted for publication) ---
C_BONF_RISK  = '#B22222'
C_NOM_RISK   = '#E28585'
C_BONF_PROT  = '#1F4E8A'
C_NOM_PROT   = '#8EB9E2'
C_NULL       = '#9A9A9A'
C_CMP_PRIM   = '#1F4E8A'
C_CMP_VALID  = '#E18727'

ALPHA_BONF = 0.05 / 14  # 3.57e-3
ALPHA_NOM  = 0.05

def colour_for(pval, or_val):
    if pval >= ALPHA_NOM:
        return C_NULL
    if or_val > 1:
        return C_BONF_RISK if pval < ALPHA_BONF else C_NOM_RISK
    return C_BONF_PROT if pval < ALPHA_BONF else C_NOM_PROT

def stars(p):
    if p < 1e-3:       return '***'
    if p < 1e-2:       return '**'
    if p < ALPHA_NOM:  return '*'
    return ''

# Unicode superscript map for typographically correct scientific notation
_SUPER = str.maketrans('0123456789-', '⁰¹²³⁴⁵⁶⁷⁸⁹⁻')

def format_p(p: float) -> str:
    """Render a P value with 2 significant figures and Unicode ×10ⁿ exponent."""
    mant, expo = f"{p:.1e}".split('e')
    expo = int(expo)
    if expo >= 0:
        return f"{mant}"
    return f"{mant}×10{str(expo).translate(_SUPER)}"

# -------------------------------------------------------- load data
bell = pd.read_csv(f"{MR}/01_MR_all_methods_Bellenguez.csv")
finn = pd.read_csv(f"{MR}/12_FinnGen_validation.csv")

ivw = bell[bell['method'] == 'IVW'].copy()
ivw['trait_pretty'] = ivw['trait'].str.replace('_', ' ')
ivw = ivw.sort_values('OR', ascending=True).reset_index(drop=True)

# shared y-ordering across panels
TRAIT_ORDER = ivw['trait'].tolist()

# -------------------------------------------------------- figure
# Manual subplot positioning (add_axes instead of GridSpec) so that:
#   Row 1 (Panel A)   → forest (left) and OR/CI/P table (right) sit **flush**
#                       (no column gap — they are one panel);
#   Row 2 (Panels B,C)→ heatmap (left) and replication forest (right) have a
#                       healthy gap so Panel C's Y-tick labels never intrude.
# v3 (2026-04-20): figure height raised from 12.5 → 13.5 so that
#   Panel A's xlabel, below-A colour legend, italic Bonferroni/stars footer,
#   and Panel B's 2-line title never collide. All stacking now has ≥0.015
#   fig-unit breathing room between adjacent rows of text.
fig = plt.figure(figsize=(13.5, 13.5))

# ---- precise panel positions (figure coords: [left, bottom, width, height]) ----
PANEL_A_LEFT  = 0.090
PANEL_A_WIDTH = 0.355
TABLE_LEFT    = PANEL_A_LEFT + PANEL_A_WIDTH
TABLE_WIDTH   = 0.890 - TABLE_LEFT

ROW1_TOP      = 0.945
ROW1_HEIGHT   = 0.320
ROW1_BOTTOM   = ROW1_TOP - ROW1_HEIGHT      # 0.625

PANEL_B_LEFT, PANEL_B_WIDTH = 0.090, 0.380
PANEL_C_LEFT, PANEL_C_WIDTH = 0.580, 0.405

ROW2_TOP        = 0.470                      # 2-line B-title sits in 0.470→0.500
PANEL_C_HEIGHT  = 0.320                      # visual parity with Panel A
PANEL_C_BOTTOM  = ROW2_TOP - PANEL_C_HEIGHT  # 0.150

PANEL_B_HEIGHT  = 0.255                      # shorter → cbar + labels under it
PANEL_B_BOTTOM  = ROW2_TOP - PANEL_B_HEIGHT  # 0.215

axA    = fig.add_axes([PANEL_A_LEFT, ROW1_BOTTOM, PANEL_A_WIDTH, ROW1_HEIGHT])
axAtxt = fig.add_axes([TABLE_LEFT,   ROW1_BOTTOM, TABLE_WIDTH,   ROW1_HEIGHT],
                      sharey=axA)
axB    = fig.add_axes([PANEL_B_LEFT, PANEL_B_BOTTOM, PANEL_B_WIDTH, PANEL_B_HEIGHT])
axC    = fig.add_axes([PANEL_C_LEFT, PANEL_C_BOTTOM, PANEL_C_WIDTH, PANEL_C_HEIGHT])

ys = np.arange(len(ivw))

for i, row in ivw.iterrows():
    col = colour_for(row['pval'], row['OR'])
    is_bonf = row['pval'] < ALPHA_BONF
    axA.errorbar(row['OR'], i,
                 xerr=[[row['OR'] - row['OR_lci95']],
                       [row['OR_uci95'] - row['OR']]],
                 fmt='o', color=col, ecolor=col,
                 capsize=3, lw=1.4 if is_bonf else 1.0,
                 ms=8 if is_bonf else 6.5,
                 markeredgecolor='white',
                 markeredgewidth=0.7,
                 zorder=4 if is_bonf else 3)

axA.axvline(1, color='#333', ls='--', lw=0.8, alpha=0.6, zorder=1)
axA.set_yticks(ys)
axA.set_yticklabels(ivw['trait_pretty'], fontsize=9.5)
axA.set_xscale('log')
axA.set_xlim(0.55, 1.85)
axA.xaxis.set_major_locator(mticker.FixedLocator([0.6, 0.8, 1.0, 1.3, 1.6]))
axA.xaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f'))
axA.xaxis.set_minor_locator(mticker.NullLocator())
axA.set_xlabel('OR (95 % CI) per SD / natural unit of exposure',
               fontsize=10, labelpad=4)
axA.tick_params(axis='y', length=0)
axA.grid(False)
axA.set_axisbelow(True)

# ---- right-column: tabular display of OR (95% CI) and raw P value ----
# Typographic polish over the previous draft:
#   • zebra-striped row fill for easier horizontal scanning of 14 traits;
#   • an explicit header underline that mimics a table rule;
#   • three right-aligned numeric sub-columns (OR | 95 % CI | P);
#   • Unicode superscripts for the exponent (×10⁻ⁿ), not "e-n";
#   • significance stars rendered outside the monospace block so they keep
#     their natural Arial weight but stay glued to the P-value token.
axAtxt.set_xlim(0, 1)
axAtxt.set_ylim(axA.get_ylim())
axAtxt.set_xticks([]); axAtxt.set_yticks([])
for _s in axAtxt.spines.values():
    _s.set_visible(False)
axAtxt.patch.set_alpha(0.0)   # transparent; zebra bands drawn below

# --- zebra striping (every second row, light neutral grey) ---
for i in range(len(ivw)):
    if i % 2 == 1:
        axAtxt.axhspan(i - 0.5, i + 0.5, color='#F2F2F2',
                       zorder=0, linewidth=0)

# --- column anchors in axes coords (axAtxt now flush to forest plot) ---
X_OR      = 0.12   # right-align OR (close to the left edge → glued to forest)
X_CI_L    = 0.15   # left-align "(low–high)"
X_PVAL    = 0.88   # right-align P value
X_STAR    = 0.91   # left-align significance stars

# --- column headers + header underline ---
header_kw = dict(transform=axAtxt.transAxes, va='bottom',
                 fontsize=9.2, fontweight='bold', color='#1a1a1a')
axAtxt.text(X_OR,      1.020, 'OR', ha='right', **header_kw)
axAtxt.text(X_CI_L,    1.020, '(95 % CI)', ha='left', **header_kw)
axAtxt.text(X_PVAL,    1.020, 'P value',   ha='right', **header_kw)
# header rule
axAtxt.plot([0.00, 1.00], [len(ivw) - 0.52, len(ivw) - 0.52],
            transform=axAtxt.get_yaxis_transform(),
            color='#333', lw=0.8, clip_on=False)

# --- row content ---
for i, row in ivw.iterrows():
    is_bonf = row['pval'] < ALPHA_BONF
    color   = '#1a1a1a' if row['pval'] < ALPHA_NOM else '#6a6a6a'
    weight  = 'bold' if is_bonf else 'normal'
    yt = axAtxt.get_yaxis_transform()

    # OR (point estimate)
    axAtxt.text(X_OR, i, f"{row['OR']:.2f}",
                transform=yt, va='center', ha='right',
                fontsize=8.6, family='DejaVu Sans Mono',
                fontweight=weight, color=color)
    # 95 % CI
    axAtxt.text(X_CI_L, i,
                f"({row['OR_lci95']:.2f}–{row['OR_uci95']:.2f})",
                transform=yt, va='center', ha='left',
                fontsize=8.6, family='DejaVu Sans Mono',
                fontweight=weight, color=color)
    # P value (Unicode superscripts)
    axAtxt.text(X_PVAL, i, format_p(row['pval']),
                transform=yt, va='center', ha='right',
                fontsize=8.6, family='DejaVu Sans Mono',
                fontweight=weight, color=color)
    # significance stars
    st = stars(row['pval'])
    if st:
        axAtxt.text(X_STAR, i, st,
                    transform=yt, va='center', ha='left',
                    fontsize=9, fontweight='bold',
                    color='#B22222' if row['OR'] > 1 else '#1F4E8A')

# Panel-A title (Bonferroni rationale lives in the legend footer under Panel A)
fig.text(PANEL_A_LEFT, ROW1_TOP + 0.020,
         'Forward IVW MR of 14 Lancet-aligned modifiable factors on Alzheimer disease '
         '(Bellenguez 2022; random-effects IVW)',
         fontsize=11, fontweight='bold', va='bottom', ha='left')

# =============== Panel B: cross-method concordance heatmap ===============
methods_order = ['IVW', 'MR Egger', 'Weighted Median', 'Weighted Mode', 'MR-RAPS']
M = np.full((len(TRAIT_ORDER), len(methods_order)), np.nan)
for i, t in enumerate(TRAIT_ORDER):
    for j, m in enumerate(methods_order):
        sub = bell[(bell['trait'] == t) & (bell['method'] == m)]
        if len(sub):
            b = sub.iloc[0]['b']; p = sub.iloc[0]['pval']
            # signed intensity: 3 if P<0.001, 2 if P<0.01, 1 if P<0.05, 0.3 if ns
            if p < 1e-3:   intensity = 3
            elif p < 1e-2: intensity = 2
            elif p < 0.05: intensity = 1
            else:          intensity = 0.3
            M[i, j] = np.sign(b) * intensity

im = axB.imshow(M, cmap='RdBu_r', vmin=-3, vmax=3, aspect='auto')
axB.set_xticks(range(len(methods_order)))
axB.set_xticklabels(methods_order, rotation=25, ha='right', fontsize=9)
axB.set_yticks(range(len(TRAIT_ORDER)))
axB.set_yticklabels([t.replace('_', ' ') for t in TRAIT_ORDER], fontsize=9)
axB.tick_params(axis='both', length=0)
axB.set_xlabel('MR method', fontsize=10, labelpad=4)

# v8 — overlay significance stars directly inside each cell so readers can
# read the exact P-tier without squinting at the colour key. Star colour
# chosen to contrast with the cell background.
for i, t in enumerate(TRAIT_ORDER):
    for j, m in enumerate(methods_order):
        sub = bell[(bell['trait'] == t) & (bell['method'] == m)]
        if not len(sub):
            continue
        p = sub.iloc[0]['pval']
        if   p < 1e-3: star = '***'
        elif p < 1e-2: star = '**'
        elif p < 0.05: star = '*'
        else:          continue
        cell_val = M[i, j]
        txt_col = 'white' if abs(cell_val) >= 2 else '#222222'
        axB.text(j, i, star, ha='center', va='center',
                 fontsize=8.5, fontweight='bold', color=txt_col)

# gridlines between cells
axB.set_xticks(np.arange(-.5, len(methods_order), 1), minor=True)
axB.set_yticks(np.arange(-.5, len(TRAIT_ORDER), 1), minor=True)
axB.grid(which='minor', color='white', linewidth=0.8)
axB.tick_params(which='minor', length=0)

axB.set_title('Cross-method concordance: signed significance\n'
              r'(sign = direction; intensity = $-\log_{10}P$ tier)',
              loc='left', fontsize=10.5, fontweight='bold', pad=6)
axB.set_xlabel('')  # x-ticks already carry the five method names

# horizontal colorbar + Protective/Risk labels stack under Panel B so that
# the bottom of the stack aligns with Panel C's x-label bottom for a clean
# two-column footer line. With the v3 layout (Panel B bottom = 0.215,
# Panel C bottom = 0.150, Panel C x-label bottom ≈ 0.128), we place the
# colorbar at y=0.165 and the Protective/Risk labels at y=0.132.
PANEL_B_RIGHT = PANEL_B_LEFT + PANEL_B_WIDTH
cax = fig.add_axes([PANEL_B_LEFT, 0.165, PANEL_B_WIDTH, 0.013])
cbar = fig.colorbar(im, cax=cax, orientation='horizontal')
cbar.set_ticks([-3, -2, -1, 0, 1, 2, 3])
cbar.set_ticklabels(['−3', '−2', '−1', '0', '+1', '+2', '+3'])
cbar.ax.tick_params(labelsize=8)
fig.text(PANEL_B_LEFT,  0.132, 'Protective (P < 0.001 ← −3)',
         ha='left',  va='bottom', fontsize=8, color='#1F4E8A')
fig.text(PANEL_B_RIGHT, 0.132, 'Risk (P < 0.001 → +3)',
         ha='right', va='bottom', fontsize=8, color='#B22222')

# =============== Panel C: Bellenguez vs FinnGen replication ===============
ivw_bell = bell[bell['method']=='IVW'].set_index('trait')
ivw_finn = finn[finn['method']=='IVW'].set_index('trait')

# concordance flag: directionally concordant with Bellenguez ≡
#   sign(OR_bell − 1) == sign(OR_finn − 1)
# (matches the manuscript definition "5/14 directionally concordant"; does
# NOT require statistical significance in either cohort)
concordant = set()
for t in TRAIT_ORDER:
    if t in ivw_bell.index and t in ivw_finn.index:
        bb = ivw_bell.loc[t]
        ff = ivw_finn.loc[t]
        if np.sign(bb['OR'] - 1) == np.sign(ff['OR'] - 1):
            concordant.add(t)

y = np.arange(len(TRAIT_ORDER))
for i, t in enumerate(TRAIT_ORDER):
    if t not in ivw_bell.index:
        continue
    bb = ivw_bell.loc[t]
    ff = ivw_finn.loc[t] if t in ivw_finn.index else None
    # Bellenguez
    axC.errorbar(bb['OR'], i - 0.18,
                 xerr=[[bb['OR']-bb['OR_lci95']],
                       [bb['OR_uci95']-bb['OR']]],
                 fmt='o', color=C_CMP_PRIM, capsize=2.5, lw=1.0,
                 ms=6, markeredgecolor='white', markeredgewidth=0.5, zorder=3)
    # FinnGen
    if ff is not None:
        marker = '*' if t in concordant else 's'
        ms_ = 10 if t in concordant else 6
        mfc = '#FFD166' if t in concordant else C_CMP_VALID
        axC.errorbar(ff['OR'], i + 0.18,
                     xerr=[[ff['OR']-ff['OR_lci95']],
                           [ff['OR_uci95']-ff['OR']]],
                     fmt=marker, color=C_CMP_VALID, mfc=mfc,
                     capsize=2.5, lw=1.0, ms=ms_,
                     markeredgecolor='#7a4a00', markeredgewidth=0.6, zorder=3)

axC.axvline(1, color='#333', ls='--', lw=0.8, alpha=0.6, zorder=1)
axC.set_yticks(y)
axC.set_yticklabels([t.replace('_', ' ') for t in TRAIT_ORDER], fontsize=9)
axC.set_xscale('log')
axC.set_xlim(0.40, 2.6)
axC.xaxis.set_major_locator(mticker.FixedLocator([0.5, 0.7, 1.0, 1.5, 2.0]))
axC.xaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f'))
axC.xaxis.set_minor_locator(mticker.NullLocator())
axC.set_xlabel('OR (95 % CI) for Alzheimer disease', fontsize=10, labelpad=4)
axC.tick_params(axis='y', length=0)

axC.set_title('Two-cohort replication: Bellenguez 2022 vs FinnGen R10',
              loc='left', fontsize=10.5, fontweight='bold', pad=6)

axC_legend = [
    Line2D([0],[0], marker='o', color=C_CMP_PRIM,
           linestyle='', ms=6, markeredgecolor='white',
           markeredgewidth=0.5, label='Bellenguez 2022 (primary)'),
    Line2D([0],[0], marker='s', color=C_CMP_VALID,
           linestyle='', ms=6, markeredgecolor='#7a4a00',
           markeredgewidth=0.6, label='FinnGen R10 (validation)'),
    Line2D([0],[0], marker='*', color=C_CMP_VALID, mfc='#FFD166',
           linestyle='', ms=10, markeredgecolor='#7a4a00',
           markeredgewidth=0.6,
           label='Directionally concordant (both cohorts)'),
]
axC.legend(handles=axC_legend, loc='lower right',
           fontsize=8.2, frameon=False, handletextpad=0.4)

# =============== Panel-A colour legend (placed directly beneath Panel A, not at figure bottom) ===============
# v3 layout — anchors chosen so that no two text rows overlap:
#   y=0.625  Panel A axis bottom
#   y≈0.598  Panel A x-tick labels + xlabel
#   y=0.570  colour legend row  (single row of 5)
#   y=0.545  italic Bonferroni / stars footer
#   y=0.500  Panel B title top edge (2 lines, ends ≈ 0.478)
#   y=0.470  Panel B / C axis top (ROW2_TOP)
legA_items = [
    Line2D([0],[0], marker='o', color=C_BONF_RISK, linestyle='',
           ms=9, markeredgecolor='white', markeredgewidth=0.7,
           label=f'Risk, Bonferroni P < {ALPHA_BONF:.1e}'),
    Line2D([0],[0], marker='o', color=C_NOM_RISK, linestyle='',
           ms=6.5, markeredgecolor='white', markeredgewidth=0.7,
           label='Risk, nominal 0.05/14 ≤ P < 0.05'),
    Line2D([0],[0], marker='o', color=C_BONF_PROT, linestyle='',
           ms=9, markeredgecolor='white', markeredgewidth=0.7,
           label=f'Protective, Bonferroni P < {ALPHA_BONF:.1e}'),
    Line2D([0],[0], marker='o', color=C_NOM_PROT, linestyle='',
           ms=6.5, markeredgecolor='white', markeredgewidth=0.7,
           label='Protective, nominal only'),
    Line2D([0],[0], marker='o', color=C_NULL, linestyle='',
           ms=6.5, markeredgecolor='white', markeredgewidth=0.7,
           label='Non-significant (P ≥ 0.05)'),
]
fig.legend(handles=legA_items, loc='center', ncol=5,
           fontsize=8.7, frameon=False, columnspacing=1.4,
           handletextpad=0.4,
           bbox_to_anchor=(0.5, 0.570))
# Italic footer (single line; comfortably below the colour legend)
fig.text(0.5, 0.545,
         r"Bonferroni threshold $\alpha = 0.05 / 14 = 3.57 \times 10^{-3}$;  "
         r"bold point + bold text = passes Bonferroni.    "
         r"*** P < 0.001   ** P < 0.01   * P < 0.05   "
         r"(stars annotate raw P, not Bonferroni-adjusted).",
         ha='center', va='center', fontsize=8.0, color='#555', style='italic')

# ---- Unified panel letters A / B / C (figure coordinates) ----
LETTER_KW = dict(fontsize=18, fontweight='bold', va='top', ha='left')
fig.text(0.020, ROW1_TOP + 0.025, 'A', **LETTER_KW)   # above Panel A
fig.text(0.020, ROW2_TOP + 0.035, 'B', **LETTER_KW)   # above Panel B
fig.text(0.520, ROW2_TOP + 0.035, 'C', **LETTER_KW)   # above Panel C

for ext in ['png', 'tiff', 'pdf']:
    out_path = f"{OUT}/Fig6_MR_Causal_Factors.{ext}"
    fig.savefig(out_path, dpi=300 if ext != 'pdf' else None,
                facecolor='white')
    print(f"[fig6] saved → {out_path}")
plt.close()

# ---- concordance summary print ----
print("\nDirectionally concordant (both-cohort-nominal) exposures:",
      sorted(concordant))
print("All 14 trait order used (top → bottom in panels):")
for t in TRAIT_ORDER[::-1]:
    bb = ivw_bell.loc[t]
    sig = '***Bonf***' if bb['pval']<ALPHA_BONF else ('*nominal*' if bb['pval']<ALPHA_NOM else 'n.s.')
    print(f"   {t:<22s} OR={bb['OR']:.2f}  P={bb['pval']:.2e}  [{sig}]")
