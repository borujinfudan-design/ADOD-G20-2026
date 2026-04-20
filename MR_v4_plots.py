"""
MR v3 plotting: regenerate Fig 6 (3-panel MR figure) using Bellenguez 2022 results.
Panels:
  A. Forest plot (IVW OR + 95% CI) ordered by OR, 14 factors
  B. Method concordance heatmap (IVW, MR-Egger, WM, WMode, MR-RAPS) — direction/sig per trait
  C. FinnGen replication forest with Bellenguez side-by-side
"""
import os, numpy as np, pandas as pd, matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

OUT = "MR_v3_Bellenguez_output"
FIG = "投稿最终版/13_正文图表_v2"
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    'font.family':'DejaVu Sans','font.size':10,
    'axes.linewidth':1.0,'axes.spines.top':False,'axes.spines.right':False,
    'savefig.dpi':300,'savefig.bbox':'tight','pdf.fonttype':42,
})
NEJM = {'red':'#BC3C29','blue':'#0072B5','yellow':'#E18727','green':'#20854E',
         'purple':'#7876B1','teal':'#6F99AD','grey':'#868686','orange':'#FFDC91'}

def star(p):
    if p < 0.001: return '***'
    if p < 0.01:  return '**'
    if p < 0.05:  return '*'
    return ''

# --------------------- Load data ---------------------
df_bell = pd.read_csv(f"{OUT}/01_MR_all_methods_Bellenguez.csv")
df_finn = pd.read_csv(f"{OUT}/12_FinnGen_validation.csv")

print("Bellenguez shape:", df_bell.shape)
print("Methods:", df_bell['method'].unique())
print("Traits:", df_bell['trait'].unique())

# --------------------- Panel A: forest plot (IVW, Bellenguez) ---------------------
ivw = df_bell[df_bell['method']=='IVW'].copy().sort_values('OR')
n = len(ivw)
fig = plt.figure(figsize=(15, max(6, 0.45*n+8)))
gs = GridSpec(2, 2, figure=fig, height_ratios=[1.2, 1], width_ratios=[1, 1],
              hspace=0.3, wspace=0.25)
axA = fig.add_subplot(gs[0, :])
ys = np.arange(n)
colors = [NEJM['red'] if (row['pval']<0.05 and row['OR']>1) else
          NEJM['blue'] if (row['pval']<0.05 and row['OR']<1) else NEJM['grey']
          for _, row in ivw.iterrows()]
for i, (_, row) in enumerate(ivw.iterrows()):
    axA.errorbar(row['OR'], i, xerr=[[row['OR']-row['OR_lci95']], [row['OR_uci95']-row['OR']]],
                 fmt='o', color=colors[i], ecolor=colors[i], capsize=3, lw=1.2, ms=7,
                 markeredgecolor='black', markeredgewidth=0.6, zorder=3)
axA.axvline(1, color='grey', ls='--', lw=0.8)
axA.set_yticks(ys)
axA.set_yticklabels(ivw['trait'].str.replace('_',' '), fontsize=9)
axA.set_xlabel('OR (95% CI) per SD increase of exposure')
axA.set_xscale('log')
axA.set_xlim(0.5, 2.0)
axA.set_title('A. Causal effects of modifiable factors on Alzheimer disease (Bellenguez 2022, IVW)',
              loc='left', fontweight='bold', fontsize=11)
for i,(_, row) in enumerate(ivw.iterrows()):
    axA.text(axA.get_xlim()[1]*1.02, i,
             f"OR={row['OR']:.2f} ({row['OR_lci95']:.2f}-{row['OR_uci95']:.2f}) P={row['pval']:.1e}{star(row['pval'])}",
             va='center', fontsize=8, family='monospace')

# --------------------- Panel B: method concordance heatmap ---------------------
axB = fig.add_subplot(gs[1, 0])
methods_order = ['IVW','MR Egger','Weighted Median','Weighted Mode','MR-RAPS']
traits = ivw['trait'].tolist()
mat = np.full((len(traits), len(methods_order)), np.nan)
for i, t in enumerate(traits):
    for j, m in enumerate(methods_order):
        sub = df_bell[(df_bell['trait']==t)&(df_bell['method']==m)]
        if len(sub):
            b = sub.iloc[0]['b']; p = sub.iloc[0]['pval']
            mat[i,j] = np.sign(b) * (3 if p<0.001 else 2 if p<0.01 else 1 if p<0.05 else 0.3)
im = axB.imshow(mat, cmap='RdBu_r', vmin=-3, vmax=3, aspect='auto')
axB.set_xticks(range(len(methods_order)))
axB.set_xticklabels(methods_order, rotation=30, ha='right', fontsize=8)
axB.set_yticks(range(len(traits)))
axB.set_yticklabels([t.replace('_',' ') for t in traits], fontsize=8)
axB.set_title('B. Cross-method concordance\n(color = direction × significance)',
              loc='left', fontweight='bold', fontsize=10)
cbar = plt.colorbar(im, ax=axB, fraction=0.04, pad=0.03)
cbar.set_label('−3…−1 protective | +1…+3 risk', fontsize=8)

# --------------------- Panel C: Bellenguez vs FinnGen replication ---------------------
axC = fig.add_subplot(gs[1, 1])
ivw_bell = df_bell[df_bell['method']=='IVW'].set_index('trait')
ivw_finn = df_finn[df_finn['method']=='IVW'].set_index('trait')
common = [t for t in traits if t in ivw_finn.index]
y = np.arange(len(common))
bell_ors = [ivw_bell.loc[t,'OR'] for t in common]
bell_lci = [ivw_bell.loc[t,'OR_lci95'] for t in common]
bell_uci = [ivw_bell.loc[t,'OR_uci95'] for t in common]
finn_ors = [ivw_finn.loc[t,'OR'] for t in common]
finn_lci = [ivw_finn.loc[t,'OR_lci95'] for t in common]
finn_uci = [ivw_finn.loc[t,'OR_uci95'] for t in common]
axC.errorbar(bell_ors, y-0.18, xerr=[np.array(bell_ors)-np.array(bell_lci), np.array(bell_uci)-np.array(bell_ors)],
             fmt='o', color=NEJM['blue'], capsize=3, lw=1.2, ms=6, label='Bellenguez 2022 (primary)', markeredgecolor='black', markeredgewidth=0.5)
axC.errorbar(finn_ors, y+0.18, xerr=[np.array(finn_ors)-np.array(finn_lci), np.array(finn_uci)-np.array(finn_ors)],
             fmt='s', color=NEJM['yellow'], capsize=3, lw=1.2, ms=6, label='FinnGen R10 (validation)', markeredgecolor='black', markeredgewidth=0.5)
axC.axvline(1, color='grey', ls='--', lw=0.8)
axC.set_xscale('log')
axC.set_yticks(y)
axC.set_yticklabels([t.replace('_',' ') for t in common], fontsize=8)
axC.set_xlabel('OR (95% CI) for Alzheimer disease')
axC.legend(loc='lower right', fontsize=8, frameon=False)
axC.set_title('C. Two-cohort replication: Bellenguez vs FinnGen',
              loc='left', fontweight='bold', fontsize=10)
axC.set_xlim(0.4, 2.5)

fig.suptitle('Figure 6. Mendelian randomization identifies causal modifiable risk factors for Alzheimer disease',
             fontsize=13, fontweight='bold', y=0.995)
plt.savefig(f"{FIG}/Fig6_MR_v3.png", dpi=300, bbox_inches='tight')
plt.savefig(f"{FIG}/Fig6_MR_v3.pdf", bbox_inches='tight')
print("Saved:", f"{FIG}/Fig6_MR_v3.png")
