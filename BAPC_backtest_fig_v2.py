"""
Publication-Quality Backtest Validation Figure (Enhanced)
"""
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import FancyBboxPatch
import os

plt.rcParams.update({
    'font.family': 'Arial',
    'font.size': 10,
    'axes.linewidth': 0.6,
    'xtick.major.width': 0.6,
    'ytick.major.width': 0.6,
    'xtick.minor.width': 0.4,
    'ytick.minor.width': 0.4,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.15,
    'mathtext.default': 'regular',
})

OUTDIR = "/Users/jinboru/Documents/pyplots/3. GBD/Publication_Figures"

COLORS = {
    'China_actual':  '#2166AC',
    'China_pred':    '#92C5DE',
    'G20_actual':    '#B2182B',
    'G20_pred':      '#F4A582',
}

PANEL_BG = '#FAFAFA'

MEASURES_ORDER = ['Incidence', 'Prevalence', 'DALYs', 'Deaths', 'YLDs', 'YLLs']
MEASURE_LABELS = {
    'Incidence': 'Incidence',
    'Prevalence': 'Prevalence',
    'DALYs': 'DALYs',
    'Deaths': 'Deaths',
    'YLDs': 'YLDs',
    'YLLs': 'YLLs',
}

def main():
    bt = pd.read_csv("/Users/jinboru/Documents/pyplots/3. GBD/BAPC_YLDs_YLLs_output/backtest_results_2019_2023.csv")

    fig, axes = plt.subplots(2, 3, figsize=(15, 9.5))
    fig.subplots_adjust(hspace=0.35, wspace=0.28, top=0.88, bottom=0.10, left=0.06, right=0.97)

    fig.text(0.5, 0.96,
             'Backtesting Validation of Bayesian Prediction Model',
             ha='center', va='center', fontsize=14, fontweight='bold')
    fig.text(0.5, 0.93,
             'Training: 1990–2018  |  Validation: 2019–2023  |  Age-specific rates per 100 000, ages ≥40',
             ha='center', va='center', fontsize=9, color='#555555')

    for idx, measure in enumerate(MEASURES_ORDER):
        row, col = divmod(idx, 3)
        ax = axes[row][col]

        ax.set_facecolor(PANEL_BG)
        ax.grid(True, axis='y', color='white', linewidth=0.8, zorder=0)
        ax.grid(True, axis='x', color='white', linewidth=0.5, alpha=0.5, zorder=0)

        for loc, loc_label in [('China', 'China'), ('G20', 'G20')]:
            sub = bt[(bt['measure'] == measure) & (bt['location'] == loc)]
            if len(sub) == 0:
                continue

            agg = sub.groupby('year').agg(
                actual=('actual', 'mean'),
                predicted=('predicted', 'mean'),
                lo=('pred_lower', 'mean'),
                hi=('pred_upper', 'mean'),
            ).reset_index()

            c_act = COLORS[f'{loc}_actual']
            c_pred = COLORS[f'{loc}_pred']

            ax.fill_between(agg['year'], agg['lo'], agg['hi'],
                            color=c_pred, alpha=0.25, zorder=1,
                            linewidth=0)

            ax.plot(agg['year'], agg['predicted'],
                    color=c_pred, linewidth=1.8, linestyle='--',
                    zorder=2, alpha=0.9)

            ax.plot(agg['year'], agg['actual'],
                    color=c_act, linewidth=2.0, linestyle='-',
                    marker='o', markersize=5, markeredgecolor='white',
                    markeredgewidth=0.8, zorder=3,
                    label=f'{loc_label} actual')

        mape_cn = bt[(bt['measure'] == measure) & (bt['location'] == 'China')]['pct_error'].mean()
        mape_g20 = bt[(bt['measure'] == measure) & (bt['location'] == 'G20')]['pct_error'].mean()
        cov_cn = bt[(bt['measure'] == measure) & (bt['location'] == 'China')]['in_CI'].mean() * 100
        cov_g20 = bt[(bt['measure'] == measure) & (bt['location'] == 'G20')]['in_CI'].mean() * 100

        stats_text = (f'MAPE  China {mape_cn:.1f}%  |  G20 {mape_g20:.1f}%\n'
                      f'Coverage  China {cov_cn:.0f}%  |  G20 {cov_g20:.0f}%')
        ax.text(0.03, 0.97, stats_text,
                transform=ax.transAxes, fontsize=7.5, va='top', ha='left',
                family='monospace',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                          edgecolor='#CCCCCC', alpha=0.92, linewidth=0.5))

        panel_letter = chr(65 + idx)
        ax.text(-0.08, 1.05, panel_letter, transform=ax.transAxes,
                fontsize=14, fontweight='bold', va='top', ha='left')

        ax.set_title(MEASURE_LABELS[measure], fontsize=11, fontweight='bold',
                     pad=8, color='#333333')

        ax.set_xlim(2018.7, 2023.3)
        ax.xaxis.set_major_locator(mticker.FixedLocator([2019, 2020, 2021, 2022, 2023]))
        ax.xaxis.set_major_formatter(mticker.FormatStrFormatter('%d'))
        ax.tick_params(axis='x', labelsize=9, length=3)
        ax.tick_params(axis='y', labelsize=8.5, length=3)

        if row == 1:
            ax.set_xlabel('Year', fontsize=10, labelpad=4)
        else:
            ax.set_xlabel('')

        if col == 0:
            ax.set_ylabel('Mean rate per 100 000', fontsize=9, labelpad=4)
        else:
            ax.set_ylabel('')

        for spine in ['top', 'right']:
            ax.spines[spine].set_visible(False)
        for spine in ['bottom', 'left']:
            ax.spines[spine].set_color('#AAAAAA')

    legend_elements = [
        plt.Line2D([0], [0], color=COLORS['China_actual'], linewidth=2,
                   marker='o', markersize=5, markeredgecolor='white',
                   markeredgewidth=0.8, label='China (actual)'),
        plt.Line2D([0], [0], color=COLORS['China_pred'], linewidth=1.8,
                   linestyle='--', label='China (predicted)'),
        plt.fill_between([], [], [], color=COLORS['China_pred'], alpha=0.25,
                         label='China 95% CI'),
        plt.Line2D([0], [0], color=COLORS['G20_actual'], linewidth=2,
                   marker='o', markersize=5, markeredgecolor='white',
                   markeredgewidth=0.8, label='G20 (actual)'),
        plt.Line2D([0], [0], color=COLORS['G20_pred'], linewidth=1.8,
                   linestyle='--', label='G20 (predicted)'),
        plt.fill_between([], [], [], color=COLORS['G20_pred'], alpha=0.25,
                         label='G20 95% CI'),
    ]
    fig.legend(handles=legend_elements, loc='lower center',
               ncol=6, fontsize=8.5, frameon=True, framealpha=0.95,
               edgecolor='#CCCCCC', borderpad=0.6, columnspacing=1.5,
               bbox_to_anchor=(0.5, -0.01))

    for fmt, suffix in [('tiff', '.tiff'), ('png', '.png')]:
        path = os.path.join(OUTDIR, f'Fig_Backtest_Validation{suffix}')
        fig.savefig(path, format=fmt, dpi=300, facecolor='white')
        print(f'Saved: {path}')
    plt.close()

if __name__ == '__main__':
    main()
