"""
=============================================================================
Publication-Quality BAPC Figures
- Figure F: Backtest validation plot (predicted vs actual 2019-2023)
- Figure G: YLDs/YLLs prediction trends to 2050
=============================================================================
"""
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

plt.rcParams.update({
    'font.family': 'Arial',
    'font.size': 9,
    'axes.linewidth': 0.8,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

OUTDIR = "/Users/jinboru/Documents/pyplots/3. GBD/Publication_Figures"
os.makedirs(OUTDIR, exist_ok=True)

MEASURE_COLORS = {
    'Incidence': '#4C72B0',
    'Prevalence': '#55A868',
    'DALYs': '#C44E52',
    'Deaths': '#DD8452',
    'YLDs': '#8172B3',
    'YLLs': '#937860',
}


def fig_backtest():
    bt = pd.read_csv("/Users/jinboru/Documents/pyplots/3. GBD/BAPC_YLDs_YLLs_output/backtest_results_2019_2023.csv")

    measures = ['Incidence', 'Prevalence', 'DALYs', 'Deaths', 'YLDs', 'YLLs']
    locations = ['China', 'G20']

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    fig.suptitle('Backtesting Validation: Predicted (2019-2023) vs Actual\nTrained on 1990-2018 data',
                 fontsize=12, fontweight='bold', y=1.02)

    for i, measure in enumerate(measures):
        ax = axes[i // 3][i % 3]
        for loc_idx, location in enumerate(locations):
            sub = bt[(bt['measure'] == measure) & (bt['location'] == location)]
            if len(sub) == 0:
                continue

            agg = sub.groupby('year').agg(
                actual_mean=('actual', 'mean'),
                predicted_mean=('predicted', 'mean'),
                pred_lower_mean=('pred_lower', 'mean'),
                pred_upper_mean=('pred_upper', 'mean'),
            ).reset_index()

            color = MEASURE_COLORS.get(measure, '#333')
            ls = '-' if loc_idx == 0 else '--'
            marker = 'o' if loc_idx == 0 else 's'

            ax.plot(agg['year'], agg['actual_mean'], marker=marker, markersize=4,
                    color=color, linestyle=ls, linewidth=1.5, label=f'{location} (actual)')
            ax.plot(agg['year'], agg['predicted_mean'], marker='', linestyle=ls,
                    color=color, linewidth=1, alpha=0.7)
            ax.fill_between(agg['year'], agg['pred_lower_mean'], agg['pred_upper_mean'],
                           color=color, alpha=0.15)

        mape_china = bt[(bt['measure'] == measure) & (bt['location'] == 'China')]['pct_error'].mean()
        mape_g20 = bt[(bt['measure'] == measure) & (bt['location'] == 'G20')]['pct_error'].mean()
        cov_china = bt[(bt['measure'] == measure) & (bt['location'] == 'China')]['in_CI'].mean() * 100
        cov_g20 = bt[(bt['measure'] == measure) & (bt['location'] == 'G20')]['in_CI'].mean() * 100

        ax.set_title(measure, fontsize=10, fontweight='bold')
        ax.set_xlabel('Year')
        ax.set_ylabel('Mean Rate (per 100,000)')
        ax.text(0.02, 0.98, f'MAPE: CN={mape_china:.1f}% G20={mape_g20:.1f}%\n'
                f'95%CI Cov: CN={cov_china:.0f}% G20={cov_g20:.0f}%',
                transform=ax.transAxes, fontsize=7, va='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    axes[0][0].legend(fontsize=7, loc='lower left')
    plt.tight_layout()
    path = os.path.join(OUTDIR, "Fig_Backtest_Validation.tiff")
    fig.savefig(path, format='tiff', dpi=300)
    fig.savefig(os.path.join(OUTDIR, "Fig_Backtest_Validation.png"), dpi=300)
    plt.close()
    print(f"Saved: {path}")


def fig_yld_yll_prediction():
    pred = pd.read_csv("/Users/jinboru/Documents/pyplots/3. GBD/BAPC_YLDs_YLLs_output/prediction_YLDs_YLLs_2024_2050.csv")
    hist = pd.read_csv("/Users/jinboru/Documents/pyplots/3. GBD/gbd_total_data.csv")
    hist_rate = hist[(hist['metric'] == 'Rate') & (hist['age'].isin([
        '40-44 years', '45-49 years', '50-54 years', '55-59 years',
        '60-64 years', '65-69 years', '70-74 years', '75-79 years',
        '80-84 years', '85-89 years', '90-94 years', '95+ years'
    ]))]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle('Predicted Trends of YLDs and YLLs (2024-2050)', fontsize=12, fontweight='bold')

    combos = [
        ('YLDs', 'China'), ('YLDs', 'G20'),
        ('YLLs', 'China'), ('YLLs', 'G20'),
    ]

    for idx, (measure, location) in enumerate(combos):
        ax = axes[idx // 2][idx % 2]
        color = MEASURE_COLORS[measure]

        for sex_idx, sex in enumerate(['Both', 'Male', 'Female']):
            sex_colors = {'Both': color, 'Male': '#4C72B0', 'Female': '#C44E52'}
            ls = ['-', '--', ':'][sex_idx]

            h = hist_rate[(hist_rate['measure'] == measure) &
                          (hist_rate['location'] == location) &
                          (hist_rate['sex'] == sex)]
            if len(h) > 0:
                h_agg = h.groupby('year')['val'].mean().reset_index()
                ax.plot(h_agg['year'], h_agg['val'], color=sex_colors[sex],
                        linestyle=ls, linewidth=1.5, label=f'{sex} (historical)')

            p = pred[(pred['measure'] == measure) &
                     (pred['location'] == location) &
                     (pred['sex'] == sex)]
            if len(p) > 0:
                p_agg = p.groupby('year').agg(
                    val=('predicted_val', 'mean'),
                    lo=('predicted_lower', 'mean'),
                    hi=('predicted_upper', 'mean'),
                ).reset_index()
                ax.plot(p_agg['year'], p_agg['val'], color=sex_colors[sex],
                        linestyle=ls, linewidth=1.5, alpha=0.8)
                ax.fill_between(p_agg['year'], p_agg['lo'], p_agg['hi'],
                               color=sex_colors[sex], alpha=0.1)

        ax.axvline(x=2023, color='gray', linestyle=':', linewidth=0.8, alpha=0.5)
        ax.text(2023.5, ax.get_ylim()[1] * 0.95, 'Prediction →', fontsize=7, color='gray')

        ax.set_title(f'{measure} — {location}', fontsize=10, fontweight='bold')
        ax.set_xlabel('Year')
        ax.set_ylabel('Mean Rate (per 100,000)')
        ax.legend(fontsize=7, loc='upper left')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    plt.tight_layout()
    path = os.path.join(OUTDIR, "Fig_YLDs_YLLs_Prediction.tiff")
    fig.savefig(path, format='tiff', dpi=300)
    fig.savefig(os.path.join(OUTDIR, "Fig_YLDs_YLLs_Prediction.png"), dpi=300)
    plt.close()
    print(f"Saved: {path}")


def main():
    print("=" * 70)
    print("Generating BAPC Publication Figures")
    print("=" * 70)

    print("\n[1] Backtesting Validation...")
    fig_backtest()

    print("\n[2] YLDs/YLLs Prediction Trends...")
    fig_yld_yll_prediction()

    print("\nDone!")

if __name__ == "__main__":
    main()
