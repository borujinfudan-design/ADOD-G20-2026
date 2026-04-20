"""
Publication-quality figures — all-in-one fix
  Fix 1: 6-country prediction — connect historical→predicted, 2×3 layout (6 measures)
  Fix 2: ASR trends — 2×2 layout for 4 measures
  Fix 3: Decomposition — 2×3 layout
"""
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import os

plt.rcParams.update({
    'font.family': 'Arial',
    'font.size': 9,
    'axes.linewidth': 0.6,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

FIGDIR = "/Users/jinboru/Documents/pyplots/3. GBD/Publication_Figures"
DATADIR = "/Users/jinboru/Documents/pyplots/3. GBD/GBD_6countries"
BASEDIR = "/Users/jinboru/Documents/pyplots/3. GBD"

COUNTRY_SHORT = {
    'China': 'China', 'United States of America': 'USA',
    'Japan': 'Japan', 'United Kingdom': 'UK',
    'India': 'India', 'Brazil': 'Brazil',
}
COLORS = {
    'China': '#E41A1C', 'USA': '#377EB8', 'Japan': '#4DAF4A',
    'UK': '#984EA3', 'India': '#FF7F00', 'Brazil': '#A65628',
}
MEASURE_MAP = {
    'Deaths': 'Deaths',
    'DALYs (Disability-Adjusted Life Years)': 'DALYs',
    'Incidence': 'Incidence',
    'YLDs (Years Lived with Disability)': 'YLDs',
    'YLLs (Years of Life Lost)': 'YLLs',
}

def style_ax(ax, title, ylabel=None, xlabel='Year', legend=False):
    ax.set_title(title, fontsize=11, fontweight='bold', pad=6)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_facecolor('#FAFAFA')
    ax.grid(True, axis='y', color='white', linewidth=0.8, zorder=0)
    if legend:
        ax.legend(fontsize=7, loc='upper left', ncol=2, framealpha=0.9)


# ================================================================
# FIX 1: 6-Country Prediction — 2×3, lines connected
# ================================================================
def fix_prediction():
    print("Fixing 6-country prediction figure...")

    df = pd.read_csv(f"{DATADIR}/6countries_all_measures_available.csv")
    df['country'] = df['location_name'].map(COUNTRY_SHORT)
    df['measure_short'] = df['measure_name'].map(MEASURE_MAP)
    df = df[df['age_name'].isin([
        '40-44 years','45-49 years','50-54 years','55-59 years',
        '60-64 years','65-69 years','70-74 years','75-79 years',
        '80-84 years','85-89 years','90-94 years','95+ years',
    ])]

    result = pd.read_csv(f"{DATADIR}/prediction_6countries_2024_2050.csv")

    measures = ['Deaths', 'DALYs', 'Incidence', 'YLDs', 'YLLs']
    countries_order = ['China', 'USA', 'Japan', 'UK', 'India', 'Brazil']

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.subplots_adjust(hspace=0.30, wspace=0.25, top=0.92)
    fig.suptitle('Projected ADOD Burden in 6 Countries (1990–2050)\n'
                 'Solid: Historical (GBD 2023)  |  Dashed: Predicted (Prophet)',
                 fontsize=13, fontweight='bold')

    for idx, measure in enumerate(measures):
        row, col = divmod(idx, 3)
        ax = axes[row][col]

        for c_full, c_short in COUNTRY_SHORT.items():
            hist = df[
                (df['measure_short'] == measure) &
                (df['country'] == c_short) &
                (df['sex_name'] == 'Both')
            ].groupby('year')['val'].mean().reset_index().sort_values('year')

            pred = result[
                (result['measure'] == measure) &
                (result['country'] == c_short) &
                (result['sex'] == 'Both')
            ].groupby('year').agg(
                predicted_val=('predicted_val', 'mean'),
                predicted_lower=('predicted_lower', 'mean'),
                predicted_upper=('predicted_upper', 'mean'),
            ).reset_index().sort_values('year')

            color = COLORS[c_short]

            if len(hist) > 0:
                ax.plot(hist['year'], hist['val'],
                        color=color, linewidth=1.5,
                        label=c_short if idx == 0 else None, zorder=3)

            if len(pred) > 0 and len(hist) > 0:
                last_hist_year = hist['year'].max()
                last_hist_val = hist.loc[hist['year'] == last_hist_year, 'val'].values[0]
                bridge = pd.DataFrame({
                    'year': [last_hist_year],
                    'predicted_val': [last_hist_val],
                    'predicted_lower': [last_hist_val],
                    'predicted_upper': [last_hist_val],
                })
                pred_full = pd.concat([bridge, pred], ignore_index=True).sort_values('year')

                ax.plot(pred_full['year'], pred_full['predicted_val'],
                        color=color, linewidth=1.5, linestyle='--', zorder=3)
                ax.fill_between(pred_full['year'],
                                pred_full['predicted_lower'],
                                pred_full['predicted_upper'],
                                color=color, alpha=0.08, zorder=1)

        ax.axvline(x=2023, color='gray', linewidth=0.8, linestyle=':', alpha=0.6, zorder=2)
        style_ax(ax, measure,
                 ylabel='Rate per 100,000' if col == 0 else None,
                 xlabel='Year' if row == 1 else '',
                 legend=(idx == 0))
        ax.text(-0.06, 1.05, chr(65 + idx), transform=ax.transAxes,
                fontsize=14, fontweight='bold', va='top')

    axes[1][2].set_visible(False)

    for fmt in ['tiff', 'png']:
        fig.savefig(os.path.join(FIGDIR, f'Fig_6countries_prediction.{fmt}'),
                    format=fmt, dpi=300, facecolor='white')
    plt.close()
    print("  → Fig_6countries_prediction saved")


# ================================================================
# FIX 2: ASR Trends — 2×2 layout
# ================================================================
def fix_asr_trends():
    print("Fixing ASR trends figure (2×2)...")

    asr_file = f"{BASEDIR}/原始数据/our data/SDI-1/alzheimer_gbd_g20_1990_2023.csv"
    asr = pd.read_csv(asr_file)
    asr = asr[(asr['age_name'] == 'Age-standardized') & (asr['year'] >= 1990)]
    asr['country'] = asr['location_name'].map(COUNTRY_SHORT)
    asr = asr[asr['country'].notna()]

    measures = [
        ('Deaths', 'Deaths'),
        ('DALYs (Disability-Adjusted Life Years)', 'DALYs'),
        ('Prevalence', 'Prevalence'),
        ('Incidence', 'Incidence'),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.subplots_adjust(hspace=0.28, wspace=0.22, top=0.92)
    fig.suptitle('Age-Standardized Rate Trends of ADOD in 6 Countries (1990–2023)',
                 fontsize=14, fontweight='bold')

    for idx, (measure_full, measure_label) in enumerate(measures):
        row, col = divmod(idx, 2)
        ax = axes[row][col]

        for c_full, c_short in COUNTRY_SHORT.items():
            sub = asr[(asr['measure_name'] == measure_full) &
                      (asr['location_name'] == c_full) &
                      (asr['metric_name'] == 'Rate')]
            if len(sub) == 0:
                continue
            sub = sub.sort_values('year')
            ax.plot(sub['year'], sub['val'],
                    color=COLORS[c_short], linewidth=1.8,
                    label=c_short, zorder=3)

        style_ax(ax, measure_label,
                 ylabel='ASR per 100,000' if col == 0 else None,
                 xlabel='Year' if row == 1 else '',
                 legend=(idx == 0))
        ax.text(-0.06, 1.05, chr(65 + idx), transform=ax.transAxes,
                fontsize=14, fontweight='bold', va='top')

    for fmt in ['tiff', 'png']:
        fig.savefig(os.path.join(FIGDIR, f'Fig_6countries_ASR_trends.{fmt}'),
                    format=fmt, dpi=300, facecolor='white')
    plt.close()
    print("  → Fig_6countries_ASR_trends saved")


# ================================================================
# FIX 3: Decomposition — 2×3 layout
# ================================================================
def fix_decomposition():
    print("Fixing decomposition figure (2×3)...")

    results_df = pd.read_csv(f"{DATADIR}/decomposition_results_6countries.csv")
    measures = ['Deaths', 'DALYs', 'Incidence', 'YLDs', 'YLLs']
    countries_order = ['China', 'USA', 'Japan', 'UK', 'India', 'Brazil']

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.subplots_adjust(hspace=0.35, wspace=0.28, top=0.90)
    fig.suptitle('Decomposition of Changes in ADOD Burden (1990–2023)\n'
                 'Aging Effect vs. Epidemiological Rate Change — 6 Countries',
                 fontsize=13, fontweight='bold')

    for idx, measure in enumerate(measures):
        row, col = divmod(idx, 3)
        ax = axes[row][col]
        sub = results_df[results_df['measure'] == measure]
        sub = sub.set_index('country').reindex(countries_order).reset_index()

        x = np.arange(len(countries_order))
        w = 0.35

        ax.bar(x - w/2, sub['aging_pct'], w,
               color='#E8927C', edgecolor='white', linewidth=0.5,
               label='Aging effect' if idx == 0 else None, zorder=2)
        ax.bar(x + w/2, sub['rate_pct'], w,
               color='#7CB5D2', edgecolor='white', linewidth=0.5,
               label='Rate change' if idx == 0 else None, zorder=2)

        ax.axhline(y=0, color='black', linewidth=0.5, zorder=1)
        ax.set_xticks(x)
        ax.set_xticklabels(countries_order, rotation=45, ha='right', fontsize=8)
        ax.set_title(measure, fontsize=11, fontweight='bold', pad=6)

        if col == 0:
            ax.set_ylabel('Contribution (%)', fontsize=9)

        ax.set_facecolor('#FAFAFA')
        ax.grid(True, axis='y', color='white', linewidth=0.8, zorder=0)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        ax.text(-0.06, 1.05, chr(65 + idx), transform=ax.transAxes,
                fontsize=14, fontweight='bold', va='top')

    axes[0][0].legend(fontsize=8, loc='upper left', framealpha=0.9)
    axes[1][2].set_visible(False)

    for fmt in ['tiff', 'png']:
        fig.savefig(os.path.join(FIGDIR, f'Fig_Decomposition_6countries.{fmt}'),
                    format=fmt, dpi=300, facecolor='white')
    plt.close()
    print("  → Fig_Decomposition_6countries saved")


if __name__ == "__main__":
    fix_prediction()
    fix_asr_trends()
    fix_decomposition()
    print("\nAll 3 figures fixed!")
