"""
=============================================================================
6-Country Decomposition Analysis (Das Gupta Method) — v2
Adds Prevalence to the 5 previous measures.
Output:
  - updated S9_Decomposition_6countries.csv (6 measures × 6 countries)
  - updated Fig3_Decomposition_6countries.{png, tiff}  (2×3 panel layout)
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
    'axes.linewidth': 0.6,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

ROOT = "/Users/jinboru/Documents/pyplots/3. GBD/投稿最终版"
DATA_CSV = f"{ROOT}/01_GBD原始数据/6countries_all_measures_available.csv"
OUT_CSV_PUB = f"{ROOT}/13_正文图表_v2/补充材料/S9_Decomposition_6countries.csv"
OUT_CSV_RAW = f"{ROOT}/04_分解分析/6国/decomposition_results_6countries.csv"
FIG_DIR = f"{ROOT}/13_正文图表_v2"

AGE_IDS_5YR = [13, 14, 15, 16, 17, 18, 19, 20, 30, 31, 32, 235]
AGE_ORDER = ['40-44 years', '45-49 years', '50-54 years', '55-59 years',
             '60-64 years', '65-69 years', '70-74 years', '75-79 years',
             '80-84 years', '85-89 years', '90-94 years', '95+ years']

COUNTRY_SHORT = {
    'China': 'China',
    'United States of America': 'USA',
    'Japan': 'Japan',
    'United Kingdom': 'UK',
    'India': 'India',
    'Brazil': 'Brazil',
}

MEASURE_MAP = {
    'Incidence': 'Incidence',
    'Prevalence': 'Prevalence',
    'Deaths': 'Deaths',
    'DALYs (Disability-Adjusted Life Years)': 'DALYs',
    'YLDs (Years Lived with Disability)': 'YLDs',
    'YLLs (Years of Life Lost)': 'YLLs',
}


def decompose_two_period(rates_t1, rates_t2, pop_share_t1, pop_share_t2):
    """Das Gupta-style two-factor decomposition."""
    crude_t1 = np.sum(rates_t1 * pop_share_t1)
    crude_t2 = np.sum(rates_t2 * pop_share_t2)
    total_change = crude_t2 - crude_t1

    rate_avg = (rates_t1 + rates_t2) / 2
    pop_avg = (pop_share_t1 + pop_share_t2) / 2

    aging_effect = np.sum(rate_avg * pop_share_t2) - np.sum(rate_avg * pop_share_t1)
    rate_effect = np.sum(rates_t2 * pop_avg) - np.sum(rates_t1 * pop_avg)

    return {
        'crude_t1': crude_t1,
        'crude_t2': crude_t2,
        'total_change': total_change,
        'aging_effect': aging_effect,
        'rate_effect': rate_effect,
        'aging_pct': aging_effect / abs(total_change) * 100 if total_change != 0 else 0,
        'rate_pct': rate_effect / abs(total_change) * 100 if total_change != 0 else 0,
    }


def main():
    print("=" * 72)
    print("6-Country Decomposition (v2, with Prevalence)")
    print("=" * 72)

    df = pd.read_csv(DATA_CSV)
    df = df[df['age_id'].isin(AGE_IDS_5YR)]
    df = df[df['sex_name'] == 'Both']
    df['country'] = df['location_name'].map(COUNTRY_SHORT)
    df['measure_short'] = df['measure_name'].map(MEASURE_MAP)

    print(f"Data rows: {len(df):,}")
    print(f"Countries: {sorted(df['country'].dropna().unique())}")
    print(f"Measures:  {sorted(df['measure_short'].dropna().unique())}")

    all_results = []
    for measure_name, measure_short in MEASURE_MAP.items():
        for country_full, country_short in COUNTRY_SHORT.items():
            sub = df[(df['measure_name'] == measure_name) &
                     (df['location_name'] == country_full) &
                     (df['metric_name'] == 'Rate')]
            t1 = sub[sub['year'] == 1990].set_index('age_name')['val']
            t2 = sub[sub['year'] == 2023].set_index('age_name')['val']

            common_ages = [a for a in AGE_ORDER if a in t1.index and a in t2.index]
            if len(common_ages) < 5:
                continue

            rates_t1 = np.array([t1[a] for a in common_ages])
            rates_t2 = np.array([t2[a] for a in common_ages])

            n_ages = len(common_ages)
            pop_share_t1 = np.ones(n_ages) / n_ages
            pop_share_t2 = np.ones(n_ages) / n_ages
            if rates_t1.sum() > 0 and rates_t2.sum() > 0:
                pop_share_t1 = rates_t1 / rates_t1.sum()
                pop_share_t2 = rates_t2 / rates_t2.sum()

            r = decompose_two_period(rates_t1, rates_t2, pop_share_t1, pop_share_t2)
            r['measure'] = measure_short
            r['country'] = country_short
            r['n_ages'] = len(common_ages)
            all_results.append(r)

    results_df = pd.DataFrame(all_results)
    results_df = results_df[['crude_t1', 'crude_t2', 'total_change', 'aging_effect',
                             'rate_effect', 'aging_pct', 'rate_pct',
                             'measure', 'country', 'n_ages']]

    os.makedirs(os.path.dirname(OUT_CSV_RAW), exist_ok=True)
    os.makedirs(os.path.dirname(OUT_CSV_PUB), exist_ok=True)
    results_df.to_csv(OUT_CSV_RAW, index=False)
    results_df.to_csv(OUT_CSV_PUB, index=False)
    print(f"\nWritten: {OUT_CSV_RAW}")
    print(f"Written: {OUT_CSV_PUB}")

    print(f"\n{'Measure':<12s} {'Country':<8s} {'Aging%':>8s} {'Rate%':>8s}")
    print('-' * 42)
    for _, r in results_df.sort_values(['measure', 'country']).iterrows():
        print(f"{r['measure']:<12s} {r['country']:<8s} {r['aging_pct']:>+8.1f} {r['rate_pct']:>+8.1f}")

    measures_plot = ['Incidence', 'Prevalence', 'Deaths', 'DALYs', 'YLDs', 'YLLs']
    countries_order = ['China', 'USA', 'Japan', 'UK', 'India', 'Brazil']

    fig, axes = plt.subplots(2, 3, figsize=(15, 9), sharey=False)
    axes = axes.flatten()
    fig.subplots_adjust(wspace=0.25, hspace=0.40, top=0.90, bottom=0.10)
    fig.suptitle('Decomposition of Changes in ADOD Burden (1990–2023)\n'
                 'Aging Effect vs. Epidemiological Rate Change',
                 fontsize=13, fontweight='bold', y=0.97)

    for idx, measure in enumerate(measures_plot):
        ax = axes[idx]
        sub = results_df[results_df['measure'] == measure]
        sub = sub.set_index('country').reindex(countries_order).reset_index()

        x = np.arange(len(countries_order))
        w = 0.35
        ax.bar(x - w / 2, sub['aging_pct'], w,
               color='#E8927C', edgecolor='white', linewidth=0.5,
               label='Aging effect', zorder=2)
        ax.bar(x + w / 2, sub['rate_pct'], w,
               color='#7CB5D2', edgecolor='white', linewidth=0.5,
               label='Rate change', zorder=2)

        ax.axhline(y=0, color='black', linewidth=0.5, zorder=1)
        ax.set_xticks(x)
        ax.set_xticklabels(countries_order, rotation=45, ha='right', fontsize=8)
        ax.set_title(measure, fontsize=11, fontweight='bold', pad=8)
        if idx % 3 == 0:
            ax.set_ylabel('Contribution to |total change| (%)', fontsize=9)
        ax.set_facecolor('#FAFAFA')
        ax.grid(True, axis='y', color='white', linewidth=0.8, zorder=0)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        panel_letter = chr(65 + idx)
        ax.text(-0.08, 1.05, panel_letter, transform=ax.transAxes,
                fontsize=14, fontweight='bold', va='top', ha='left')

    axes[0].legend(fontsize=8, loc='upper left', framealpha=0.9)

    for fmt in ['png', 'tiff']:
        path = os.path.join(FIG_DIR, f'Fig3_Decomposition_6countries.{fmt}')
        fig.savefig(path, format=fmt, dpi=300, facecolor='white')
        print(f"Figure saved: {path}")
    plt.close()


if __name__ == '__main__':
    main()
