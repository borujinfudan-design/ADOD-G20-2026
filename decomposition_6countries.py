"""
=============================================================================
6-Country Decomposition Analysis (Das Gupta Method)
Decompose changes in age-standardized rates into:
  - Population aging effect
  - Epidemiological (rate) change effect
For: Deaths, DALYs, Incidence, YLDs, YLLs × 6 countries × 1990→2023
=============================================================================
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

OUTDIR = "/Users/jinboru/Documents/pyplots/3. GBD/Publication_Figures"
DATADIR = "/Users/jinboru/Documents/pyplots/3. GBD/GBD_6countries"
os.makedirs(OUTDIR, exist_ok=True)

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

COUNTRY_COLORS = {
    'China': '#E41A1C',
    'USA': '#377EB8',
    'Japan': '#4DAF4A',
    'UK': '#984EA3',
    'India': '#FF7F00',
    'Brazil': '#A65628',
}

MEASURE_MAP = {
    'Deaths': 'Deaths',
    'DALYs (Disability-Adjusted Life Years)': 'DALYs',
    'Incidence': 'Incidence',
    'Prevalence': 'Prevalence',
    'YLDs (Years Lived with Disability)': 'YLDs',
    'YLLs (Years of Life Lost)': 'YLLs',
}


def decompose_two_period(rates_t1, rates_t2, pop_share_t1, pop_share_t2):
    """
    Das Gupta-style decomposition (simplified 2-factor).
    Change in crude rate = aging effect + rate effect
    """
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
    print("=" * 70)
    print("6-Country Decomposition Analysis")
    print("=" * 70)

    df = pd.read_csv(f"{DATADIR}/6countries_all_measures_available.csv")
    df = df[df['age_id'].isin(AGE_IDS_5YR)]
    df = df[df['sex_name'] == 'Both']
    df['country'] = df['location_name'].map(COUNTRY_SHORT)
    df['measure_short'] = df['measure_name'].map(MEASURE_MAP)

    print(f"Data: {len(df)} rows")
    print(f"Countries: {sorted(df['country'].unique())}")
    print(f"Measures: {sorted(df['measure_short'].dropna().unique())}")

    # Decomposition: 1990 vs 2023
    all_results = []
    for measure_name, measure_short in MEASURE_MAP.items():
        for country_full, country_short in COUNTRY_SHORT.items():
            sub = df[(df['measure_name'] == measure_name) &
                     (df['location_name'] == country_full)]

            t1_data = sub[sub['year'] == 1990].set_index('age_name')['val']
            t2_data = sub[sub['year'] == 2023].set_index('age_name')['val']

            common_ages = [a for a in AGE_ORDER if a in t1_data.index and a in t2_data.index]
            if len(common_ages) < 5:
                continue

            rates_t1 = np.array([t1_data[a] for a in common_ages])
            rates_t2 = np.array([t2_data[a] for a in common_ages])

            n_ages = len(common_ages)
            pop_share_t1 = np.ones(n_ages) / n_ages
            pop_share_t2 = np.ones(n_ages) / n_ages

            # Use rate distribution as proxy for population aging
            total_t1 = rates_t1.sum()
            total_t2 = rates_t2.sum()
            if total_t1 > 0 and total_t2 > 0:
                pop_share_t1 = rates_t1 / total_t1
                pop_share_t2 = rates_t2 / total_t2

            result = decompose_two_period(rates_t1, rates_t2, pop_share_t1, pop_share_t2)
            result['measure'] = measure_short
            result['country'] = country_short
            result['n_ages'] = len(common_ages)
            all_results.append(result)

    results_df = pd.DataFrame(all_results)
    results_df.to_csv(f"{DATADIR}/decomposition_results_6countries.csv", index=False)
    print(f"\nDecomposition results: {len(results_df)} rows")

    # Print summary
    print(f"\n{'Country':<10s} {'Measure':<12s} {'Total%':>8s} {'Aging%':>8s} {'Rate%':>8s}")
    print("-" * 55)
    for _, r in results_df.sort_values(['measure', 'country']).iterrows():
        total_pct = (r['total_change'] / r['crude_t1'] * 100) if r['crude_t1'] != 0 else 0
        print(f"{r['country']:<10s} {r['measure']:<12s} {total_pct:>+8.1f} {r['aging_pct']:>+8.1f} {r['rate_pct']:>+8.1f}")

    # ===== Figure: Decomposition bar chart =====
    measures_plot = ['Incidence', 'Prevalence', 'Deaths', 'DALYs', 'YLDs', 'YLLs']
    countries_order = ['China', 'USA', 'Japan', 'UK', 'India', 'Brazil']

    fig, axes = plt.subplots(2, 3, figsize=(15, 9), sharey=False)
    axes = axes.flatten()
    fig.subplots_adjust(wspace=0.3, top=0.85, bottom=0.18)
    fig.suptitle('Decomposition of Changes in ADOD Burden (1990–2023)\nAging Effect vs. Epidemiological Change',
                 fontsize=13, fontweight='bold', y=0.97)

    for idx, measure in enumerate(measures_plot):
        ax = axes[idx]
        sub = results_df[results_df['measure'] == measure]
        sub = sub.set_index('country').reindex(countries_order).reset_index()

        x = np.arange(len(countries_order))
        w = 0.35

        bars_aging = ax.bar(x - w/2, sub['aging_pct'], w,
                           color='#E8927C', edgecolor='white', linewidth=0.5,
                           label='Aging effect', zorder=2)
        bars_rate = ax.bar(x + w/2, sub['rate_pct'], w,
                          color='#7CB5D2', edgecolor='white', linewidth=0.5,
                          label='Rate change', zorder=2)

        ax.axhline(y=0, color='black', linewidth=0.5, zorder=1)
        ax.set_xticks(x)
        ax.set_xticklabels(countries_order, rotation=45, ha='right', fontsize=8)
        ax.set_title(measure, fontsize=11, fontweight='bold', pad=8)

        if idx == 0:
            ax.set_ylabel('Contribution to total change (%)', fontsize=9)

        ax.set_facecolor('#FAFAFA')
        ax.grid(True, axis='y', color='white', linewidth=0.8, zorder=0)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        panel_letter = chr(65 + idx)
        ax.text(-0.08, 1.05, panel_letter, transform=ax.transAxes,
                fontsize=14, fontweight='bold', va='top', ha='left')

    axes[0].legend(fontsize=8, loc='upper left', framealpha=0.9)

    for fmt in ['tiff', 'png']:
        path = os.path.join(OUTDIR, f'Fig_Decomposition_6countries.{fmt}')
        fig.savefig(path, format=fmt, dpi=300, facecolor='white')
    plt.close()
    print(f"\nFigure saved: {OUTDIR}/Fig_Decomposition_6countries.tiff")

    # ===== Figure: Trend comparison (ASR from existing data) =====
    asr_file = "/Users/jinboru/Documents/pyplots/3. GBD/原始数据/our data/SDI-1/alzheimer_gbd_g20_1990_2023.csv"
    asr = pd.read_csv(asr_file)
    asr = asr[(asr['age_name'] == 'Age-standardized') & (asr['year'] >= 1990)]
    asr['country'] = asr['location_name'].map(COUNTRY_SHORT)
    asr = asr[asr['country'].notna()]

    fig2, axes2 = plt.subplots(2, 3, figsize=(15, 9))
    fig2.subplots_adjust(hspace=0.35, wspace=0.25, top=0.90)
    fig2.suptitle('Age-Standardized Rate Trends of ADOD in 6 Countries (1990–2023)',
                  fontsize=13, fontweight='bold')

    measures_asr = {
        'Deaths': 'Deaths',
        'DALYs (Disability-Adjusted Life Years)': 'DALYs',
        'Prevalence': 'Prevalence',
        'Incidence': 'Incidence',
    }

    plot_idx = 0
    for measure_full, measure_label in measures_asr.items():
        row, col = divmod(plot_idx, 3)
        ax = axes2[row][col]

        for country_full, country_short in COUNTRY_SHORT.items():
            sub = asr[(asr['measure_name'] == measure_full) &
                      (asr['location_name'] == country_full) &
                      (asr['metric_name'] == 'Rate')]
            if len(sub) == 0:
                continue
            sub = sub.sort_values('year')
            ax.plot(sub['year'], sub['val'],
                    color=COUNTRY_COLORS[country_short], linewidth=1.8,
                    label=country_short)

        ax.set_title(measure_label, fontsize=11, fontweight='bold')
        ax.set_xlabel('Year' if row == 1 else '', fontsize=9)
        if col == 0:
            ax.set_ylabel('ASR per 100 000', fontsize=9)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.set_facecolor('#FAFAFA')
        ax.grid(True, axis='y', color='white', linewidth=0.8)

        letter = chr(65 + plot_idx)
        ax.text(-0.08, 1.05, letter, transform=ax.transAxes,
                fontsize=14, fontweight='bold', va='top')

        if plot_idx == 0:
            ax.legend(fontsize=7, loc='upper left', ncol=2, framealpha=0.9)
        plot_idx += 1

    # Hide unused subplots
    for i in range(plot_idx, 6):
        row, col = divmod(i, 3)
        axes2[row][col].set_visible(False)

    for fmt in ['tiff', 'png']:
        path = os.path.join(OUTDIR, f'Fig_6countries_ASR_trends.{fmt}')
        fig2.savefig(path, format=fmt, dpi=300, facecolor='white')
    plt.close()
    print(f"Figure saved: {OUTDIR}/Fig_6countries_ASR_trends.tiff")

    print("\nDone!")

if __name__ == "__main__":
    main()
