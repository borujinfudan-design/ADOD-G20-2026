"""
=============================================================================
BAPC (Prophet-based) Prediction for 6 Countries to 2050
Deaths, DALYs, Incidence, YLDs, YLLs  × 6 Countries × Both/Male/Female × 12 ages
Replicates the same methodology as China+G20 predictions
=============================================================================
"""
import warnings
warnings.filterwarnings('ignore')
import pandas as pd
import numpy as np
from prophet import Prophet
import os, sys

def log(msg): print(msg, flush=True)

OUTDIR = "/Users/jinboru/Documents/pyplots/3. GBD/GBD_6countries"
FIGDIR = "/Users/jinboru/Documents/pyplots/3. GBD/Publication_Figures"

AGE_5YR = [
    '40-44 years', '45-49 years', '50-54 years', '55-59 years',
    '60-64 years', '65-69 years', '70-74 years', '75-79 years',
    '80-84 years', '85-89 years', '90-94 years', '95+ years',
]

COUNTRY_SHORT = {
    'China': 'China',
    'United States of America': 'USA',
    'Japan': 'Japan',
    'United Kingdom': 'UK',
    'India': 'India',
    'Brazil': 'Brazil',
}

MEASURE_MAP = {
    'Deaths': 'Deaths',
    'DALYs (Disability-Adjusted Life Years)': 'DALYs',
    'Incidence': 'Incidence',
    'YLDs (Years Lived with Disability)': 'YLDs',
    'YLLs (Years of Life Lost)': 'YLLs',
}


def predict_prophet(series_df, years_ahead=27):
    """Same Prophet config as existing China/G20 predictions."""
    if len(series_df) < 15:
        return None
    try:
        pdf = series_df[['year', 'val']].rename(columns={'year': 'ds', 'val': 'y'})
        pdf['ds'] = pd.to_datetime(pdf['ds'], format='%Y')

        m = Prophet(
            yearly_seasonality=False,
            weekly_seasonality=False,
            daily_seasonality=False,
            changepoint_prior_scale=0.05,
            interval_width=0.95,
        )
        m.fit(pdf)

        try:
            future = m.make_future_dataframe(periods=years_ahead, freq='YS')
        except Exception:
            future = m.make_future_dataframe(periods=years_ahead, freq='Y')

        fc = m.predict(future)
        fc['year'] = fc['ds'].dt.year
        return fc[['year', 'yhat', 'yhat_lower', 'yhat_upper']]
    except Exception as e:
        return None


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    log("=" * 70)
    log("6-Country Prophet Prediction to 2050")
    log("=" * 70)

    df = pd.read_csv(f"{OUTDIR}/6countries_all_measures_available.csv")
    df['country'] = df['location_name'].map(COUNTRY_SHORT)
    df['measure_short'] = df['measure_name'].map(MEASURE_MAP)
    df = df[df['age_name'].isin(AGE_5YR)]

    all_predictions = []
    total_done = 0
    total_fail = 0

    measures = sorted(MEASURE_MAP.values())
    countries = sorted(COUNTRY_SHORT.values())
    sexes = ['Both', 'Male', 'Female']

    for measure_full, measure_short in MEASURE_MAP.items():
        log(f"\n{'='*60}")
        log(f"{measure_short}")
        log(f"{'='*60}")

        sub_m = df[df['measure_name'] == measure_full]
        if len(sub_m) == 0:
            log(f"  No data for {measure_short}")
            continue

        for country_full, country_short in COUNTRY_SHORT.items():
            for sex in sexes:
                n_done = 0
                n_fail = 0
                for age in AGE_5YR:
                    subset = sub_m[
                        (sub_m['location_name'] == country_full) &
                        (sub_m['sex_name'] == sex) &
                        (sub_m['age_name'] == age)
                    ].sort_values('year')

                    if len(subset) == 0:
                        continue

                    forecast = predict_prophet(subset)
                    if forecast is not None:
                        pred = forecast[forecast['year'] > 2023].copy()
                        pred['measure'] = measure_short
                        pred['country'] = country_short
                        pred['sex'] = sex
                        pred['age'] = age
                        pred = pred.rename(columns={
                            'yhat': 'predicted_val',
                            'yhat_lower': 'predicted_lower',
                            'yhat_upper': 'predicted_upper',
                        })
                        all_predictions.append(pred[
                            ['measure', 'country', 'sex', 'age', 'year',
                             'predicted_val', 'predicted_lower', 'predicted_upper']
                        ])
                        n_done += 1
                    else:
                        n_fail += 1

                total_done += n_done
                total_fail += n_fail
                if n_done > 0 or n_fail > 0:
                    log(f"  {country_short}/{sex}: {n_done} OK, {n_fail} fail")

    if not all_predictions:
        log("ERROR: No predictions generated")
        return

    result = pd.concat(all_predictions, ignore_index=True)
    outpath = os.path.join(OUTDIR, "prediction_6countries_2024_2050.csv")
    result.to_csv(outpath, index=False)
    log(f"\nTotal: {len(result)} rows ({total_done} series, {total_fail} failures)")
    log(f"Saved: {outpath}")

    for m in sorted(result['measure'].unique()):
        sub = result[result['measure'] == m]
        log(f"  {m}: {len(sub)} rows, {sub['country'].nunique()} countries")

    # ===== Publication figure: prediction trends for select measures =====
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'font.family': 'Arial', 'font.size': 9,
        'axes.linewidth': 0.6, 'figure.dpi': 300,
    })

    historical = df.copy()
    historical['country'] = historical['location_name'].map(COUNTRY_SHORT)
    historical['measure_short'] = historical['measure_name'].map(MEASURE_MAP)

    colors = {
        'China': '#E41A1C', 'USA': '#377EB8', 'Japan': '#4DAF4A',
        'UK': '#984EA3', 'India': '#FF7F00', 'Brazil': '#A65628',
    }

    fig_measures = ['Deaths', 'DALYs', 'Incidence']
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.subplots_adjust(wspace=0.25, top=0.85, bottom=0.15)
    fig.suptitle('Projected ADOD Burden in 6 Countries (2024–2050)\nProphet-Based Prediction, All Ages Pooled',
                 fontsize=13, fontweight='bold', y=0.97)

    for idx, measure in enumerate(fig_measures):
        ax = axes[idx]

        for c_full, c_short in COUNTRY_SHORT.items():
            # Historical: sum across ages, Both only
            hist = historical[
                (historical['measure_short'] == measure) &
                (historical['country'] == c_short) &
                (historical['sex_name'] == 'Both')
            ].groupby('year')['val'].mean().reset_index()

            # Prediction
            pred = result[
                (result['measure'] == measure) &
                (result['country'] == c_short) &
                (result['sex'] == 'Both')
            ].groupby('year').agg(
                predicted_val=('predicted_val', 'mean'),
                predicted_lower=('predicted_lower', 'mean'),
                predicted_upper=('predicted_upper', 'mean'),
            ).reset_index()

            if len(hist) > 0:
                ax.plot(hist['year'], hist['val'],
                        color=colors[c_short], linewidth=1.5, label=c_short)
            if len(pred) > 0:
                ax.plot(pred['year'], pred['predicted_val'],
                        color=colors[c_short], linewidth=1.5, linestyle='--')
                ax.fill_between(pred['year'],
                                pred['predicted_lower'], pred['predicted_upper'],
                                color=colors[c_short], alpha=0.1)

        ax.axvline(x=2023, color='gray', linewidth=0.8, linestyle=':', alpha=0.7)
        ax.set_title(measure, fontsize=11, fontweight='bold')
        ax.set_xlabel('Year', fontsize=9)
        if idx == 0:
            ax.set_ylabel('Rate per 100,000', fontsize=9)
            ax.legend(fontsize=7, loc='upper left', ncol=2, framealpha=0.9)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.set_facecolor('#FAFAFA')
        ax.grid(True, axis='y', color='white', linewidth=0.8)
        ax.text(-0.06, 1.05, chr(65 + idx), transform=ax.transAxes,
                fontsize=14, fontweight='bold', va='top')

    for fmt in ['tiff', 'png']:
        fig.savefig(os.path.join(FIGDIR, f'Fig_6countries_prediction.{fmt}'),
                    format=fmt, dpi=300, facecolor='white')
    plt.close()
    log(f"\nFigure saved: {FIGDIR}/Fig_6countries_prediction.tiff")
    log("Done!")


if __name__ == "__main__":
    main()
