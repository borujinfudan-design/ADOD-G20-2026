"""
=============================================================================
BAPC Backtesting Validation
Train on 1990-2018, predict 2019-2023, compare with actual data
=============================================================================
"""
import warnings
warnings.filterwarnings('ignore')
import pandas as pd
import numpy as np
from prophet import Prophet
import os

def log(msg): print(msg, flush=True)

AGE_GROUPS_40PLUS = [
    '40-44 years', '45-49 years', '50-54 years', '55-59 years',
    '60-64 years', '65-69 years', '70-74 years', '75-79 years',
    '80-84 years', '85-89 years', '90-94 years', '95+ years'
]

def predict_with_prophet_backtest(subset, train_end=2018, pred_years=5):
    train = subset[subset['year'] <= train_end].copy()
    if len(train) < 15:
        return None
    try:
        prophet_data = train[['year', 'val']].rename(columns={'year': 'ds', 'val': 'y'})
        prophet_data['ds'] = pd.to_datetime(prophet_data['ds'], format='%Y')

        model = Prophet(
            yearly_seasonality=False,
            weekly_seasonality=False,
            daily_seasonality=False,
            changepoint_prior_scale=0.05,
            interval_width=0.95,
        )
        model.fit(prophet_data)

        try:
            future = model.make_future_dataframe(periods=pred_years, freq='YS')
        except:
            future = model.make_future_dataframe(periods=pred_years, freq='Y')

        forecast = model.predict(future)
        forecast['year'] = forecast['ds'].dt.year
        pred = forecast[forecast['year'] > train_end][['year', 'yhat', 'yhat_lower', 'yhat_upper']]
        return pred
    except:
        return None

def main():
    outdir = "/Users/jinboru/Documents/pyplots/3. GBD/BAPC_YLDs_YLLs_output"
    os.makedirs(outdir, exist_ok=True)

    data_file = "/Users/jinboru/Documents/pyplots/3. GBD/gbd_total_data.csv"
    df = pd.read_csv(data_file)

    log("=" * 70)
    log("BAPC BACKTESTING: Train 1990-2018 → Predict 2019-2023")
    log("=" * 70)

    all_results = []
    measures = ['Incidence', 'Prevalence', 'DALYs', 'Deaths', 'YLDs', 'YLLs']

    for measure in measures:
        log(f"\n--- {measure} ---")
        measure_data = df[
            (df['measure'] == measure) &
            (df['metric'] == 'Rate') &
            (df['age'].isin(AGE_GROUPS_40PLUS))
        ].copy()

        if len(measure_data) == 0:
            log(f"  No data for {measure}")
            continue

        n_done = 0
        for location in measure_data['location'].unique():
            for sex in measure_data['sex'].unique():
                if sex not in ['Both', 'Male', 'Female']:
                    continue
                for age in AGE_GROUPS_40PLUS:
                    subset = measure_data[
                        (measure_data['location'] == location) &
                        (measure_data['sex'] == sex) &
                        (measure_data['age'] == age)
                    ].sort_values('year')

                    if len(subset) == 0:
                        continue

                    forecast = predict_with_prophet_backtest(subset)
                    if forecast is None:
                        continue

                    actual = subset[subset['year'].between(2019, 2023)][['year', 'val']].copy()
                    if len(actual) == 0:
                        continue

                    merged = pd.merge(forecast, actual, on='year')
                    for _, row in merged.iterrows():
                        all_results.append({
                            'measure': measure,
                            'location': location,
                            'sex': sex,
                            'age': age,
                            'year': int(row['year']),
                            'actual': row['val'],
                            'predicted': row['yhat'],
                            'pred_lower': row['yhat_lower'],
                            'pred_upper': row['yhat_upper'],
                            'error': row['yhat'] - row['val'],
                            'pct_error': abs(row['yhat'] - row['val']) / max(row['val'], 1e-10) * 100,
                            'in_CI': 1 if row['yhat_lower'] <= row['val'] <= row['yhat_upper'] else 0,
                        })
                    n_done += 1

        log(f"  {measure}: {n_done} age-sex-location groups backtested")

    if all_results:
        result = pd.DataFrame(all_results)
        outpath = os.path.join(outdir, "backtest_results_2019_2023.csv")
        result.to_csv(outpath, index=False)
        log(f"\n{'='*70}")
        log(f"Backtest results saved to {outpath}")
        log(f"Total: {len(result)} rows")
        log(f"{'='*70}")

        # Summary statistics
        log("\n=== BACKTEST SUMMARY ===")
        log(f"{'Measure':<15s} {'Location':<10s} {'MAPE%':>8s} {'RMSE':>10s} {'Coverage%':>10s} {'N':>5s}")
        log("-" * 65)
        for measure in measures:
            for location in ['China', 'G20']:
                sub = result[(result['measure'] == measure) & (result['location'] == location)]
                if len(sub) == 0:
                    continue
                mape = sub['pct_error'].mean()
                rmse = np.sqrt(np.mean(sub['error']**2))
                coverage = sub['in_CI'].mean() * 100
                log(f"{measure:<15s} {location:<10s} {mape:>8.2f} {rmse:>10.2f} {coverage:>10.1f} {len(sub):>5d}")

        # Overall summary
        log(f"\n--- Overall ---")
        mape_all = result['pct_error'].mean()
        coverage_all = result['in_CI'].mean() * 100
        log(f"  Overall MAPE: {mape_all:.2f}%")
        log(f"  Overall 95% CI Coverage: {coverage_all:.1f}%")
        log(f"  (Expected: ~95% if model is well-calibrated)")

    else:
        log("ERROR: No backtest results")

if __name__ == "__main__":
    main()
