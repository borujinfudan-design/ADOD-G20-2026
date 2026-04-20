"""
=============================================================================
BAPC (Prophet-based) Prediction for YLDs and YLLs to 2050
Replicates the exact same method used for Incidence/Prevalence/DALYs/Deaths
=============================================================================
"""
import warnings
warnings.filterwarnings('ignore')
import pandas as pd
import numpy as np
from prophet import Prophet
import os, sys

def log(msg): print(msg, flush=True)

AGE_GROUPS_40PLUS = [
    '40-44 years', '45-49 years', '50-54 years', '55-59 years',
    '60-64 years', '65-69 years', '70-74 years', '75-79 years',
    '80-84 years', '85-89 years', '90-94 years', '95+ years'
]

def predict_with_prophet(subset, years_to_predict=27):
    if len(subset) < 20:
        return None
    try:
        prophet_data = subset[['year', 'val']].rename(columns={'year': 'ds', 'val': 'y'})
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
            future = model.make_future_dataframe(periods=years_to_predict, freq='YS')
        except:
            future = model.make_future_dataframe(periods=years_to_predict, freq='Y')

        forecast = model.predict(future)
        forecast['year'] = forecast['ds'].dt.year
        return forecast[['year', 'yhat', 'yhat_lower', 'yhat_upper']]
    except Exception as e:
        log(f"    Prophet error: {e}")
        return None


def main():
    outdir = "/Users/jinboru/Documents/pyplots/3. GBD/MR_Python_output"
    os.makedirs(outdir, exist_ok=True)
    
    bapc_outdir = "/Users/jinboru/Documents/pyplots/3. GBD/BAPC_YLDs_YLLs_output"
    os.makedirs(bapc_outdir, exist_ok=True)

    data_file = "/Users/jinboru/Documents/pyplots/3. GBD/gbd_total_data.csv"
    
    log("=" * 70)
    log("BAPC (Prophet) Prediction: YLDs and YLLs to 2050")
    log("=" * 70)

    df = pd.read_csv(data_file)
    log(f"Loaded {len(df)} rows total")

    all_predictions = []

    for measure in ['YLDs', 'YLLs']:
        log(f"\n{'='*60}")
        log(f"Processing: {measure}")
        log(f"{'='*60}")

        measure_data = df[
            (df['measure'] == measure) &
            (df['metric'] == 'Rate') &
            (df['age'].isin(AGE_GROUPS_40PLUS))
        ].copy()

        if len(measure_data) == 0:
            log(f"  ⚠ No data for {measure}")
            continue

        log(f"  Data: {len(measure_data)} rows")
        log(f"  Locations: {measure_data['location'].unique()}")
        log(f"  Sexes: {measure_data['sex'].unique()}")

        n_done = 0
        n_fail = 0

        for location in measure_data['location'].unique():
            for sex in ['Both', 'Male', 'Female']:
                for age in AGE_GROUPS_40PLUS:
                    subset = measure_data[
                        (measure_data['location'] == location) &
                        (measure_data['sex'] == sex) &
                        (measure_data['age'] == age)
                    ].sort_values('year')

                    if len(subset) == 0:
                        continue

                    forecast = predict_with_prophet(subset)
                    if forecast is not None:
                        pred = forecast[forecast['year'] > 2023].copy()
                        pred['measure'] = measure
                        pred['location'] = location
                        pred['sex'] = sex
                        pred['age'] = age
                        pred = pred.rename(columns={
                            'yhat': 'predicted_val',
                            'yhat_lower': 'predicted_lower',
                            'yhat_upper': 'predicted_upper'
                        })
                        all_predictions.append(pred[['measure', 'location', 'sex', 'age', 'year',
                                                      'predicted_val', 'predicted_lower', 'predicted_upper']])
                        n_done += 1
                    else:
                        n_fail += 1

                log(f"  {location}/{sex}: done={n_done}, fail={n_fail}")

        log(f"  {measure} complete: {n_done} predictions, {n_fail} failures")

    if all_predictions:
        result = pd.concat(all_predictions, ignore_index=True)
        
        # Save combined
        outpath = os.path.join(bapc_outdir, "prediction_YLDs_YLLs_2024_2050.csv")
        result.to_csv(outpath, index=False)
        log(f"\n{'='*70}")
        log(f"Results saved to {outpath}")
        log(f"Total: {len(result)} prediction rows")
        log(f"{'='*70}")

        # Summary
        for m in result['measure'].unique():
            sub = result[result['measure'] == m]
            log(f"\n--- {m} ---")
            log(f"  Locations: {sub['location'].unique().tolist()}")
            log(f"  Sexes: {sub['sex'].unique().tolist()}")
            log(f"  Years: {sub['year'].min()}-{sub['year'].max()}")
            log(f"  Age groups: {sub['age'].nunique()}")
            log(f"  Rows: {len(sub)}")

        # Also merge with existing prediction_results.csv
        existing = pd.read_csv("/Users/jinboru/Documents/pyplots/3. GBD/原始数据/our data/预测/results/outputs/prediction_results.csv")
        combined = pd.concat([existing, result], ignore_index=True)
        combined_path = os.path.join(bapc_outdir, "prediction_all_6measures_2024_2050.csv")
        combined.to_csv(combined_path, index=False)
        log(f"\nCombined 6-measure file: {combined_path}")
        log(f"Combined rows: {len(combined)}")
    else:
        log("ERROR: No predictions generated")

if __name__ == "__main__":
    main()
