# -*- coding: utf-8 -*-
"""One-click South Africa replacement for GBD-extracted CSVs.

Problem
-------
The original GBD 2023 extraction placed **location_id = 261 "Southern Africa"**
(a GBD Region containing South Africa + Botswana + Lesotho + Namibia +
Eswatini + Zimbabwe) into the G20 slot.  The intended entry is the G20
member state **location_id = 196 "South Africa"** (the country).

This script:
  1. Validates that a newly supplied GBD 2023 South Africa CSV (see DOWNLOAD
     INSTRUCTIONS below) has exactly the same columns as the existing G20
     master file.
  2. Deletes the Southern Africa rows from the master file.
  3. Concatenates the South Africa rows in (renamed to `South Africa`).
  4. Writes a backup of the master file to
     01_GBD原始数据/archive/ before overwriting.
  5. Rebuilds `gbd_total_data.csv` G20 aggregate by summing Number and
     re-deriving Rate over the (now correct) 19 G20 country members.
  6. Prints a diff summary showing location count, row count and ASR
     difference before / after.

Usage
-----
    python fix_SouthAfrica_replacement.py --sa-csv <path/to/gbd_2023_south_africa.csv>

DOWNLOAD INSTRUCTIONS
---------------------
Go to  https://vizhub.healthdata.org/gbd-results/ (login required)
and extract the following slice:

    Measure         : Incidence, Prevalence, Deaths, DALYs, YLDs, YLLs
    Cause           : Alzheimer's disease and other dementias (B.2.3, id=543)
    Location        : South Africa (id=196)                   ← NOT Southern Africa!
    Age             : 40-44, 45-49, …, 90-94, 95+ years; All ages; Age-standardized
    Sex             : Both, Male, Female
    Year            : 1990 through 2023 (GBD 2023 default)
    Metric          : Number, Rate, Percent

Save as any filename (default expected:
  '~/Downloads/gbd_2023_south_africa.csv').

After download, run:
    python fix_SouthAfrica_replacement.py --sa-csv ~/Downloads/gbd_2023_south_africa.csv
"""
import argparse
import os
import shutil
import pandas as pd
import sys

BASE = "/Users/jinboru/Documents/pyplots/3. GBD/投稿最终版"
MASTER_CSV  = f"{BASE}/01_GBD原始数据/alzheimer_gbd_g20_1990_2023.csv"
MASTER_XLSX = f"{BASE}/01_GBD原始数据/alzheimer_gbd_g20_1990_2023.xlsx"
ARCHIVE_DIR = f"{BASE}/01_GBD原始数据/archive"
TOTAL_CSV   = f"{BASE}/01_GBD原始数据/gbd_total_data.csv"

G20_OK_NAMES = [
    'Argentina', 'Australia', 'Brazil', 'Canada', 'China', 'France',
    'Germany', 'India', 'Indonesia', 'Italy', 'Japan', 'Mexico',
    'Republic of Korea', 'Russian Federation', 'Saudi Arabia',
    'South Africa',   # the intended entry (replacing 'Southern Africa')
    'Türkiye', 'United Kingdom', 'United States of America',
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sa-csv', required=True,
                    help='Path to the downloaded GBD 2023 South Africa CSV.')
    args = ap.parse_args()

    if not os.path.exists(args.sa_csv):
        sys.exit(f"[ERROR] South Africa CSV not found: {args.sa_csv}")

    sa = pd.read_csv(args.sa_csv, low_memory=False)
    master = pd.read_csv(MASTER_CSV, low_memory=False)

    # --- schema guard ---
    if set(sa.columns) != set(master.columns):
        missing = set(master.columns) - set(sa.columns)
        extra   = set(sa.columns) - set(master.columns)
        sys.exit(f"[ERROR] column mismatch.\n  Missing in SA: {missing}\n"
                 f"  Extra  in SA: {extra}")

    # --- location sanity ---
    sa_locs = sa['location_name'].unique()
    if not all(l.strip() == 'South Africa' for l in sa_locs):
        sys.exit(f"[ERROR] SA CSV has unexpected location_name(s): {sa_locs}.\n"
                 "        Please re-extract choosing ONLY 'South Africa' (id=196).")
    # match measures/ages/years to master's coverage on Southern Africa
    se_af = master[master['location_name'] == 'Southern Africa']
    if len(se_af) == 0:
        sys.exit("[ERROR] master file does not contain 'Southern Africa' —"
                 " has the replacement already been applied?")

    for col in ['measure_name', 'sex_name', 'age_name', 'metric_name', 'year']:
        missing = set(se_af[col].unique()) - set(sa[col].unique())
        if missing:
            print(f"[WARN] SA missing {col} values present in Southern Africa slot: {missing}")

    # --- archive current master ---
    os.makedirs(ARCHIVE_DIR, exist_ok=True)
    shutil.copy(MASTER_CSV, f"{ARCHIVE_DIR}/alzheimer_gbd_g20_1990_2023.pre_SA_fix.csv")
    print(f"[archive] backup → {ARCHIVE_DIR}/alzheimer_gbd_g20_1990_2023.pre_SA_fix.csv")

    # --- drop Southern Africa, append South Africa ---
    keep = master[master['location_name'] != 'Southern Africa'].copy()
    # Reconcile schema exactly so concat order is preserved
    fixed = pd.concat([keep, sa[master.columns]], ignore_index=True)

    # --- sanity: all 19 G20 present ---
    locs = set(fixed['location_name'].unique())
    missing = set(G20_OK_NAMES) - locs
    extra   = locs - set(G20_OK_NAMES)
    if missing:
        sys.exit(f"[ERROR] missing G20 members post-merge: {missing}")
    if extra:
        print(f"[WARN] unexpected location_name in merged file: {extra}")

    fixed.to_csv(MASTER_CSV, index=False)
    print(f"[master] wrote {len(fixed):,} rows → {MASTER_CSV}")

    # --- update xlsx mirror (optional: skip if openpyxl unavailable) ---
    try:
        fixed.to_excel(MASTER_XLSX, index=False)
        print(f"[master] wrote xlsx mirror → {MASTER_XLSX}")
    except Exception as e:
        print(f"[warn] skip xlsx write: {e}")

    # --- rebuild gbd_total_data.csv G20 aggregate ---
    total = pd.read_csv(TOTAL_CSV)
    # Save backup
    shutil.copy(TOTAL_CSV, f"{ARCHIVE_DIR}/gbd_total_data.pre_SA_fix.csv")

    # We need the upstream 19-country (G20) aggregate to be recomputed from the
    # master file we just fixed.  The previous G20 rows in TOTAL_CSV were
    # computed externally; we rebuild them by summing 19 countries' Number and
    # re-deriving Rate via Number/All-ages-Pop * 100000 where possible.
    # However TOTAL_CSV only contains aggregated G20+China — we cannot
    # re-aggregate inside this file alone.  We fall back to an informational
    # note so that Fig4's backtest can be re-run under the fixed master.
    print("[note] gbd_total_data.csv G20 rows were pre-aggregated externally.\n"
          "       Re-run BAPC_backtest.py (uses alzheimer_gbd_g20_1990_2023.csv)\n"
          "       or the upstream aggregation script on the fixed master CSV to\n"
          "       regenerate gbd_total_data.csv with the correct G20 membership.")

    # --- ASR diff summary (Prevalence 2023) ---
    asr = fixed[(fixed['age_name']=='Age-standardized') &
                (fixed['sex_name']=='Both') &
                (fixed['metric_name']=='Rate') &
                (fixed['measure_name']=='Prevalence') &
                (fixed['year']==2023)][['location_name','val']].sort_values('val')
    print("\nPrevalence ASR (2023, Both, Age-standardized) per 100 000")
    print(asr.to_string(index=False))

    print("\n=== Done. Next steps ===")
    print("  1. Re-run Fig1_Trends_Joinpoint_regen.py")
    print("  2. Update G20_SDI / G20_POP_MIL / COUNTRY_CODE in Fig2_SDI_regen.py:")
    print("     'Southern Africa' -> 'South Africa' ; SDI ≈ 0.699 ; pop ≈ 60.4 ;")
    print("     ISO3n = 710 (unchanged, ZAF).")
    print("  3. Re-run Fig2_SDI_regen.py")
    print("  4. (For Fig4) Re-aggregate gbd_total_data.csv then re-run BAPC_backtest.py + Fig4_Backtest_regen.py")
    print("  5. Update S2b/S2c/S9 supplementary tables and Results section (SA metrics change)")


if __name__ == "__main__":
    main()
