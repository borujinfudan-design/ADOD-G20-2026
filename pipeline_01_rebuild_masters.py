# -*- coding: utf-8 -*-
"""
=============================================================================
Pipeline Stage 1 — Rebuild canonical master CSVs from raw_downloads/
=============================================================================

Inputs (all from single source of truth 01_GBD原始数据/raw_downloads/):
  A.  SA_faa8cfaa-1.csv       (South Africa, country-level, 1980-2023, all 6 measures)
  B1. 6C_Prev_MF_cec1658f-1.csv (6 countries Prevalence × Male/Female, English, 1990-2023)
  B2. 6C_Prev_Both_95dd99b8-1.csv (6 countries Prevalence × Both, 中文, 1990-2023)

Outputs (overwrite derived masters in 01_GBD原始数据/):
  1. alzheimer_gbd_g20_1990_2023.csv   (G20 19-country master, Southern Africa → South Africa)
  2. alzheimer_gbd_g20_1990_2023.xlsx  (same, Excel)
  3. 6countries_all_measures_available.csv (6-country age-specific master, Prev补齐 2001-2022)
  4. gbd_total_data.csv                (China + G20 aggregate, rebuilt from (1))

QA:
  - _QA_reports/pipeline_01_QA.csv        (key numerical diffs old vs new)
  - _QA_reports/pipeline_01_log.txt       (detailed step-by-step log)
"""
from __future__ import annotations
import os, sys, datetime, shutil, hashlib
import pandas as pd

BASE = "/Users/jinboru/Documents/pyplots/3. GBD/投稿最终版"
RAW  = f"{BASE}/01_GBD原始数据/raw_downloads"
MASTER_G20  = f"{BASE}/01_GBD原始数据/alzheimer_gbd_g20_1990_2023.csv"
MASTER_G20X = f"{BASE}/01_GBD原始数据/alzheimer_gbd_g20_1990_2023.xlsx"
MASTER_6C   = f"{BASE}/01_GBD原始数据/6countries_all_measures_available.csv"
TOTAL_CSV   = f"{BASE}/01_GBD原始数据/gbd_total_data.csv"
QA_DIR      = f"{BASE}/_QA_reports"
os.makedirs(QA_DIR, exist_ok=True)

LOGLINES: list[str] = []
def log(msg: str):
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line)
    LOGLINES.append(line)

# ----------------------------------------------------------------------------
# Chinese → English mapping dictionaries (IHME GBD conventions)
# ----------------------------------------------------------------------------
ZH2EN_MEASURE = {
    '死亡'     : 'Deaths',
    '发病率'   : 'Incidence',
    '患病率'   : 'Prevalence',
    '伤残调整生命年': 'DALYs (Disability-Adjusted Life Years)',
    '伤残损失生命年': 'YLDs (Years Lived with Disability)',
    '早死损失生命年': 'YLLs (Years of Life Lost)',
}
ZH2EN_SEX   = {'合计':'Both', '男':'Male', '女':'Female'}
ZH2EN_METRIC= {'数量':'Number', '率':'Rate', '百分比':'Percent'}
ZH2EN_LOC   = {
    '南非':'South Africa', '中国':'China', '印度':'India',
    '巴西':'Brazil', '日本':'Japan',
    '美利坚合众国':'United States of America', '英国':'United Kingdom',
}
ZH2EN_CAUSE = {'阿尔茨海默病和其他痴呆': "Alzheimer's disease and other dementias"}

# age_id → canonical English age name (GBD official)
AGE_ID2EN = {
    1:  'All ages',                    # rare
    22: 'All ages',                    # IHME uses 22 for All ages
    27: 'Age-standardized',
    13: '40-44 years', 14: '45-49 years', 15: '50-54 years', 16: '55-59 years',
    17: '60-64 years', 18: '65-69 years', 19: '70-74 years', 20: '75-79 years',
    30: '80-84 years', 31: '85-89 years', 32: '90-94 years', 235:'95+ years',
}
# IHME sometimes uses population_group_name 'All Population' (kept as is).

def to_english(df: pd.DataFrame) -> pd.DataFrame:
    """Map Chinese values → English canonical forms using the dictionaries above.
    Only maps columns that already exist; unknown values are preserved so we can
    detect them in QA."""
    out = df.copy()
    if 'measure_name' in out.columns:
        out['measure_name']  = out['measure_name'].replace(ZH2EN_MEASURE)
    if 'sex_name' in out.columns:
        out['sex_name']      = out['sex_name'].replace(ZH2EN_SEX)
    if 'metric_name' in out.columns:
        out['metric_name']   = out['metric_name'].replace(ZH2EN_METRIC)
    if 'location_name' in out.columns:
        out['location_name'] = out['location_name'].replace(ZH2EN_LOC)
    if 'cause_name' in out.columns:
        out['cause_name']    = out['cause_name'].replace(ZH2EN_CAUSE)
    # age_name from age_id, to unify Chinese variants ('40-44岁' / '>95岁' / etc)
    if 'age_id' in out.columns:
        out['age_name'] = out['age_id'].map(AGE_ID2EN).fillna(out['age_name'])
    return out


# ============================================================================
# STEP 1 — Load current masters (keep snapshots for diff)
# ============================================================================
log("STEP 1  Loading current masters …")
old_g20 = pd.read_csv(MASTER_G20, low_memory=False)
old_6c  = pd.read_csv(MASTER_6C,  low_memory=False)
log(f"   old G20 master     : {old_g20.shape}  (locations={old_g20['location_name'].nunique()})")
log(f"   old 6-country master: {old_6c.shape}")

# Snapshot key numbers for QA
def g20_snap(df: pd.DataFrame, tag: str) -> dict:
    """Return 19 key numbers summarizing a G20 master for QA comparison."""
    snap: dict = {}
    snap[f'{tag}_n_rows']   = len(df)
    snap[f'{tag}_n_loc']    = df['location_name'].nunique()
    snap[f'{tag}_has_SouthAfrica']    = 'South Africa'    in df['location_name'].values
    snap[f'{tag}_has_SouthernAfrica'] = 'Southern Africa' in df['location_name'].values
    q = df[(df['location_name'].isin(['Southern Africa','South Africa'])) &
           (df['measure_name']=='Incidence') &
           (df['age_name']=='Age-standardized') &
           (df['metric_name']=='Rate') &
           (df['year']==2023) & (df['sex_name']=='Both')]
    if len(q):
        snap[f'{tag}_SA_Inc_ASR_2023'] = float(q['val'].iloc[0])
    return snap

snap = {}
snap.update(g20_snap(old_g20, 'old'))


# ============================================================================
# STEP 2 — A: Replace Southern Africa → South Africa in G20 master
# ============================================================================
log("")
log("STEP 2  Replace Southern Africa → South Africa in G20 master")
SA = pd.read_csv(f"{RAW}/A_SouthAfrica_all_measures/SA_faa8cfaa-1.csv", low_memory=False)
log(f"   SA raw download    : {SA.shape}")

SA_en = to_english(SA)
# Filter to master schema
sa_flt = SA_en[
    SA_en['measure_name'].isin(['Deaths','Incidence','Prevalence','DALYs (Disability-Adjusted Life Years)']) &
    SA_en['age_id'].isin([22, 27]) &
    (SA_en['sex_name']=='Both') &
    SA_en['metric_name'].isin(['Number','Rate']) &
    (SA_en['year']>=1980) & (SA_en['year']<=2023)
].copy()
# Reorder columns to match master exactly
sa_flt = sa_flt[old_g20.columns.tolist()]
log(f"   SA after schema filter: {sa_flt.shape}  (expected 438 to match Southern Africa slice)")

# Remove Southern Africa, append South Africa
new_g20 = old_g20[old_g20['location_name'] != 'Southern Africa'].copy()
log(f"   after remove Southern Africa: {new_g20.shape}")
new_g20 = pd.concat([new_g20, sa_flt], ignore_index=True)
new_g20 = new_g20.sort_values(['measure_name','location_name','age_name','metric_name','year'],
                              kind='stable').reset_index(drop=True)
log(f"   after append South Africa  : {new_g20.shape}")

# Sanity checks
assert 'South Africa' in new_g20['location_name'].values, "South Africa not inserted!"
assert 'Southern Africa' not in new_g20['location_name'].values, "Southern Africa not removed!"
assert new_g20['location_name'].nunique() == 19, f"Expected 19 locations, got {new_g20['location_name'].nunique()}"
assert sa_flt.shape[0] == 438, f"SA rows should be 438, got {sa_flt.shape[0]}"
log("   ✅ SA replacement passed all sanity checks")

snap.update(g20_snap(new_g20, 'new'))


# ============================================================================
# STEP 3 — B: Fill 6-country master Prevalence 2001-2022 gap
# ============================================================================
log("")
log("STEP 3  Fill 6-country master Prevalence 2001-2022 gap")
B1 = pd.read_csv(f"{RAW}/B1_6countries_Prevalence_MF/6C_Prev_MF_cec1658f-1.csv", low_memory=False)
B2 = pd.read_csv(f"{RAW}/B2_6countries_Prevalence_Both/6C_Prev_Both_95dd99b8-1.csv", low_memory=False)
log(f"   B1 (English M/F) : {B1.shape}")
log(f"   B2 (中文 Both)   : {B2.shape}")

B2_en = to_english(B2)
# Drop Percent metric (master only keeps Number & Rate)
B2_en = B2_en[B2_en['metric_name'].isin(['Number','Rate'])].copy()
log(f"   B2 after Chinese→English + drop Percent: {B2_en.shape}")

B_combined = pd.concat([B1, B2_en], ignore_index=True)
B_combined = B_combined[old_6c.columns.tolist()]  # align schema
log(f"   B_combined (B1+B2, 1990-2023 full): {B_combined.shape}")

# Strategy: old master's Prev coverage is sparse (Both 12yr + M/F 1yr only). Safest
# is to DROP ALL old Prevalence rows and re-insert B_combined which is authoritative
# and complete (1990-2023, 3 sex × 14 ages × 2 metrics = complete).
keep_mask = ~(old_6c['measure_name']=='Prevalence')
new_6c = old_6c[keep_mask].copy()
log(f"   old 6c after dropping ALL Prevalence: {new_6c.shape}")
new_6c = pd.concat([new_6c, B_combined], ignore_index=True)
new_6c = new_6c.sort_values(['measure_name','location_name','age_name','sex_name','metric_name','year'],
                            kind='stable').reset_index(drop=True)
log(f"   new 6c after Prev full replace: {new_6c.shape}")

# Sanity check: Prevalence × 6 countries × 14 ages × 3 sexes × 2 metrics × 34 years
prev_cov = new_6c[new_6c['measure_name']=='Prevalence'].groupby(['location_name','sex_name'])['year'].nunique()
log(f"   Prev year-cov per (location,sex):\n{prev_cov.head(10).to_string()}")
assert (prev_cov == 34).all(), f"Some (loc,sex) combos do not have 34 years: {prev_cov[prev_cov != 34]}"
log("   ✅ 6-country Prevalence gap fill passed sanity checks (all combos = 34 years)")


# ============================================================================
# STEP 4 — Audit gbd_total_data.csv (NOT rebuilt; IHME G20 region aggregate)
# ============================================================================
log("")
log("STEP 4  Audit gbd_total_data.csv (read-only; IHME G20 region aggregate preserved)")
old_total = pd.read_csv(TOTAL_CSV, low_memory=False)
log(f"   gbd_total_data    : {old_total.shape}")
log(f"   locations         : {sorted(old_total['location'].unique())}")
log("   NOTE: IHME provides G20 as an official GBD location aggregate (19 member")
log("         states incl. South Africa). Its values are NOT equal to a simple")
log("         sum of 19 country CSVs due to IHME's age/cause model smoothing.")
log("         We therefore DO NOT modify gbd_total_data.csv; it was always ")
log("         anchored on the correct G20 political definition (South Africa ")
log("         the country, not Southern Africa the region).")
new_total = old_total  # preserved as-is; written below only for consistency


# ============================================================================
# STEP 5 — Write outputs (atomic, with backups already in archive/)
# ============================================================================
log("")
log("STEP 5  Writing outputs …")
def atomic_write_csv(df: pd.DataFrame, path: str):
    tmp = path + ".tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)

atomic_write_csv(new_g20, MASTER_G20)
log(f"   wrote {MASTER_G20}  ({new_g20.shape})")

new_g20.to_excel(MASTER_G20X, index=False)
log(f"   wrote {MASTER_G20X}")

atomic_write_csv(new_6c, MASTER_6C)
log(f"   wrote {MASTER_6C}  ({new_6c.shape})")

# gbd_total_data.csv: not modified (IHME official G20 region aggregate preserved)
log(f"   skipped {TOTAL_CSV} (preserved as IHME official G20 region aggregate)")


# ============================================================================
# STEP 6 — QA report: key numerical diffs old vs new
# ============================================================================
log("")
log("STEP 6  QA report")

qa_rows = [
    # G20 master
    ['G20 master n_rows'                   , snap.get('old_n_rows'),      snap.get('new_n_rows')],
    ['G20 master n_locations'              , snap.get('old_n_loc'),       snap.get('new_n_loc')],
    ['G20 master has South Africa'         , snap.get('old_has_SouthAfrica'), snap.get('new_has_SouthAfrica')],
    ['G20 master has Southern Africa'      , snap.get('old_has_SouthernAfrica'), snap.get('new_has_SouthernAfrica')],
    ['SA Incidence ASR 2023 (per 100k)'    , snap.get('old_SA_Inc_ASR_2023'), snap.get('new_SA_Inc_ASR_2023')],
]
# 6-country master
qa_rows.append(['6c master n_rows (all)', len(old_6c), len(new_6c)])
old_prev_yrs = old_6c[old_6c['measure_name']=='Prevalence']['year'].nunique()
new_prev_yrs = new_6c[new_6c['measure_name']=='Prevalence']['year'].nunique()
qa_rows.append(['6c Prev distinct years', old_prev_yrs, new_prev_yrs])
# gbd_total_data
qa_rows.append(['gbd_total_data n_rows', len(old_total), len(new_total)])
# G20 aggregate ASR Incidence 2023
def g20_inc_asr_2023(df: pd.DataFrame) -> float:
    q = df[(df['location']=='G20') & (df['measure']=='Incidence') &
           (df['age']=='Age-standardized') & (df['metric']=='Rate') &
           (df['year']==2023) & (df['sex']=='Both')]
    return float(q['val'].iloc[0]) if len(q) else float('nan')
qa_rows.append(['G20 Inc ASR 2023 (total)', g20_inc_asr_2023(old_total), g20_inc_asr_2023(new_total)])

qa_df = pd.DataFrame(qa_rows, columns=['metric','old','new'])
qa_df['delta'] = qa_df.apply(
    lambda r: (float(r['new'])-float(r['old'])) if (isinstance(r['old'],(int,float)) and isinstance(r['new'],(int,float))) else '',
    axis=1)
qa_csv = f"{QA_DIR}/pipeline_01_QA.csv"
qa_df.to_csv(qa_csv, index=False)
log(f"   wrote QA table → {qa_csv}")
log("")
log("QA summary:")
for line in qa_df.to_string(index=False).split("\n"):
    log("   " + line)

log_path = f"{QA_DIR}/pipeline_01_log.txt"
with open(log_path, 'w', encoding='utf-8') as f:
    f.write("\n".join(LOGLINES))
print(f"\n✅ Pipeline Stage 1 completed. Log → {log_path}")
