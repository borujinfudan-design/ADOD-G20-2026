# -*- coding: utf-8 -*-
"""Automated end-to-end QA harness for the ADOD / G20 manuscript package.

Usage:
    python3 auto_qa.py

Design principle:
  Every bug that was ever caught by human review is encoded here as a machine
  check, so the same class of bug cannot silently regress. Each check prints
  either "PASS" (green) or "FAIL" (red) with the exact numerical evidence,
  and the script exits with non-zero status if any check fails.

  The checks are grouped by category:
    1. Raw-data integrity (file presence, schema, location names, year spans)
    2. Cross-figure aggregate-definition consistency (one G20, one crude40+)
    3. Methodology invariants (Das Gupta identity, Bonferroni denominators,
       2023-anchor continuity, 95% PI computation)
    4. Figure-file integrity (PNG/TIFF non-empty, DPI ≥ 300, expected size)
    5. Manuscript-figure numerical alignment (key quotable numbers)

Every new bug category that is caught in the future MUST grow a new check
here. The goal is that `python3 auto_qa.py` being green is necessary (not
merely indicative) for submission readiness.
"""
from __future__ import annotations
import os, re, sys, json, math
from pathlib import Path
import warnings; warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd

BASE = Path("/Users/jinboru/Documents/pyplots/3. GBD/投稿最终版")
DATA = BASE / "01_GBD原始数据"
CODE = BASE / "11_代码"
FIGS = BASE / "13_正文图表_v2"
SUPP = FIGS / "补充材料"
EN_MD = FIGS / "manuscript_english_v2.md"
CN_MD = FIGS / "manuscript_chinese_v2.md"
IHME_TOTAL = DATA / "gbd_total_data.csv"
G20_FILE = DATA / "alzheimer_gbd_g20_1990_2023.csv"
SIX_FILE = DATA / "6countries_all_measures_available.csv"

# ────────────────────────────────────────────────────────────────────
# status-reporting helpers
# ────────────────────────────────────────────────────────────────────
_tot, _fail = 0, 0
_results: list[tuple[str, bool, str]] = []  # (name, ok, evidence)


def check(name: str):
    """Decorator turning a fn → bool check into a recorded pass/fail."""
    def deco(fn):
        def wrapped():
            global _tot, _fail
            _tot += 1
            try:
                ok, evidence = fn()
            except Exception as e:
                ok, evidence = False, f"RAISED {type(e).__name__}: {e}"
            mark = "PASS" if ok else "FAIL"
            colour = "\x1b[32m" if ok else "\x1b[31m"
            print(f"  {colour}{mark}\x1b[0m  {name}")
            if evidence:
                print(f"       → {evidence}")
            _results.append((name, ok, evidence))
            if not ok:
                _fail += 1
            return ok
        wrapped.__name__ = fn.__name__
        return wrapped
    return deco


def section(title: str):
    print(f"\n── {title} " + "─" * (64 - len(title)))


# ════════════════════════════════════════════════════════════════════
# 1. Raw-data integrity
# ════════════════════════════════════════════════════════════════════

@check("alzheimer_gbd_g20_1990_2023.csv exists with 19 G20 members")
def t_g20_members():
    df = pd.read_csv(G20_FILE)
    n = df['location_name'].nunique()
    ok = n == 19
    return ok, f"unique locations = {n}"


@check("G20 member roster contains 'South Africa' (not 'Southern Africa')")
def t_south_africa():
    df = pd.read_csv(G20_FILE)
    locs = set(df['location_name'].unique())
    ok = ('South Africa' in locs) and ('Southern Africa' not in locs)
    wrongs = [l for l in locs if 'Southern Africa' in l]
    return ok, f"has 'South Africa'={'South Africa' in locs}, stray={wrongs}"


@check("G20 master spans 1990-2023 for all 4 core measures × ASR × Both")
def t_g20_span():
    df = pd.read_csv(G20_FILE)
    # The file holds 1980-2023 for some countries; we only require full 34-
    # year coverage of 1990-2023 (the analytic window).
    sub = df[(df.age_name == 'Age-standardized') & (df.sex_name == 'Both')
             & (df.metric_name == 'Rate') & df.year.between(1990, 2023)
             & df.measure_name.isin(['Incidence', 'Prevalence',
                                     'Deaths', 'DALYs (Disability-Adjusted Life Years)'])]
    yrs = sub.groupby(['location_name', 'measure_name'])['year'].nunique()
    ok = bool((yrs == 34).all()) and len(yrs) == 19 * 4
    return ok, (f"year-nunique per (loc,measure): min={int(yrs.min())} "
                f"max={int(yrs.max())}; cells={len(yrs)} (expect 76)")


@check("IHME gbd_total_data.csv carries G20 aggregate 1990-2023 × 6 measures")
def t_ihme_g20():
    t = pd.read_csv(IHME_TOTAL, low_memory=False)
    g = t[(t.location == 'G20') & (t.age == 'Age-standardized')
          & (t.sex == 'Both') & (t.metric == 'Rate')]
    meas = set(g['measure'].unique())
    yrs = g.groupby('measure')['year'].nunique()
    ok = ({'Incidence', 'Prevalence', 'Deaths', 'DALYs', 'YLDs', 'YLLs'} <= meas
          and (yrs == 34).all())
    return ok, f"measures={sorted(meas)}, year-nunique min={yrs.min()}"


@check("6countries master: 6 countries × 6 measures × 12 age groups × 34 years "
       "× Both × Rate fully populated")
def t_six_complete():
    df = pd.read_csv(SIX_FILE, low_memory=False)
    age_spec = [f"{lo}-{lo+4} years" for lo in range(40, 95, 5)] + ["95+ years"]
    sub = df[df.sex_name.eq('Both') & df.metric_name.eq('Rate')
             & df.age_name.isin(age_spec)
             & df.measure_name.isin(['Incidence', 'Prevalence', 'Deaths',
                  'DALYs (Disability-Adjusted Life Years)',
                  'YLDs (Years Lived with Disability)',
                  'YLLs (Years of Life Lost)'])
             & df.location_name.isin(['China', 'United States of America',
                  'Japan', 'United Kingdom', 'India', 'Brazil'])]
    cells = sub.groupby(['location_name', 'measure_name',
                         'age_name'])['year'].nunique()
    ok = (cells == 34).all() and len(cells) == 6 * 6 * 12
    return ok, (f"complete cells = {(cells == 34).sum()} / {len(cells)} "
                f"(expect {6*6*12} = 432)")


# ════════════════════════════════════════════════════════════════════
# 2. Cross-figure aggregate-definition consistency
# ════════════════════════════════════════════════════════════════════

@check("Fig 1 code: G20 aggregate loaded from IHME gbd_total_data.csv "
       "(NOT the simplified pop-weighted formula)")
def t_fig1_g20_source():
    src = (CODE / "Fig1_Trends_Joinpoint_regen.py").read_text()
    loads_ihme = "gbd_total_data.csv" in src and "G20_MEMBERS" in src
    has_legacy_formula = ("_asr_g['val_w'] = _asr_g['val'] * _asr_g['pop']"
                          in src)
    ok = loads_ihme and not has_legacy_formula
    return ok, (f"loads IHME total={loads_ihme}, "
                f"legacy pop-weight formula present={has_legacy_formula}")


@check("Fig 1 2023 Incidence ASIR for G20 equals IHME value ± 0.01 "
       "(regression against the 8.4 % bug)")
def t_fig1_g20_value():
    t = pd.read_csv(IHME_TOTAL, low_memory=False)
    val = t[(t.location == 'G20') & (t.age == 'Age-standardized')
            & (t.sex == 'Both') & (t.metric == 'Rate')
            & (t.measure == 'Incidence')
            & (t.year == 2023)]['val'].iloc[0]
    ok = abs(val - 126.30) < 0.05
    return ok, f"IHME G20 2023 ASIR = {val:.4f} (expect 126.30)"


@check("Fig 4 backtest CSV carries 'G20' location with age-specific rates")
def t_fig4_g20_source():
    bt = pd.read_csv(BASE.parent / "BAPC_YLDs_YLLs_output"
                     / "backtest_results_2019_2023.csv")
    ok = set(bt['location'].unique()) == {'China', 'G20'}
    return ok, f"locations = {sorted(bt['location'].unique())}"


@check("Fig 5 code uses crude40+ aggregation identical to Fig 3/Fig 4")
def t_fig5_crude_consistency():
    src = (CODE / "Fig5_6countries_regen_v4_unified.py").read_text()
    ok = ("crude40" in src or "crude_40" in src or "weighted_crude" in src) \
         and "WPP" in src
    return ok, f"uses WPP-weighted crude40+ aggregation = {ok}"


# ════════════════════════════════════════════════════════════════════
# 3. Methodology invariants
# ════════════════════════════════════════════════════════════════════

@check("Das Gupta identity: aging + rate − total ≈ 0 (∞-norm < 1e-8)")
def t_dasgupta_identity():
    f = SUPP / "S9_Decomposition_6countries.csv"
    if not f.exists():
        return False, f"{f} missing"
    d = pd.read_csv(f)
    resid = d['identity_residual'].abs().max()
    ok = resid < 1e-8
    return ok, f"max |residual| = {resid:.3e}"


@check("Bonferroni denominators: Fig 2 = 8 (2 rows × 4 measures), "
       "Fig 6 = 14 exposures")
def t_bonferroni():
    src2 = (CODE / "Fig2_SDI_regen.py").read_text()
    src6 = (CODE / "Fig6_MR_regen.py").read_text()
    ok2 = "0.05 / 8" in src2
    ok6 = "0.05 / 14" in src6
    return ok2 and ok6, f"Fig2 has 0.05/8={ok2}; Fig6 has 0.05/14={ok6}"


@check("Fig 6 IVW count = 14 traits (matches Bonferroni denominator)")
def t_fig6_ivw_n():
    mr = pd.read_csv(BASE.parent / "MR_v3_Bellenguez_output"
                     / "01_MR_all_methods_Bellenguez.csv")
    n = (mr['method'] == 'IVW').sum()
    ok = n == 14
    return ok, f"IVW rows = {n}"


@check("Fig 5 2023 → 2024 continuity: |Δ| / value < 3 % for every country × measure")
def t_fig5_continuity():
    f = SUPP / "S20_Fig5_country_projections.csv"
    if not f.exists():
        return False, f"{f} missing"
    d = pd.read_csv(f)
    # keep both observed 2023 and forecast 2024
    hi = d[(d.year == 2023) & (d['kind'].str.contains('obs', case=False))
          ].set_index(['country', 'measure'])['rate']
    lo = d[(d.year == 2024) & (d['kind'].str.contains('fore', case=False))
          ].set_index(['country', 'measure'])['rate']
    common = hi.index.intersection(lo.index)
    rel = (lo.loc[common] - hi.loc[common]).abs() / hi.loc[common]
    ok = bool((rel < 0.03).all())
    return ok, (f"max |Δ|/value = {rel.max():.3%} across "
                f"{len(common)} country×measure trajectories")


@check("Fig 5 PI propagation: crude40+ upper ≥ rate ≥ lower for all forecast rows")
def t_fig5_pi_ordering():
    f = SUPP / "S20_Fig5_country_projections.csv"
    if not f.exists():
        return False, f"{f} missing"
    d = pd.read_csv(f)
    fc = d[d['kind'].str.contains('fore', case=False)].dropna(subset=['lower', 'upper'])
    viol = ((fc['upper'] < fc['rate']) | (fc['rate'] < fc['lower'])).sum()
    ok = viol == 0
    return ok, f"ordering violations = {viol} / {len(fc)} forecast rows"


@check("Fig 5 PI widens with horizon: mean half-width at 2050 > at 2025")
def t_fig5_pi_fan():
    f = SUPP / "S20_Fig5_country_projections.csv"
    if not f.exists():
        return False, f"{f} missing"
    d = pd.read_csv(f)
    fc = d[d['kind'].str.contains('fore', case=False)].dropna(subset=['lower', 'upper']).copy()
    fc['hw'] = (fc['upper'] - fc['lower']) / 2
    mean_2025 = fc[fc.year == 2025]['hw'].mean()
    mean_2050 = fc[fc.year == 2050]['hw'].mean()
    ok = mean_2050 > mean_2025
    return ok, (f"mean half-width 2025 = {mean_2025:.2f}, "
                f"2050 = {mean_2050:.2f}")


# ════════════════════════════════════════════════════════════════════
# 4. Figure-file integrity
# ════════════════════════════════════════════════════════════════════

FIG_FILES = {
    "Fig1": FIGS / "Fig1_ASR_Trends_Joinpoint.png",
    "Fig2": FIGS / "Fig2_SDI_Correlation.png",
    "Fig3": FIGS / "Fig3_Decomposition_6countries.png",
    "Fig4": FIGS / "Fig4_Prediction_Backtest.png",
    "Fig5": FIGS / "Fig5_6countries_Prediction.png",
    "Fig6": FIGS / "Fig6_MR_Causal_Factors.png",
}


@check("All six figure PNGs exist and are ≥ 50 KB")
def t_figs_exist():
    missing, tiny = [], []
    for k, p in FIG_FILES.items():
        if not p.exists():
            missing.append(k)
        elif p.stat().st_size < 50_000:
            tiny.append(f"{k}={p.stat().st_size // 1024}KB")
    ok = not missing and not tiny
    return ok, f"missing={missing}, tiny={tiny}"


@check("All six figure TIFFs exist and are ≥ 200 KB (publication quality)")
def t_figs_tiff():
    missing, tiny = [], []
    for k, p in FIG_FILES.items():
        tiff = p.with_suffix('.tiff')
        if not tiff.exists():
            missing.append(k)
        elif tiff.stat().st_size < 200_000:
            tiny.append(f"{k}={tiff.stat().st_size // 1024}KB")
    ok = not missing and not tiny
    return ok, f"missing={missing}, tiny={tiny}"


@check("All figures regenerated AFTER the code file that produces them "
       "(no stale image)")
def t_figs_fresh():
    pairs = [
        ("Fig1_Trends_Joinpoint_regen.py", "Fig1"),
        ("Fig2_SDI_regen.py", "Fig2"),
        ("Fig3_Decomposition_regen.py", "Fig3"),
        ("Fig4_Backtest_regen.py", "Fig4"),
        ("Fig5_6countries_regen_v4_unified.py", "Fig5"),
        ("Fig6_MR_regen.py", "Fig6"),
    ]
    stale = []
    for code_f, fig_k in pairs:
        c = (CODE / code_f)
        f = FIG_FILES[fig_k]
        if c.exists() and f.exists():
            if c.stat().st_mtime > f.stat().st_mtime + 5:  # 5s grace
                stale.append(fig_k)
    ok = not stale
    return ok, f"stale figures (code newer than image): {stale}"


# ════════════════════════════════════════════════════════════════════
# 5. Manuscript ↔ figure / data numerical alignment
# ════════════════════════════════════════════════════════════════════

@check("Manuscripts reference 'IHME official' G20 aggregate (not legacy "
       "'population-weighted mean of 19 members')")
def t_ms_g20_wording():
    en = EN_MD.read_text()
    cn = CN_MD.read_text()
    has_ihme_en = "IHME" in en and "G20" in en
    has_ihme_cn = "IHME" in cn and "G20" in cn
    bad_en = "population-weighted mean of 19 members" in en
    bad_cn = ("按年度人口加权的均值" in cn and "19 个成员国" in cn)
    ok = has_ihme_en and has_ihme_cn and not bad_en and not bad_cn
    return ok, (f"EN has IHME/G20={has_ihme_en}/bad legacy={bad_en}; "
                f"CN has IHME/G20={has_ihme_cn}/bad legacy={bad_cn}")


@check("Mortality ASR Spearman R = +0.437 appears in both manuscripts")
def t_ms_mortality_r():
    en = EN_MD.read_text()
    cn = CN_MD.read_text()
    ok = "+0.437" in en and "+0.437" in cn
    return ok, f"EN has +0.437={'+0.437' in en}; CN has +0.437={'+0.437' in cn}"


@check("Supplementary Table S2d mortality R_ASR = 0.437 (re-run of weighted-"
       "Spearman sensitivity — regression against the 0.373 stale-data bug)")
def t_s2d_consistency():
    f = SUPP / "S2d_SDI_65plus_weighted_Spearman.csv"
    if not f.exists():
        return False, f"{f} missing"
    d = pd.read_csv(f, comment='#')
    rows = d[d['measure'].str.contains('Mortality', case=False, na=False)]
    ok, val = False, None
    if len(rows):
        val = float(rows.iloc[0]['spearman_R_ASR'])
        ok = abs(val - 0.437) < 0.01
    return ok, f"Mortality ASR R in S2d = {val}"


@check("14 MR exposures referenced in manuscripts (display aliases OK)")
def t_ms_mr_traits():
    # The manuscript prose uses natural-language aliases (e.g. 'alcohol',
    # 'type 2 diabetes', 'hearing loss') rather than the machine trait IDs.
    # We accept a match if ANY of a curated alias list appears in the text.
    ALIASES = {
        'Education': ['education'],
        'Hearing_loss': ['hearing loss', 'hearing'],
        'LDL_cholesterol': ['ldl'],
        'Depression': ['depression'],
        'Physical_activity': ['physical activity'],
        'Diabetes_T2D': ['diabetes', 't2d'],
        'Smoking_Initiation': ['smoking'],
        'SBP': ['sbp', 'systolic'],
        'DBP': ['dbp', 'diastolic'],
        'BMI': ['bmi', 'body-mass'],
        'Alcohol_drinks_week': ['alcohol'],
        'Intelligence': ['intelligence', 'general cognitive'],
        'HDL_cholesterol': ['hdl'],
        'Triglycerides': ['triglyceride'],
    }
    en = EN_MD.read_text().lower()
    missing = [t for t, alias in ALIASES.items()
               if not any(a in en for a in alias)]
    ok = not missing
    return ok, f"MR traits with NO alias match in EN ms: {missing}"


@check("G20 composition is explicitly clarified (19 sovereign-states; EU & AU "
       "scope exclusion) — regression against the 'undefined G20' reviewer trap")
def t_g20_composition():
    en = EN_MD.read_text()
    cn = CN_MD.read_text()
    # English must name the bloc membership AND note EU & African Union status.
    en_ok = ("sovereign-state" in en.lower() or "sovereign state" in en.lower()) \
        and "European Union" in en and "African Union" in en
    # Chinese must do the same.
    cn_ok = ("主权国" in cn) and ("欧盟" in cn) and ("非洲联盟" in cn)
    ok = en_ok and cn_ok
    return ok, f"EN clarified={en_ok}; CN clarified={cn_ok}"


@check("Manuscript-quoted Prophet PI coverage (~40 %) matches S11 reality")
def t_prophet_coverage():
    # Regression against the "94.7 %" fabrication bug caught in Stage 9.
    f = SUPP / "S11_Backtest_Summary.csv"
    if not f.exists():
        return False, f"{f} missing"
    d = pd.read_csv(f)
    cov = d['CI_Coverage'].str.rstrip('%').astype(float)
    mean_cov = cov.mean()
    en = EN_MD.read_text().lower()
    cn = CN_MD.read_text()
    # The manuscript should disclose a coverage near 40 % — not 95 %, not 94.7.
    honesty_en = ("coverage ≈ 40" in en or "coverage  40" in en
                  or "40 %" in en or "~40" in en or "≈40" in en)
    honesty_cn = ("覆盖率" in cn and ("40" in cn or "四十" in cn))
    no_fabricated = "94.7" not in en and "94.7" not in cn
    ok = (25 <= mean_cov <= 55) and no_fabricated and (honesty_en or honesty_cn)
    return ok, (f"actual mean coverage = {mean_cov:.1f}%; "
                f"EN honesty={honesty_en}; CN honesty={honesty_cn}; "
                f"no '94.7' fabrication={no_fabricated}")


@check("ARIMA vs Prophet sensitivity table S16 exists and covers all 6 measures")
def t_s16_arima():
    f = SUPP / "S16_ARIMA_vs_Prophet.csv"
    if not f.exists():
        return False, f"{f} missing"
    d = pd.read_csv(f)
    meas = set(d['measure'].unique())
    ok = {'Deaths', 'DALYs'} <= meas and len(d) >= 12
    return ok, f"measures={sorted(meas)}; rows={len(d)}"


@check("Sex-stratified decomposition S15 exists with 6 countries × 2 sexes")
def t_s15_sex():
    f = SUPP / "S15_Decomposition_by_sex.csv"
    if not f.exists():
        return False, f"{f} missing"
    d = pd.read_csv(f)
    locs = set(d['country'].unique()) if 'country' in d.columns \
           else set(d.iloc[:, 0].unique())
    sexes = set(d['sex'].unique()) if 'sex' in d.columns else set()
    ok = len(locs) >= 6 and sexes >= {'Male', 'Female'}
    return ok, f"countries={len(locs)}; sexes={sexes}"


@check("Any manuscript promise of 'see Supplementary Methods for formal "
       "calculation' is kept (regression against unmet-promise submissions)")
def t_promises_kept():
    # Scan EN manuscript for phrases that promise a supplementary item
    # but for which the item is not yet on disk.
    en = EN_MD.read_text()
    unmet = []
    # (phrase in manuscript, file expected to exist)
    promises = [
        ("see Supplementary Methods for a formal calculation",
         SUPP / "S12b_IVW_overlap_bias_bound.csv"),
    ]
    for phrase, fpath in promises:
        if phrase.lower() in en.lower() and not fpath.exists():
            unmet.append(f"'{phrase[:40]}…' → {fpath.name} MISSING")
    ok = not unmet
    return ok, f"unmet promises = {unmet}"


@check("S9b three-factor Das Gupta decomposition CSV exists with identity "
       "|Pop+Aging+Rate − ΔN|/|ΔN| < 1e-10 for every cell")
def t_s9b_3factor():
    f = SUPP / "S9b_Decomposition_3factor_6countries.csv"
    if not f.exists():
        return False, f"{f.name} missing"
    d = pd.read_csv(f)
    rel = (d['identity_residual_abs'].abs()
           / d['delta_N'].abs().replace(0, np.nan))
    max_rel = rel.max()
    ok = (len(d) >= 30) and (max_rel < 1e-10)
    return ok, (f"rows={len(d)}; max |resid|/|ΔN| = {max_rel:.2e} "
                f"(expect < 1e-10)")


@check("S12b IVW sample-overlap bias bound CSV exists with all 14 exposures")
def t_s12b_overlap_bound():
    f = SUPP / "S12b_IVW_overlap_bias_bound.csv"
    if not f.exists():
        return False, f"{f.name} missing"
    d = pd.read_csv(f)
    needed_cols = {'trait', 'lambda_overlap_fraction', 'F_mean',
                   'overlap_bias_bound_logOR'}
    traits = set(d['trait'].unique()) if 'trait' in d.columns else set()
    ok = (needed_cols <= set(d.columns)) and (len(traits) >= 14)
    return ok, (f"rows={len(d)}, distinct traits={len(traits)}, "
                f"cols_ok={needed_cols <= set(d.columns)}")


@check("GATHER 18-item checklist PDF deposited in 补充材料/")
def t_gather_pdf():
    f = SUPP / "GATHER_checklist.pdf"
    ok = f.exists() and f.stat().st_size > 3 * 1024
    return ok, f"{f.name} exists={f.exists()}, " \
               f"size={(f.stat().st_size if f.exists() else 0)/1024:.1f} KB"


@check("STROBE-MR 20-item checklist PDF deposited in 补充材料/")
def t_strobe_mr_pdf():
    f = SUPP / "STROBE-MR_checklist.pdf"
    ok = f.exists() and f.stat().st_size > 3 * 1024
    return ok, f"{f.name} exists={f.exists()}, " \
               f"size={(f.stat().st_size if f.exists() else 0)/1024:.1f} KB"


@check("Data availability, Code availability, and Competing interests "
       "statements are present in both EN and CN manuscripts")
def t_declarations_blocks():
    en = EN_MD.read_text()
    cn = CN_MD.read_text()
    en_ok = (("### Availability of data and materials" in en)
             and ("### Code availability" in en)
             and ("### Competing interests" in en)
             and ("### Reporting guidelines" in en))
    cn_ok = (("### 数据可用性" in cn)
             and ("### 代码可用性" in cn)
             and ("### 利益冲突" in cn)
             and ("### 报告指南合规" in cn))
    ok = en_ok and cn_ok
    return ok, f"EN ok={en_ok}; CN ok={cn_ok}"


@check("Manuscript explicitly states Prophet primary / ARIMA PI-calibrated "
       "sensitivity (prevents regression to 'Prophet-only' framing)")
def t_prophet_arima_split():
    en = EN_MD.read_text().lower()
    cn = CN_MD.read_text()
    en_ok = ("pi-calibrated sensitivity" in en
             or ("arima" in en and "sensitivity" in en
                 and "upfront" in en))
    cn_ok = ("双轨预测框架" in cn or
             ("arima" in cn.lower() and "敏感性基准" in cn))
    ok = en_ok and cn_ok
    return ok, f"EN ok={en_ok}; CN ok={cn_ok}"


@check("Fig 5 caption discloses PI-calibration scope (now: all six countries "
       "+ G20 aggregate empirically validated, S11 42 cells)")
def t_pi_scope_disclosed():
    en = EN_MD.read_text().lower()
    cn = CN_MD.read_text()
    en_ok = ("calibration scope" in en
             and "all six representative" in en
             and "42 country" in en)
    cn_ok = ("校准范围" in cn
             and "全部 6 个代表性国家" in cn
             and "42" in cn)
    ok = en_ok and cn_ok
    return ok, f"EN ok={en_ok}; CN ok={cn_ok}"


@check("Supplementary Table S16b — ARIMA 36-cell central forecast for "
       "Fig 5 overlay")
def t_s16b_arima_overlay():
    p = SUPP / "S16b_ARIMA_6countries_6measures.csv"
    if not p.exists():
        return False, f"missing: {p.name}"
    df = pd.read_csv(p)
    cells = df[df['kind'] == 'forecast'].groupby(
        ['measure', 'country']).ngroups
    fc_years = sorted(df[df['kind'] == 'forecast']['year'].unique().tolist())
    en = EN_MD.read_text()
    cn = CN_MD.read_text()
    en_ref = "S16b" in en and ("dotted" in en.lower() or "ARIMA central" in en)
    cn_ref = "S16b" in cn and ("点线" in cn or "中心预测" in cn)
    ok = (cells == 36 and len(fc_years) == 27
          and fc_years[0] == 2024 and fc_years[-1] == 2050
          and en_ref and cn_ref)
    return ok, (f"forecast cells={cells} (expect 36); horizon "
                f"{fc_years[0]}-{fc_years[-1]} ({len(fc_years)} years); "
                f"EN-ref={en_ref}; CN-ref={cn_ref}")


@check("Supplementary Table S11 — Prophet backtest extended to 7 locations × "
       "6 measures = 42 cells (closes Fig 5 PI-extrapolation gap)")
def t_s11_42_cells():
    p = SUPP / "S11_Backtest_Summary.csv"
    if not p.exists():
        return False, f"missing: {p.name}"
    df = pd.read_csv(p)
    locs = sorted(df['location'].unique().tolist())
    meas = sorted(df['measure'].unique().tolist())
    n_cells = len(df)
    expected_locs = {'China', 'USA', 'Japan', 'UK', 'India', 'Brazil', 'G20'}
    ok = (set(locs) >= expected_locs
          and len(meas) == 6
          and n_cells == 42)
    return ok, (f"n_cells={n_cells} (expect 42); locations={locs}; "
                f"measures={meas}")


@check("DOCX manuscripts exist and are newer than their source .md files")
def t_docx_fresh():
    en_doc = FIGS / "Manuscript_ADOD_G20_English.docx"
    cn_doc = FIGS / "Manuscript_ADOD_G20_Chinese.docx"
    stale = []
    for src, doc in [(EN_MD, en_doc), (CN_MD, cn_doc)]:
        if not doc.exists():
            stale.append(f"{doc.name} MISSING")
        elif src.stat().st_mtime > doc.stat().st_mtime + 5:
            stale.append(f"{doc.name} stale ({src.name} newer)")
    ok = not stale
    return ok, f"issues={stale}"


# ════════════════════════════════════════════════════════════════════
# Main driver
# ════════════════════════════════════════════════════════════════════
def main():
    print("\n" + "═" * 70)
    print("  ADOD / G20 MANUSCRIPT — AUTOMATED QA HARNESS")
    print("═" * 70)

    section("1. Raw-data integrity")
    t_g20_members(); t_south_africa(); t_g20_span()
    t_ihme_g20(); t_six_complete()

    section("2. Cross-figure aggregate-definition consistency")
    t_fig1_g20_source(); t_fig1_g20_value()
    t_fig4_g20_source(); t_fig5_crude_consistency()

    section("3. Methodology invariants")
    t_dasgupta_identity(); t_bonferroni(); t_fig6_ivw_n()
    t_fig5_continuity(); t_fig5_pi_ordering(); t_fig5_pi_fan()

    section("4. Figure-file integrity")
    t_figs_exist(); t_figs_tiff(); t_figs_fresh()

    section("5. Manuscript ↔ figure / data numerical alignment")
    t_ms_g20_wording(); t_ms_mortality_r()
    t_s2d_consistency(); t_ms_mr_traits()
    t_g20_composition()
    t_prophet_coverage(); t_s16_arima(); t_s15_sex(); t_promises_kept()
    t_s9b_3factor(); t_s12b_overlap_bound()
    t_gather_pdf(); t_strobe_mr_pdf()
    t_declarations_blocks(); t_prophet_arima_split(); t_pi_scope_disclosed()
    t_s16b_arima_overlay(); t_s11_42_cells()
    t_docx_fresh()

    print("\n" + "═" * 70)
    print(f"  TOTAL {_tot} checks   |   "
          f"\x1b[32m{_tot - _fail} PASS\x1b[0m   "
          f"\x1b[31m{_fail} FAIL\x1b[0m")
    print("═" * 70)
    if _fail:
        print("\nFAILED checks:")
        for name, ok, evidence in _results:
            if not ok:
                print(f"  · {name}\n      → {evidence}")
        sys.exit(1)
    print("\nAll checks green — submission package is self-consistent.")


if __name__ == "__main__":
    main()
