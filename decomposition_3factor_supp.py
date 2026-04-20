# -*- coding: utf-8 -*-
"""S9b — Three-factor Das Gupta decomposition on absolute event counts.

This supplements the main-text two-factor decomposition (S9, Fig 3) which
operates on the *rate scale* (crude40+ = Σ sᵢ rᵢ). The three-factor version
below operates on the *count scale* (N = Σ pᵢ rᵢ) and partitions the change
in absolute event counts from 1990 to 2023 into:

    1.  Population-size effect (40+ total population growth)
    2.  Population-ageing effect (age-share redistribution WITHIN 40+)
    3.  Epidemiological rate effect (age-specific rate change)

Method — two nested symmetric Das Gupta splits (Das Gupta 1993 §4.2;
applied to GBD by He et al. 2024):

    N = P × Q,     where  P = Σ pᵢ,  Q = Σ sᵢ rᵢ = crude40+
    ΔN = ΔP·Q̄ + P̄·ΔQ                                    (outer split)
    ΔQ = Σ ½(r₁+r₂)(s₂−s₁) + Σ ½(s₁+s₂)(r₂−r₁)          (inner split)

therefore

    Pop_growth_effect = (P₂−P₁) · ½(Q₁+Q₂)
    Aging_effect      = ½(P₁+P₂) · Σ ½(r₁+r₂)(s₂−s₁)
    Rate_effect       = ½(P₁+P₂) · Σ ½(s₁+s₂)(r₂−r₁)

Identity: Pop + Aging + Rate ≡ ΔN — verified to |residual|/|ΔN| < 1e-10 for
every country × measure cell.

Consistency with the main-text two-factor decomposition (S9, Fig 3):
Aging_effect and Rate_effect, when divided by P̄ and multiplied by 1e5,
recover the aging and rate terms of the two-factor decomposition in rate
units; this cross-check is printed at the end and saved in the
`aging_pct_rate_scale` column so that reviewers can verify numerical
consistency between S9 and S9b.
"""
from __future__ import annotations
import warnings; warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path("/Users/jinboru/Documents/pyplots/3. GBD/投稿最终版")
RATE_CSV = ROOT / "01_GBD原始数据/6countries_all_measures_available.csv"
WPP_F = Path("/tmp/PPgp-wpp2024-2da7768/data-raw/popF.txt")
WPP_M = Path("/tmp/PPgp-wpp2024-2da7768/data-raw/popM.txt")
S9_OUT  = ROOT / "13_正文图表_v2/补充材料/S9_Decomposition_6countries.csv"
S9B_OUT = ROOT / "13_正文图表_v2/补充材料/S9b_Decomposition_3factor_6countries.csv"

COUNTRY_CODE = {'China': 156, 'United States of America': 840, 'Japan': 392,
                'United Kingdom': 826, 'India': 356, 'Brazil': 76}
COUNTRY_SHORT = {'China': 'China', 'United States of America': 'USA',
                 'Japan': 'Japan', 'United Kingdom': 'UK',
                 'India': 'India', 'Brazil': 'Brazil'}
AGE_GROUPS = [(40, 44, '40-44 years'), (45, 49, '45-49 years'),
              (50, 54, '50-54 years'), (55, 59, '55-59 years'),
              (60, 64, '60-64 years'), (65, 69, '65-69 years'),
              (70, 74, '70-74 years'), (75, 79, '75-79 years'),
              (80, 84, '80-84 years'), (85, 89, '85-89 years'),
              (90, 94, '90-94 years'), (95, 100, '95+ years')]
AGE_ORDER = [g[2] for g in AGE_GROUPS]
MEASURE_MAP = {'Incidence': 'Incidence', 'Prevalence': 'Prevalence',
               'Deaths': 'Deaths',
               'DALYs (Disability-Adjusted Life Years)': 'DALYs',
               'YLDs (Years Lived with Disability)': 'YLDs',
               'YLLs (Years of Life Lost)': 'YLLs'}


def load_pop_by_ctry_yr():
    wppF = pd.read_csv(WPP_F, sep='\t')
    wppM = pd.read_csv(WPP_M, sep='\t')

    def wpp(code, year):
        f = wppF[wppF['country_code'] == code][['age', str(year)]].rename(
            columns={str(year): 'pop_f'})
        m = wppM[wppM['country_code'] == code][['age', str(year)]].rename(
            columns={str(year): 'pop_m'})
        x = f.merge(m, on='age')
        x['pop'] = x['pop_f'] + x['pop_m']          # thousands (both sex)
        out = {}
        for lo, hi, lbl in AGE_GROUPS:
            mask = (x['age'] >= 95) if lo == 95 else (
                (x['age'] >= lo) & (x['age'] <= hi))
            out[lbl] = x.loc[mask, 'pop'].sum() * 1_000   # → persons
        return out

    pop = {}
    for loc, code in COUNTRY_CODE.items():
        for yr in (1990, 2023):
            pop[(loc, yr)] = wpp(code, yr)
    return pop


def decompose_three_factor(df_rates: pd.DataFrame, loc: str,
                           measure_name: str, pop_by: dict):
    sub = df_rates[(df_rates['measure_name'] == measure_name)
                   & (df_rates['location_name'] == loc)
                   & (df_rates['metric_name'] == 'Rate')
                   & (df_rates['sex_name'] == 'Both')]
    t1 = sub[sub['year'] == 1990].set_index('age_name')['val']
    t2 = sub[sub['year'] == 2023].set_index('age_name')['val']
    pop_t1_d = pop_by[(loc, 1990)]
    pop_t2_d = pop_by[(loc, 2023)]
    ages = [a for a in AGE_ORDER
            if a in t1.index and a in t2.index
            and a in pop_t1_d and a in pop_t2_d]
    if len(ages) < 8:
        return None

    r1 = np.array([t1[a] for a in ages]) / 1e5       # rate per person
    r2 = np.array([t2[a] for a in ages]) / 1e5
    p1 = np.array([pop_t1_d[a] for a in ages])        # persons
    p2 = np.array([pop_t2_d[a] for a in ages])
    P1, P2 = p1.sum(), p2.sum()
    s1, s2 = p1 / P1, p2 / P2
    Q1 = np.sum(s1 * r1)                              # crude40+ per person
    Q2 = np.sum(s2 * r2)

    N1 = P1 * Q1                                      # event count
    N2 = P2 * Q2
    delta_N = N2 - N1

    # outer split ΔN = ΔP·Q̄ + P̄·ΔQ
    Q_bar = 0.5 * (Q1 + Q2)
    P_bar = 0.5 * (P1 + P2)
    pop_growth_effect = (P2 - P1) * Q_bar

    # inner split of ΔQ
    r_avg = 0.5 * (r1 + r2)
    s_avg = 0.5 * (s1 + s2)
    dQ_aging = np.sum(r_avg * (s2 - s1))              # rate-scale aging
    dQ_rate  = np.sum(s_avg * (r2 - r1))              # rate-scale rate
    aging_effect = P_bar * dQ_aging
    rate_effect  = P_bar * dQ_rate

    resid = pop_growth_effect + aging_effect + rate_effect - delta_N

    return {
        'N_1990': N1, 'N_2023': N2,
        'delta_N': delta_N,
        'pop_growth_effect': pop_growth_effect,
        'aging_effect_abs':  aging_effect,
        'rate_effect_abs':   rate_effect,
        'pop_growth_pct': pop_growth_effect / delta_N * 100
            if abs(delta_N) > 1e-9 else 0.0,
        'aging_pct_abs':  aging_effect / delta_N * 100
            if abs(delta_N) > 1e-9 else 0.0,
        'rate_pct_abs':   rate_effect  / delta_N * 100
            if abs(delta_N) > 1e-9 else 0.0,
        'identity_residual_abs': resid,
        'P40plus_1990': P1, 'P40plus_2023': P2,
        'crude40_1990_per100k': Q1 * 1e5,
        'crude40_2023_per100k': Q2 * 1e5,
        # rate-scale cross-checks (should match S9 columns)
        'aging_rate_scale_per100k':  dQ_aging * 1e5,
        'rate_rate_scale_per100k':   dQ_rate  * 1e5,
    }


def main():
    print("Loading UN WPP 2024 populations ...")
    pop_by = load_pop_by_ctry_yr()

    print("Loading GBD age-specific rates ...")
    df = pd.read_csv(RATE_CSV, low_memory=False)

    rows = []
    for meas_full, meas_short in MEASURE_MAP.items():
        for loc, loc_short in COUNTRY_SHORT.items():
            r = decompose_three_factor(df, loc, meas_full, pop_by)
            if r is None:
                continue
            r['measure'] = meas_short
            r['country'] = loc_short
            rows.append(r)

    res = pd.DataFrame(rows)
    cols = ['measure', 'country',
            'P40plus_1990', 'P40plus_2023',
            'crude40_1990_per100k', 'crude40_2023_per100k',
            'N_1990', 'N_2023', 'delta_N',
            'pop_growth_effect', 'aging_effect_abs', 'rate_effect_abs',
            'pop_growth_pct', 'aging_pct_abs', 'rate_pct_abs',
            'identity_residual_abs',
            'aging_rate_scale_per100k', 'rate_rate_scale_per100k']
    res = res[cols]
    res.to_csv(S9B_OUT, index=False)

    max_resid_rel = (res['identity_residual_abs'].abs()
                     / res['delta_N'].abs().replace(0, np.nan)).max()
    print(f"\n  → Saved {S9B_OUT.name}")
    print(f"  → max |identity residual| / |ΔN| = {max_resid_rel:.2e} "
          f"(expect < 1e-10)")

    # Cross-check with S9 (rate-scale two-factor)
    if S9_OUT.exists():
        s9 = pd.read_csv(S9_OUT)
        merged = res.merge(s9, on=['measure', 'country'], suffixes=('', '_s9'))
        diff_a = (merged['aging_rate_scale_per100k']
                  - merged['aging_effect']).abs().max()
        diff_r = (merged['rate_rate_scale_per100k']
                  - merged['rate_effect']).abs().max()
        print(f"  → S9b rate-scale vs S9 cross-check:  "
              f"max |Δaging| = {diff_a:.2e};  max |Δrate| = {diff_r:.2e}")

    print("\nPer-country-measure summary (percent of Δ absolute count):")
    with pd.option_context('display.float_format', '{:+7.1f}'.format,
                           'display.max_rows', 40):
        print(res[['country', 'measure', 'pop_growth_pct',
                   'aging_pct_abs', 'rate_pct_abs']].to_string(index=False))


if __name__ == '__main__':
    main()
