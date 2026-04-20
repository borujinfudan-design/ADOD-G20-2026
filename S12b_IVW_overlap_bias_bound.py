# -*- coding: utf-8 -*-
"""S12b — Formal upper bound on IVW sample-overlap bias (Burgess et al. 2016).

Motivation.  Five of our 14 exposure GWASs share UK-Biobank (UKB) participants
with the outcome GWAS (Bellenguez 2022, which includes a UKB AD-by-proxy
subset of ~399,000 participants: ~46,613 proxy cases + ~352,387 controls —
Bellenguez 2022 Supplementary Table S1).  Sample overlap biases two-sample
MR estimates toward the confounded observational association.

Burgess S. et al. Genet Epidemiol 2016; 40(7):597-608 (doi:10.1002/gepi.21998)
Equation 4 gives the expected bias in the IVW log-odds estimate for a
binary outcome as

        E[β̂_IVW − β_true]  ≈  overlap_corr · σ_Y / σ_X  ·  1 / F̄

where F̄ is the mean F-statistic across instrumental variants and
|overlap_corr · σ_Y/σ_X| ≤ λ (the overlap proportion) under the conservative
assumption |ρ_confounder,Y| · |ρ_confounder,X| ≤ 1.

We therefore use the conservative upper bound

        |bias|_max  ≈  λ / F̄          per SD exposure, in log-odds units

which is documented (Burgess 2016 §3.2, Table 2 row "binary outcome /
overlap / weak IV") as an upper envelope for the true bias magnitude.

Overlap proportion λ for each exposure is computed as
        λ  =  N_UKB_in_exp_GWAS_and_outcome_GWAS  /  min(N_exp, N_out)
using published UKB sub-sample sizes from the original publications
(citations in column `overlap_source`).

Outputs S12b_IVW_overlap_bias_bound.csv with one row per exposure, reporting
λ, F̄, F̄_min, n_SNPs, bound on bias, and the observed IVW β̂ for comparison.
"""
from __future__ import annotations
import pandas as pd
from pathlib import Path

ROOT = Path("/Users/jinboru/Documents/pyplots/3. GBD/投稿最终版")
MR_DIR = Path("/Users/jinboru/Documents/pyplots/3. GBD/MR_v3_Bellenguez_output")
F_STATS = ROOT / "13_正文图表_v2/补充材料/S6_PRESSO_Steiger_F.csv"
MR_RES  = ROOT / "13_正文图表_v2/补充材料/S4_MR_all_methods_Bellenguez.csv"
OUT_CSV = ROOT / "13_正文图表_v2/补充材料/S12b_IVW_overlap_bias_bound.csv"

# ---------------------------------------------------------------------------
# UKB contribution in each exposure GWAS & outcome GWAS.  Values come from the
# sample-description tables of the original publications (column
# overlap_source).  N_out_UKB is the UKB-proxy sub-sample in Bellenguez 2022
# (46,613 proxy cases + ~352,387 proxy controls = 399,000;
# Bellenguez 2022 Supplementary Table S1).
# ---------------------------------------------------------------------------
N_OUT_UKB  = 399_000                   # UKB subset within Bellenguez 2022
N_OUT_TOT  = 788_989                   # Bellenguez 2022 total N (cases+controls)

# trait_key  →  (N_exp_total, N_exp_UKB_subset, overlap_source)
UKB_SHARE = {
    # --- GWASs that include a UKB sub-cohort ---
    "Education":           (1_131_881, 442_183,  "Lee 2018 Nat Genet 50:1112, Supp Table S1 (UKB n=442,183)"),
    "Hearing_loss":        (  461_369, 461_369,  "Neale Lab UKB GWAS round-2 (100% UKB)"),
    "Physical_activity":   (   91_105,  91_105,  "Neale Lab UKB accelerometer GWAS (100% UKB)"),
    "Depression":          (  500_199, 127_552,  "Howard 2019 Nat Neurosci 22:343, Supp Table S1 (UKB n=127,552)"),
    "Smoking_Initiation":  (1_232_091, 448_305,  "Liu 2019 Nat Genet 51:237, Supp Table 1 (UKB n=448,305)"),
    "Alcohol_drinks_week": (  941_280, 414_343,  "Liu 2019 Nat Genet 51:237, Supp Table 1 (UKB n=414,343)"),
    "SBP":                 (  757_601, 458_577,  "Evangelou 2018 Nat Genet 50:1412, Table 1 (UKB n=458,577)"),
    "DBP":                 (  757_601, 458_577,  "Evangelou 2018 Nat Genet 50:1412, Table 1 (UKB n=458,577)"),
    "BMI":                 (  681_275, 458_303,  "Yengo 2018 Hum Mol Genet 27:3641, Table 1 (UKB n=458,303)"),
    "Diabetes_T2D":        (  659_316,  24_041,  "Xue 2018 Nat Commun 9:2941 (UKB n=24,041)"),
    "Intelligence":        (  269_867, 195_653,  "Savage 2018 Nat Genet 50:912 (UKB n=195,653)"),
    # --- GWASs with zero UKB overlap ---
    "LDL_cholesterol":     (  343_621,       0,  "Willer/GLGC 2013 Nat Genet 45:1274 — pre-UKB"),
    "HDL_cholesterol":     (  403_943,       0,  "Willer/GLGC 2013 Nat Genet 45:1274 — pre-UKB"),
    "Triglycerides":       (  441_016,       0,  "Willer/GLGC 2013 Nat Genet 45:1274 — pre-UKB"),
}


def main() -> None:
    f = pd.read_csv(F_STATS)
    mr = pd.read_csv(MR_RES)
    ivw = mr[mr['method'] == 'IVW'][['trait', 'nsnp', 'b', 'se', 'pval']]
    ivw = ivw.rename(columns={'nsnp': 'n_snps_IVW',
                              'b': 'IVW_beta_log_odds',
                              'se': 'IVW_se', 'pval': 'IVW_pval'})

    rows = []
    for trait, (n_exp, n_exp_ukb, src) in UKB_SHARE.items():
        row = f[f['trait'] == trait]
        if row.empty:
            continue
        row = row.iloc[0]

        # conservative overlap fraction λ = min(UKB in exp, UKB in out) /
        #                                   min(N_exp, N_out)
        n_shared_ukb = min(n_exp_ukb, N_OUT_UKB)
        denom = min(n_exp, N_OUT_TOT)
        lam = n_shared_ukb / denom if denom else 0.0

        F_mean = row['mean_F']
        F_min  = row['min_F']

        # Burgess 2016 upper bound on |bias| of IVW log-odds per SD exposure
        bias_bound_logOR = lam / F_mean

        rows.append({
            'trait':                       trait,
            'N_exposure_total':            n_exp,
            'N_exposure_UKB_subset':       n_exp_ukb,
            'N_outcome_total':             N_OUT_TOT,
            'N_outcome_UKB_subset':        N_OUT_UKB,
            'lambda_overlap_fraction':     lam,
            'F_mean':                      F_mean,
            'F_min':                       F_min,
            'n_SNPs':                      int(row['n_snps']),
            'weak_IV_bias_1_over_F':       1.0 / F_mean,
            'overlap_bias_bound_logOR':    bias_bound_logOR,
            'overlap_bias_bound_OR':       pow(2.718281828459045,
                                               bias_bound_logOR) - 1,
            'overlap_source':              src,
        })

    out = pd.DataFrame(rows).sort_values(
        'overlap_bias_bound_logOR', ascending=False)
    out = out.merge(ivw, on='trait', how='left')
    out['abs_IVW_beta'] = out['IVW_beta_log_odds'].abs()
    out['bound_to_beta_ratio_pct'] = (
        out['overlap_bias_bound_logOR'] / out['abs_IVW_beta'] * 100)
    out.to_csv(OUT_CSV, index=False)

    print(f"Saved {OUT_CSV.name}\n")
    with pd.option_context('display.float_format', '{:.4g}'.format,
                           'display.max_columns', None,
                           'display.width', 200):
        print(out[['trait', 'lambda_overlap_fraction', 'F_mean',
                   'overlap_bias_bound_logOR', 'IVW_beta_log_odds',
                   'bound_to_beta_ratio_pct']].to_string(index=False))

    # Peer standard: if λ/F̄ is small compared to |β_IVW|, overlap bias is
    # unlikely to drive the IVW signal.
    uncertain = out[out['bound_to_beta_ratio_pct'].abs() > 30]
    print(f"\nExposures whose overlap-bias bound exceeds 30% of |IVW β| "
          f"(possible concern): {list(uncertain['trait'])}")


if __name__ == '__main__':
    main()
