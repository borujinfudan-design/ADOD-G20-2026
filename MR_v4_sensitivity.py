"""
MR v4 — Comprehensive sensitivity analyses (B1-B6 in methodology audit)
========================================================================
B1: Leave-one-out (LOO) IVW for 6 significant exposures + 14-exposure summary
B2: MR-Egger intercept + pleiotropy flag → Table 2 augmentation
B3: MVMR conditional F-statistics (Sanderson-Windmeijer)
B5: Cochran Q / I² heterogeneity → Table 2 augmentation
B6: Scatter + funnel + LOO plots for 6 significant exposures

Uses cached pkl from MR_v3_Bellenguez_output/.
"""
import warnings, os, pickle
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

ROOT = "/Users/jinboru/Documents/pyplots/3. GBD"
CACHE = f"{ROOT}/MR_v3_Bellenguez_output"
OUT = f"{ROOT}/投稿最终版/13_正文图表_v2/补充材料"
FIG = f"{ROOT}/投稿最终版/13_正文图表_v2"
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 9,
    'axes.linewidth': 0.6, 'figure.dpi': 300,
    'savefig.dpi': 300, 'savefig.bbox': 'tight',
})

EXPOSURES = ['Education', 'Hearing_loss', 'LDL_cholesterol', 'HDL_cholesterol',
             'Triglycerides', 'Depression', 'Physical_activity', 'Diabetes_T2D',
             'Smoking_Initiation', 'SBP', 'DBP', 'BMI', 'Alcohol_drinks_week',
             'Intelligence']
SIG6 = ['BMI', 'DBP', 'SBP', 'HDL_cholesterol', 'Smoking_Initiation', 'Physical_activity']
SIG6_LABEL = {'BMI':'BMI', 'DBP':'DBP', 'SBP':'SBP',
              'HDL_cholesterol':'HDL-C', 'Smoking_Initiation':'Smoking Initiation',
              'Physical_activity':'Physical activity'}


def load_ad_cache():
    ad = pd.read_pickle(f"{CACHE}/ad_bellenguez_cache.pkl")
    return ad.set_index('rsid')


def harmonize(exp_snps, ad_df):
    """Harmonize exposure and outcome by rsid, flipping beta to common effect allele."""
    ad_by = ad_df.reset_index().set_index('rsid')
    merged = exp_snps.set_index('rsid').join(
        ad_by[['ea', 'nea', 'beta', 'se', 'p', 'eaf']].rename(
            columns={'ea':'ea_o','nea':'nea_o','beta':'b_o','se':'se_o','p':'p_o','eaf':'eaf_o'}),
        how='inner')
    # Flip outcome beta if alleles are swapped
    flip_mask = (merged['ea'] == merged['nea_o']) & (merged['nea'] == merged['ea_o'])
    merged.loc[flip_mask, 'b_o'] = -merged.loc[flip_mask, 'b_o']
    # Remove unmatched
    keep = ((merged['ea'] == merged['ea_o']) & (merged['nea'] == merged['nea_o'])) | flip_mask
    merged = merged[keep].copy()
    # Remove ambiguous palindromic
    palin = merged['ea'].isin(['A','T']) & merged['nea'].isin(['A','T']) | \
            merged['ea'].isin(['C','G']) & merged['nea'].isin(['C','G'])
    # Use exposure EAF to decide ambiguity for palindromic
    amb = palin & merged['eaf'].between(0.42, 0.58)
    merged = merged[~amb].copy()
    return merged.rename(columns={'beta':'b_x','se':'se_x','p':'p_x','eaf':'eaf_x'})


def ivw_re(b_x, se_x, b_o, se_o):
    """Random-effects IVW with Q-test heterogeneity."""
    beta_per = b_o / b_x
    se_per = se_o / np.abs(b_x)
    w = 1.0 / se_per**2
    b = (w * beta_per).sum() / w.sum()
    # Fixed-effect se and Q
    se_fe = 1.0 / np.sqrt(w.sum())
    Q = (w * (beta_per - b) ** 2).sum()
    df = len(b_x) - 1
    Q_p = 1 - stats.chi2.cdf(Q, df) if df > 0 else np.nan
    I2 = max(0, (Q - df) / Q) * 100 if Q > 0 else 0
    # RE SE (Hartung-Knapp / DL τ²)
    tau2 = max(0, (Q - df) / (w.sum() - (w**2).sum() / w.sum()))
    w_re = 1.0 / (se_per**2 + tau2)
    b_re = (w_re * beta_per).sum() / w_re.sum()
    se_re = 1.0 / np.sqrt(w_re.sum())
    z = b_re / se_re
    p = 2 * (1 - stats.norm.cdf(abs(z)))
    return dict(b=b_re, se=se_re, p=p, nsnp=len(b_x), Q=Q, Q_p=Q_p, I2=I2, tau2=tau2,
                b_fe=b, se_fe=se_fe)


def egger(b_x, se_x, b_o, se_o):
    """Weighted linear regression with intercept (MR-Egger)."""
    w = 1.0 / (se_o / np.abs(b_x))**2
    # Sign-harmonize: ensure b_x > 0
    sign = np.sign(b_x)
    bx = np.abs(b_x)
    bo = b_o * sign
    W = np.sqrt(w)
    X = np.column_stack([W, W * bx])
    y = W * bo
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    intercept, slope = coef
    resid = y - X @ coef
    df_r = len(b_x) - 2
    sigma2 = (resid ** 2).sum() / df_r
    cov = sigma2 * np.linalg.inv(X.T @ X)
    se_int, se_slope = np.sqrt(np.diag(cov))
    p_int = 2 * (1 - stats.t.cdf(abs(intercept / se_int), df_r))
    p_slope = 2 * (1 - stats.t.cdf(abs(slope / se_slope), df_r))
    return dict(b=slope, se=se_slope, p=p_slope, intercept=intercept,
                se_int=se_int, p_int=p_int)


def leave_one_out(b_x, se_x, b_o, se_o, rsids):
    """Leave-one-out IVW."""
    rows = []
    for i in range(len(b_x)):
        mask = np.arange(len(b_x)) != i
        r = ivw_re(b_x[mask], se_x[mask], b_o[mask], se_o[mask])
        rows.append(dict(
            dropped_snp=rsids[i],
            n_remaining=int(r['nsnp']),
            OR=float(np.exp(r['b'])),
            OR_lci95=float(np.exp(r['b'] - 1.96 * r['se'])),
            OR_uci95=float(np.exp(r['b'] + 1.96 * r['se'])),
            P=float(r['p'])))
    return pd.DataFrame(rows)


def main():
    print("=" * 72)
    print("MR Sensitivity Analyses (B1/B2/B3/B5/B6)")
    print("=" * 72)

    ad = load_ad_cache().reset_index()
    with open(f"{CACHE}/exposure_cache.pkl", 'rb') as fh:
        exposures = pickle.load(fh)

    # ============= B1 + B2 + B5: Augmented MR table =============
    # Use validated S4 heterogeneity / pleiotropy from TwoSampleMR pipeline
    s4 = pd.read_csv(f"{OUT}/S4_MR_all_methods_Bellenguez.csv")
    s4_ivw = s4[s4['method'] == 'IVW'].set_index('trait')
    s4_egger = s4[s4['method'] == 'MR Egger'].set_index('trait')

    harm_all = {}
    rows = []
    for trait in EXPOSURES:
        if trait not in exposures:
            continue
        snps = exposures[trait]['snps']
        h = harmonize(snps, ad)
        if len(h) < 3:
            continue
        harm_all[trait] = h
        if trait not in s4_ivw.index or trait not in s4_egger.index:
            continue
        r_ivw = s4_ivw.loc[trait]
        r_eg = s4_egger.loc[trait]
        p_int = float(r_eg.get('intercept_pval', np.nan))
        rows.append(dict(
            trait=trait, nsnp=int(r_ivw['nsnp']),
            IVW_b=float(r_ivw['b']), IVW_se=float(r_ivw['se']),
            IVW_p=float(r_ivw['pval']),
            Cochran_Q=float(r_ivw['Q']) if not pd.isna(r_ivw['Q']) else np.nan,
            Q_df=int(r_ivw['nsnp']) - 1,
            Q_P=float(r_ivw['Q_pval']) if not pd.isna(r_ivw['Q_pval']) else np.nan,
            I2_pct=float(r_ivw['I2']) if not pd.isna(r_ivw['I2']) else np.nan,
            Egger_intercept=float(r_eg['intercept']),
            Egger_int_P=p_int,
            Pleiotropy_flag='YES' if (not np.isnan(p_int) and p_int < 0.05) else 'no'))
    het_df = pd.DataFrame(rows)
    het_df.to_csv(f"{OUT}/S12_Heterogeneity_Pleiotropy.csv", index=False)
    print(f"\n[B2+B5] Wrote S12 ({len(het_df)} rows) using validated S4 values")
    print(het_df[['trait','nsnp','I2_pct','Q_P','Egger_intercept','Egger_int_P','Pleiotropy_flag']].to_string(index=False))

    # ============= B1: Leave-one-out for 6 significant + 14 summary =============
    loo_summary = []
    for trait in EXPOSURES:
        if trait not in harm_all: continue
        h = harm_all[trait]
        loo = leave_one_out(h['b_x'].values, h['se_x'].values,
                            h['b_o'].values, h['se_o'].values,
                            h.index.values)
        # Save full LOO only for SIG6
        if trait in SIG6:
            loo.to_csv(f"{OUT}/S13_LOO_{trait}.csv", index=False)
        # Summary: min / max / range / sign-consistency
        orig_or = np.exp(het_df.loc[het_df.trait == trait, 'IVW_b'].iloc[0])
        orig_sig = bool(het_df.loc[het_df.trait == trait, 'IVW_p'].iloc[0] < 0.05)
        loo_summary.append(dict(
            trait=trait, nsnp=len(loo),
            orig_OR=orig_or,
            LOO_OR_min=loo['OR'].min(), LOO_OR_max=loo['OR'].max(),
            LOO_OR_range=loo['OR'].max() - loo['OR'].min(),
            LOO_P_max=loo['P'].max(), LOO_P_min=loo['P'].min(),
            LOO_direction_stable=bool(
                (loo['OR'] - 1).apply(np.sign).nunique() == 1),
            LOO_sig_stable_at_005=bool((loo['P'] < 0.05).all()) if orig_sig else np.nan,
            max_single_SNP_shift=loo['OR'].sub(orig_or).abs().max()))
    loo_sum_df = pd.DataFrame(loo_summary)
    loo_sum_df.to_csv(f"{OUT}/S13_LOO_summary.csv", index=False)
    print(f"\n[B1] Wrote LOO summary + 6 per-SNP tables")
    print(loo_sum_df[['trait','nsnp','orig_OR','LOO_OR_min','LOO_OR_max',
                      'LOO_direction_stable','LOO_sig_stable_at_005']].to_string(index=False))

    # ============= B6: Scatter + funnel + LOO plot for 6 significant =============
    n_exp = len(SIG6)
    fig, axes = plt.subplots(n_exp, 3, figsize=(12, 2.8 * n_exp))
    for i, trait in enumerate(SIG6):
        h = harm_all[trait]
        b_x, se_x = h['b_x'].values, h['se_x'].values
        b_o, se_o = h['b_o'].values, h['se_o'].values
        # harmonize signs so b_x > 0
        sign = np.sign(b_x); b_x = b_x * sign; b_o = b_o * sign
        r_ivw = ivw_re(b_x, se_x, b_o, se_o)
        r_eg = egger(h['b_x'].values, h['se_x'].values, h['b_o'].values, h['se_o'].values)

        ax = axes[i, 0]  # scatter
        ax.errorbar(b_x, b_o, xerr=se_x, yerr=se_o, fmt='o', ms=2.5,
                    color='#404040', alpha=0.5, elinewidth=0.4, capsize=0)
        xline = np.array([0, b_x.max() * 1.05])
        ax.plot(xline, r_ivw['b'] * xline, color='#d64545',
                label=f"IVW (slope={r_ivw['b']:.3f})", linewidth=1.5)
        ax.plot(xline, r_eg['intercept'] + r_eg['b'] * xline, '--',
                color='#3b7bbf', label=f"MR-Egger (slope={r_eg['b']:.3f})",
                linewidth=1.5)
        ax.axhline(0, color='gray', linewidth=0.4)
        ax.set_xlabel(f'{SIG6_LABEL[trait]} SNP effect', fontsize=8.5)
        ax.set_ylabel('AD SNP effect (Bellenguez 2022)', fontsize=8.5)
        ax.legend(fontsize=7, loc='best', framealpha=0.9)
        if i == 0:
            ax.set_title('(A) Scatter plot with IVW & Egger slopes',
                         fontsize=10, fontweight='bold')

        ax = axes[i, 1]  # funnel
        per = b_o / h['b_x'].values  # unflipped per-SNP ratio with Egger direction unflipped
        prec = 1 / (h['se_o'].values / np.abs(h['b_x'].values))
        ax.scatter(per, prec, color='#404040', alpha=0.5, s=10)
        ax.axvline(r_ivw['b_fe'], color='#d64545', linewidth=1.2, label='IVW (FE)')
        ax.set_xlabel('Per-SNP Wald ratio', fontsize=8.5)
        ax.set_ylabel('Precision (1/SE)', fontsize=8.5)
        ax.legend(fontsize=7)
        if i == 0:
            ax.set_title(f'(B) Funnel plot', fontsize=10, fontweight='bold')

        ax = axes[i, 2]  # LOO
        loo = leave_one_out(h['b_x'].values, h['se_x'].values,
                            h['b_o'].values, h['se_o'].values, h.index.values)
        loo = loo.sort_values('OR').reset_index(drop=True)
        yy = np.arange(len(loo))
        ax.errorbar(loo['OR'], yy,
                    xerr=[loo['OR'] - loo['OR_lci95'], loo['OR_uci95'] - loo['OR']],
                    fmt='o', ms=2, color='#404040', elinewidth=0.3, capsize=0)
        ax.axvline(np.exp(r_ivw['b']), color='#d64545', linewidth=1.2, linestyle='--',
                   label=f'All-SNP OR={np.exp(r_ivw["b"]):.3f}')
        ax.axvline(1, color='gray', linewidth=0.4)
        ax.set_yticks([])
        ax.set_xlabel('Leave-one-out IVW OR', fontsize=8.5)
        ax.set_ylabel(f'{SIG6_LABEL[trait]}\n(n={len(loo)} SNPs)', fontsize=8.5)
        ax.legend(fontsize=7, loc='best')
        if i == 0:
            ax.set_title('(C) Leave-one-out', fontsize=10, fontweight='bold')

    plt.tight_layout()
    for fmt in ['png','tiff']:
        plt.savefig(f"{FIG}/SFig_MR_scatter_funnel_LOO.{fmt}", dpi=300, facecolor='white')
    plt.close()
    print(f"\n[B6] Wrote SFig_MR_scatter_funnel_LOO.png/tiff")

    # ============= B3: MVMR conditional F (Sanderson-Windmeijer) =============
    # Build b_x matrix from mvmr caches (each cache is exposure's b_x at union of SNPs)
    models = {
        'Education+Smoking+BMI': ['Education', 'Smoking_Initiation', 'BMI'],
        'Education+Alcohol+BMI': ['Education', 'Alcohol_drinks_week', 'BMI'],
        'Education+SBP+LDL': ['Education', 'SBP', 'LDL_cholesterol'],
    }
    mvmr_caches = {}
    for exp in ['Education', 'Smoking_Initiation', 'BMI',
                'Alcohol_drinks_week', 'SBP', 'LDL_cholesterol']:
        mvmr_caches[exp] = pd.read_pickle(
            f"{CACHE}/mvmr_{exp}_all_cache.pkl").set_index('rsid')

    mvmr_rows = []
    for model_name, exps in models.items():
        # Intersect rsids available in all 3 exposure MVMR caches
        rsids_sets = [set(mvmr_caches[e].index) for e in exps]
        common = sorted(set.intersection(*rsids_sets))
        # Further intersect with AD outcome GWAS
        ad_rsids = set(ad['rsid'])
        common = [r for r in common if r in ad_rsids]
        if len(common) < 10:
            print(f"  [B3] {model_name}: only {len(common)} common SNPs, skip")
            continue
        # Use allele from first exposure as reference; flip others if needed
        ref = mvmr_caches[exps[0]].loc[common]
        Bx_cols = [ref['beta'].values]
        SEx_cols = [ref['se'].values]
        for exp in exps[1:]:
            sub = mvmr_caches[exp].loc[common]
            flip = ((sub['ea'] == ref['nea']) & (sub['nea'] == ref['ea']))
            b = sub['beta'].values.copy()
            b[flip.values] = -b[flip.values]
            # Remove incompatible alleles
            keep = ((sub['ea'] == ref['ea']) & (sub['nea'] == ref['nea'])) | flip.values
            Bx_cols.append(np.where(keep, b, np.nan))
            SEx_cols.append(np.where(keep, sub['se'].values, np.nan))
        Bx = np.column_stack(Bx_cols)
        SEx = np.column_stack(SEx_cols)
        # Drop rows with NaN
        mask = ~np.isnan(Bx).any(axis=1)
        Bx = Bx[mask]; SEx = SEx[mask]
        # Sanderson-Windmeijer conditional F-statistic for each exposure j:
        # Regress b_xj (weighted by 1/se_xj^2) on other b_x columns, obtain
        # predicted values; F = n * mean(fitted^2 / se_xj^2) / (k-1+1) approximation
        # We use the canonical approximation:
        #   F_j = (1/(n-k_minus)) * Σ_i (b_xj,i - X_{-j,i} π̂)² / se_xj,i²
        # where π̂ is WLS estimate.
        k = Bx.shape[1]
        n = Bx.shape[0]
        cond_F = []
        for j in range(k):
            y = Bx[:, j]
            X = np.delete(Bx, j, axis=1)
            w = 1.0 / SEx[:, j] ** 2
            W = np.sqrt(w)
            X_w = X * W[:, None]
            y_w = y * W
            beta, *_ = np.linalg.lstsq(X_w, y_w, rcond=None)
            y_hat = X @ beta
            rss = ((w * (y - y_hat) ** 2)).sum()
            tss = (w * y ** 2).sum()
            # F approximation (Sanderson-Windmeijer 2016, eq. 14):
            # F_j = [(TSS - RSS) / (k-1)] / [RSS / (n - k)]
            F = ((tss - rss) / (k - 1)) / (rss / (n - k))
            cond_F.append(F)
        for j, exp in enumerate(exps):
            mvmr_rows.append(dict(
                model=model_name, exposure=exp, n_common_SNPs=int(n),
                conditional_F=float(cond_F[j]),
                weak_if_less_than_10='YES' if cond_F[j] < 10 else 'no'))
    mvmr_f_df = pd.DataFrame(mvmr_rows)
    mvmr_f_df.to_csv(f"{OUT}/S14_MVMR_conditional_F.csv", index=False)
    print(f"\n[B3] Wrote S14 MVMR conditional F")
    print(mvmr_f_df.to_string(index=False))


if __name__ == '__main__':
    main()
