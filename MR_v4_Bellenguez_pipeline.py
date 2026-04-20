"""
MR v3: Bellenguez 2022 primary outcome + 14 Lancet 2024 risk factors.
Complete reproducible pipeline. Outputs to MR_v3_Bellenguez_output/.
"""
import os, sys, time, json, requests, warnings, pickle
import numpy as np, pandas as pd
from scipy import stats
import statsmodels.api as sm
warnings.filterwarnings('ignore')

OUTDIR = "MR_v3_Bellenguez_output"
os.makedirs(OUTDIR, exist_ok=True)

# -------------------- API --------------------
API_BASE = "https://api.opengwas.io/api"
API_TOKEN = os.environ.get("OPENGWAS_TOKEN",
    "eyJhbGciOiJSUzI1NiIsImtpZCI6ImFwaS1qd3QiLCJ0eXAiOiJKV1QifQ.eyJpc3MiOiJhcGkub3Blbmd3YXMuaW8iLCJhdWQiOiJhcGkub3Blbmd3YXMuaW8iLCJzdWIiOiJib3J1amluZnVkYW5AZ21haWwuY29tIiwiaWF0IjoxNzc2MDA0MDM4LCJleHAiOjE3NzcyMTM2Mzh9.uJgm8omJ0ur5D_q8dG1z4AG6e4nwPkvx1nspQjMAEDMvtGErEl7Mc8ztLET8hAtI3MB2Z-pDqrxcAfD7VRFLBypxGrVbvlZcH-BCDhMXdBBqWTzd-Tl4Ik2tpAuaQTRDoiJxxqhVmpFEpxaSCCyKOlN_FEzWVpOKE7WfkxcWvQ_JyIWKfKfY8aKfqPLLS0pz5DnqcwjVnnZLrIkUor0chiuJ-KouwW_maR2fEc3DFjtsLhNZ-Rfs-UYIqxhrjucWK92YK_jh9Og-5RhFwk0eh_nTPuSLpUdT_QxsOcIGhKdLCNbs9S7ECLh17a5AWm6uxnbJe4knvDB0jlMlTNJXRw")
HDR = {"Content-Type": "application/json", "Authorization": f"Bearer {API_TOKEN}"}

def log(m): print(m, flush=True)

# -------------------- 14 Lancet 2024 factors (+ anchors for MVMR) --------------------
EXPOSURES = {
    # Lancet 2024 core 14
    "Education":            ("ieu-a-1239", "Lee 2018, 1.1M EA, years of schooling"),
    "Hearing_loss":         ("ukb-b-12019", "UKB hearing difficulty"),
    "LDL_cholesterol":      ("ieu-b-110",   "Willer 2013, LDL lipids"),
    "Depression":           ("ieu-b-102",   "Howard 2019 PGC-UKB MDD"),
    "Physical_activity":    ("ukb-b-4461",   "UKB accelerometer-based MVPA (Doherty 2018 proxy)"),
    "Diabetes_T2D":         ("ebi-a-GCST006867", "Xue 2018 T2D"),
    "Smoking_Initiation":   ("ieu-b-4877",  "Liu 2019 GSCAN smoking init"),
    "SBP":                  ("ieu-b-38",    "Evangelou 2018 SBP"),
    "DBP":                  ("ieu-b-39",    "Evangelou 2018 DBP"),
    "BMI":                  ("ieu-b-40",    "Yengo 2018 BMI"),
    "Alcohol_drinks_week":  ("ieu-b-73",    "Liu 2019 drinks/week"),
    # Social isolation and vision: no sufficient GWAS hits in OpenGWAS; discuss narratively
    # Supporting anchors (not Lancet but widely used)
    "Intelligence":         ("ebi-a-GCST006250", "Savage 2018 intelligence"),
    "HDL_cholesterol":      ("ieu-b-109",   "Willer 2013 HDL"),
    "Triglycerides":        ("ieu-b-111",   "Willer 2013 TG"),
}

AD_BELLENGUEZ = "ebi-a-GCST90027158"
AD_FINNGEN   = "finn-b-G6_ALZHEIMER"

# -------------------- API helpers --------------------
def tophits(gwas_id, pval=5e-8, clump=1):
    try:
        r = requests.post(f"{API_BASE}/tophits",
                          json={"id":[gwas_id], "pval":pval, "clump":clump},
                          headers=HDR, timeout=180)
        if r.status_code == 200:
            d = pd.DataFrame(r.json())
            log(f"    [{gwas_id}] tophits: {len(d)} SNPs")
            return d
        log(f"    [{gwas_id}] tophits HTTP {r.status_code}: {r.text[:200]}")
    except Exception as e:
        log(f"    [{gwas_id}] tophits error: {e}")
    return pd.DataFrame()

def associations(variants, outcome_id, chunk_size=50):
    all_rows = []
    total = (len(variants) + chunk_size - 1)//chunk_size
    for j, i in enumerate(range(0, len(variants), chunk_size)):
        ck = variants[i:i+chunk_size]
        ok = False
        for attempt in range(4):
            try:
                r = requests.post(f"{API_BASE}/associations",
                                  json={"variant":ck, "id":[outcome_id]},
                                  headers=HDR, timeout=60)
                if r.status_code == 200:
                    all_rows.extend(r.json()); ok = True; break
                elif r.status_code == 429:
                    log(f"    [{outcome_id}] 429 rate-limited, sleep 30s"); time.sleep(30)
                else:
                    log(f"    [{outcome_id}] HTTP {r.status_code} chunk {j+1}/{total}: {r.text[:120]}")
                    time.sleep(5)
            except Exception as e:
                log(f"    [{outcome_id}] err chunk {j+1}/{total}: {str(e)[:100]}")
                time.sleep(5*(attempt+1))
        if (j+1) % 10 == 0:
            log(f"    [{outcome_id}] progress {j+1}/{total} chunks, {len(all_rows)} assoc so far")
        time.sleep(0.5)
    return pd.DataFrame(all_rows)

def harmonize(exp_df, out_df):
    """Standard allele harmonization via rsID + effect allele alignment."""
    exp = exp_df.rename(columns={'rsid':'SNP','beta':'beta_exp','se':'se_exp',
                                  'ea':'A1_exp','nea':'A2_exp','eaf':'eaf_exp',
                                  'p':'p_exp'})[
        ['SNP','beta_exp','se_exp','A1_exp','A2_exp','eaf_exp','p_exp']]
    out = out_df.rename(columns={'rsid':'SNP','beta':'beta_out','se':'se_out',
                                  'ea':'A1_out','nea':'A2_out','eaf':'eaf_out',
                                  'p':'p_out'})[
        ['SNP','beta_out','se_out','A1_out','A2_out','eaf_out','p_out']]
    m = exp.merge(out, on='SNP')
    # align beta_out to A1_exp
    flip = (m['A1_out']==m['A2_exp']) & (m['A2_out']==m['A1_exp'])
    m.loc[flip,'beta_out'] = -m.loc[flip,'beta_out']
    m.loc[flip,'eaf_out']  = 1 - m.loc[flip,'eaf_out']
    # drop ambiguous palindromic or mismatched
    valid = ((m['A1_out']==m['A1_exp']) & (m['A2_out']==m['A2_exp'])) | flip
    m = m[valid].copy()
    # drop palindromic SNPs with MAF>0.42 (ambiguous)
    pal = ((m['A1_exp']=='A') & (m['A2_exp']=='T')) | ((m['A1_exp']=='T') & (m['A2_exp']=='A')) | \
          ((m['A1_exp']=='C') & (m['A2_exp']=='G')) | ((m['A1_exp']=='G') & (m['A2_exp']=='C'))
    m = m[~(pal & (m['eaf_exp']>0.42) & (m['eaf_exp']<0.58))]
    return m.reset_index(drop=True)

# -------------------- MR methods --------------------
def mr_ivw(b_exp, b_out, se_out, fe=False):
    w = 1.0/(se_out**2)
    beta = np.sum(w*b_exp*b_out) / np.sum(w*b_exp**2)
    n = len(b_exp)
    Q = np.sum(w*(b_out - beta*b_exp)**2)
    if fe:
        se = np.sqrt(1.0/np.sum(w*b_exp**2))
        method = 'IVW_FE'
    else:
        phi = max(1.0, Q/(n-1)) if n>1 else 1.0
        se = np.sqrt(phi/np.sum(w*b_exp**2))
        method = 'IVW'
    p = 2*stats.norm.sf(abs(beta/se)) if se>0 else 1.0
    return {'method':method,'b':beta,'se':se,'pval':p,'nsnp':n,'Q':Q,'Q_df':n-1,
            'Q_pval':1-stats.chi2.cdf(Q,n-1) if n>1 else np.nan,
            'I2':max(0,(Q-(n-1))/Q)*100 if Q>0 and n>1 else 0}

def mr_egger(b_exp, b_out, se_out):
    n = len(b_exp)
    if n<3: return None
    w = 1.0/(se_out**2)
    s = np.sign(np.sum(b_exp))
    X = sm.add_constant(b_exp*s)
    try:
        m = sm.WLS(b_out*s, X, weights=w).fit()
        return {'method':'MR Egger','b':m.params[1],'se':m.bse[1],
                'pval':m.pvalues[1],'nsnp':n,
                'intercept':m.params[0]*s,'intercept_se':m.bse[0],
                'intercept_pval':m.pvalues[0]}
    except: return None

def mr_weighted_median(b_exp, b_out, se_exp, se_out, nboot=500):
    n = len(b_exp)
    if n<3: return None
    bi = b_out/b_exp
    w = 1.0/(se_out**2 / b_exp**2); w = w/np.sum(w)
    o = np.argsort(bi)
    cum = np.cumsum(w[o])
    beta = bi[o[min(np.searchsorted(cum,0.5), n-1)]]
    boot = []
    for _ in range(nboot):
        bob = b_out + np.random.normal(0,se_out)
        bxb = b_exp + np.random.normal(0,se_exp); bxb[bxb==0]=1e-10
        bib = bob/bxb
        wb = 1.0/(se_out**2/bxb**2); wb=wb/np.sum(wb)
        ob = np.argsort(bib)
        cb = np.cumsum(wb[ob])
        boot.append(bib[ob[min(np.searchsorted(cb,0.5), n-1)]])
    se = np.std(boot)
    p = 2*stats.norm.sf(abs(beta/se)) if se>0 else 1.0
    return {'method':'Weighted Median','b':beta,'se':se,'pval':p,'nsnp':n}

def mr_weighted_mode(b_exp, b_out, se_exp, se_out, nboot=500, phi=1.0):
    n = len(b_exp)
    if n<3: return None
    bi = b_out/b_exp
    se_bi = np.sqrt(se_out**2/b_exp**2 + b_out**2 * se_exp**2 / b_exp**4)
    w = 1.0/se_bi**2; w = w/np.sum(w)
    bandwidth = phi * 0.9 * min(np.std(bi), (np.percentile(bi,75)-np.percentile(bi,25))/1.34) * n**(-0.2)
    if bandwidth <=0 or np.isnan(bandwidth): bandwidth = 0.1
    def mode_kde(arr, wt):
        xs = np.linspace(np.min(arr)-bandwidth, np.max(arr)+bandwidth, 512)
        d = np.zeros_like(xs)
        for x,wi in zip(arr, wt):
            d += wi * np.exp(-0.5*((xs-x)/bandwidth)**2)
        return xs[np.argmax(d)]
    beta = mode_kde(bi, w)
    boot = []
    for _ in range(nboot):
        bib = (b_out+np.random.normal(0,se_out))/(b_exp+np.random.normal(0,se_exp))
        boot.append(mode_kde(bib, w))
    se = np.std(boot)
    p = 2*stats.norm.sf(abs(beta/se)) if se>0 else 1.0
    return {'method':'Weighted Mode','b':beta,'se':se,'pval':p,'nsnp':n}

def mr_raps(b_exp, b_out, se_exp, se_out):
    """Simplified MR-RAPS: robust IVW with huber loss."""
    n = len(b_exp)
    if n<3: return None
    from scipy.optimize import minimize
    def loss(beta, huber_k=1.345):
        r = (b_out - beta*b_exp) / np.sqrt(se_out**2 + beta**2*se_exp**2)
        return np.sum(np.where(np.abs(r)<=huber_k, 0.5*r**2, huber_k*(np.abs(r)-0.5*huber_k)))
    res = minimize(lambda x: loss(x[0]), [0.0], method='Nelder-Mead')
    beta = res.x[0]
    # SE via numerical Hessian
    eps = 1e-4
    d2 = (loss(beta+eps) - 2*loss(beta) + loss(beta-eps)) / eps**2
    se = 1.0/np.sqrt(d2) if d2>0 else np.nan
    p = 2*stats.norm.sf(abs(beta/se)) if se>0 else 1.0
    return {'method':'MR-RAPS','b':beta,'se':se,'pval':p,'nsnp':n}

def mr_presso(b_exp, b_out, se_exp, se_out, nboot=1000):
    """Simplified MR-PRESSO: identify outliers via RSS, return global and corrected."""
    n = len(b_exp)
    if n<4: return {'global_p':np.nan, 'n_outliers':0, 'corrected_b':np.nan,
                     'corrected_se':np.nan, 'corrected_p':np.nan}
    # Observed
    ivw = mr_ivw(b_exp, b_out, se_out, fe=True)
    rss_obs = np.sum((b_out - ivw['b']*b_exp)**2 / (se_out**2 + ivw['b']**2*se_exp**2))
    # Simulated null
    rss_null = []
    for _ in range(nboot):
        b_out_sim = ivw['b']*b_exp + np.random.normal(0, se_out)
        iv_s = np.sum((1/se_out**2)*b_exp*b_out_sim) / np.sum((1/se_out**2)*b_exp**2)
        rss_null.append(np.sum((b_out_sim - iv_s*b_exp)**2/(se_out**2 + iv_s**2*se_exp**2)))
    global_p = np.mean(np.array(rss_null) >= rss_obs)
    # Outlier detection: per-SNP contribution
    outliers = []
    if global_p < 0.05:
        for i in range(n):
            mask = np.ones(n, dtype=bool); mask[i]=False
            iv_i = mr_ivw(b_exp[mask], b_out[mask], se_out[mask], fe=True)
            # Expected contribution vs observed
            exp_contrib = (b_out[i] - iv_i['b']*b_exp[i])**2 / (se_out[i]**2 + iv_i['b']**2*se_exp[i]**2)
            # Simulate null for this SNP
            sims = []
            for _ in range(200):
                bo_s = iv_i['b']*b_exp[i] + np.random.normal(0, se_out[i])
                sims.append((bo_s - iv_i['b']*b_exp[i])**2 / (se_out[i]**2 + iv_i['b']**2*se_exp[i]**2))
            p_i = np.mean(np.array(sims) >= exp_contrib)
            if p_i < 0.05/n:  # Bonferroni per SNP
                outliers.append(i)
    if outliers:
        mask = np.ones(n, dtype=bool); mask[outliers]=False
        iv_c = mr_ivw(b_exp[mask], b_out[mask], se_out[mask])
        return {'global_p':global_p, 'n_outliers':len(outliers),
                'corrected_b':iv_c['b'], 'corrected_se':iv_c['se'], 'corrected_p':iv_c['pval']}
    return {'global_p':global_p, 'n_outliers':0,
            'corrected_b':np.nan, 'corrected_se':np.nan, 'corrected_p':np.nan}

def steiger_test(b_exp, se_exp, b_out, se_out, n_exp, n_out):
    """Steiger directionality test per-SNP aggregated."""
    # r^2 approximations
    r2_exp_vec = 2*b_exp**2 / (2*b_exp**2 + 2*n_exp*se_exp**2)
    r2_out_vec = 2*b_out**2 / (2*b_out**2 + 2*n_out*se_out**2)
    r2_exp = np.mean(r2_exp_vec)
    r2_out = np.mean(r2_out_vec)
    correct = r2_exp > r2_out
    # Simplified test
    z = (np.arctanh(np.sqrt(r2_exp)) - np.arctanh(np.sqrt(r2_out))) / np.sqrt(1/(n_exp-3) + 1/(n_out-3))
    p = stats.norm.sf(abs(z))*2
    return {'r2_exp':r2_exp, 'r2_out':r2_out, 'correct_direction':correct, 'steiger_p':p}

# -------------------- Main MR wrapper --------------------
def run_mr_all(b_exp, b_out, se_exp, se_out):
    out = []
    out.append(mr_ivw(b_exp, b_out, se_out, fe=False))
    out.append(mr_ivw(b_exp, b_out, se_out, fe=True))
    e = mr_egger(b_exp, b_out, se_out); out.append(e) if e else None
    w = mr_weighted_median(b_exp, b_out, se_exp, se_out); out.append(w) if w else None
    m = mr_weighted_mode(b_exp, b_out, se_exp, se_out); out.append(m) if m else None
    r = mr_raps(b_exp, b_out, se_exp, se_out); out.append(r) if r else None
    return out

def compute_f(b_exp, se_exp, n_exp):
    R2 = 2*b_exp**2 / (2*b_exp**2 + 2*n_exp*se_exp**2)
    F = R2*(n_exp-2)/(1-R2)
    return {'mean_F':np.mean(F), 'min_F':np.min(F), 'n_weak':int(np.sum(F<10))}

# -------------------- Step 1: fetch all exposure instruments --------------------
def fetch_all_exposures():
    log("\n" + "="*70)
    log("STEP 1: Fetch exposure instruments")
    log("="*70)
    cache = os.path.join(OUTDIR, "exposure_cache.pkl")
    if os.path.exists(cache):
        log("Loading cached exposures...")
        with open(cache,'rb') as f: return pickle.load(f)
    data = {}
    for exp_name,(gid,note) in EXPOSURES.items():
        log(f"\n  [{exp_name}] {gid} — {note}")
        th = tophits(gid, pval=5e-8, clump=1)
        if len(th) < 3:
            log(f"    Too few tophits ({len(th)}), trying P<5e-6...")
            th = tophits(gid, pval=5e-6, clump=1)
        if len(th):
            data[exp_name] = {'gid':gid, 'snps':th}
        time.sleep(1)
    with open(cache,'wb') as f: pickle.dump(data, f)
    log(f"\n  → Fetched {len(data)} exposures")
    return data

# -------------------- Step 2: fetch AD outcome associations --------------------
def fetch_ad_for_exposures(exp_data, ad_id, label):
    log("\n" + "="*70)
    log(f"STEP 2: Fetch {label} outcome associations")
    log("="*70)
    cache = os.path.join(OUTDIR, f"ad_{label}_cache.pkl")
    if os.path.exists(cache):
        log(f"Loading cached {label}...")
        with open(cache,'rb') as f: return pickle.load(f)
    # Collect all SNPs
    all_snps = set()
    for exp_name, d in exp_data.items():
        all_snps.update(d['snps']['rsid'].dropna().tolist())
    log(f"  Total unique SNPs across all exposures: {len(all_snps)}")
    assoc = associations(sorted(all_snps), ad_id)
    log(f"  Retrieved {len(assoc)} AD associations for {label}")
    with open(cache,'wb') as f: pickle.dump(assoc, f)
    return assoc

# -------------------- Step 3: run MR per exposure --------------------
def run_forward_mr(exp_data, ad_assoc, ad_label, ad_sample=(111326,677663)):
    log(f"\n" + "="*70)
    log(f"STEP 3: Forward MR → {ad_label}")
    log("="*70)
    all_rows = []
    fstats = []
    presso_rows = []
    steiger_rows = []
    for exp_name, d in exp_data.items():
        exp_snps = d['snps']
        harm = harmonize(exp_snps, ad_assoc)
        if len(harm) < 3:
            log(f"  [{exp_name}] only {len(harm)} harmonized SNPs, skipping")
            continue
        bx = harm['beta_exp'].values.astype(float)
        by = harm['beta_out'].values.astype(float)
        sx = harm['se_exp'].values.astype(float)
        sy = harm['se_out'].values.astype(float)
        # Drop rows with NaN or zero SE
        ok = np.isfinite(bx)&np.isfinite(by)&np.isfinite(sx)&np.isfinite(sy)&(sy>0)&(sx>0)
        bx, by, sx, sy = bx[ok], by[ok], sx[ok], sy[ok]
        if len(bx) < 3:
            log(f"  [{exp_name}] only {len(bx)} valid SNPs after filtering, skipping")
            continue
        # F statistic (using a proxy N = median of tophits N if available)
        try:
            n_vals = pd.to_numeric(exp_snps.get('n', pd.Series([10000])), errors='coerce').dropna()
            N_exp = int(n_vals.median()) if len(n_vals) else 10000
        except Exception:
            N_exp = 10000
        fs = compute_f(bx, sx, N_exp)
        fs['trait'] = exp_name; fs['n_snps'] = len(bx); fstats.append(fs)
        # MR methods
        mrs = run_mr_all(bx, by, sx, sy)
        for m in mrs:
            if m is None: continue
            m['trait'] = exp_name
            m['gwas_id'] = d['gid']
            m['OR'] = np.exp(m['b'])
            m['OR_lci95'] = np.exp(m['b'] - 1.96*m['se'])
            m['OR_uci95'] = np.exp(m['b'] + 1.96*m['se'])
            all_rows.append(m)
        # MR-PRESSO
        pr = mr_presso(bx, by, sx, sy)
        pr['trait'] = exp_name; presso_rows.append(pr)
        # Steiger
        st = steiger_test(bx, sx, by, sy, N_exp, sum(ad_sample))
        st['trait'] = exp_name; steiger_rows.append(st)
        ivw = [x for x in mrs if x and x['method']=='IVW'][0]
        log(f"  [{exp_name}] n={len(bx)}, F={fs['mean_F']:.1f}, IVW OR={np.exp(ivw['b']):.3f} P={ivw['pval']:.2e}")
        time.sleep(0.3)
    df_mr = pd.DataFrame(all_rows)
    # FDR per method across traits (IVW only)
    if 'method' in df_mr.columns and 'pval' in df_mr.columns:
        ivw_mask = df_mr['method']=='IVW'
        if ivw_mask.any():
            pv = df_mr.loc[ivw_mask,'pval'].values
            # BH
            order = np.argsort(pv)
            m = len(pv)
            q = np.empty(m)
            prev = 1.0
            for rank, idx in enumerate(order[::-1]):
                qv = min(prev, pv[idx]*m/(m-rank))
                q[idx]=qv; prev=qv
            df_mr.loc[ivw_mask,'fdr_q'] = q
            df_mr.loc[ivw_mask,'bonferroni_p'] = np.minimum(pv*m, 1.0)
    return df_mr, pd.DataFrame(fstats), pd.DataFrame(presso_rows), pd.DataFrame(steiger_rows)


# ============================================================
if __name__ == "__main__":
    log("MR v3 Pipeline: Bellenguez 2022 primary + 14 Lancet factors")
    log("="*70)
    log(f"Output: {OUTDIR}")

    # Step 1: exposures
    exp_data = fetch_all_exposures()

    # Step 2a: Bellenguez associations
    bell_assoc = fetch_ad_for_exposures(exp_data, AD_BELLENGUEZ, "bellenguez")
    # Step 2b: FinnGen associations
    finn_assoc = fetch_ad_for_exposures(exp_data, AD_FINNGEN, "finngen")

    # Step 3a: Forward MR (Bellenguez primary)
    df_bell, df_f, df_pr, df_st = run_forward_mr(exp_data, bell_assoc, "Bellenguez_2022",
                                                  ad_sample=(111326, 677663))
    df_bell.to_csv(f"{OUTDIR}/01_MR_all_methods_Bellenguez.csv", index=False)
    df_f.to_csv(f"{OUTDIR}/02_F_statistics.csv", index=False)
    df_pr.to_csv(f"{OUTDIR}/07_MR_PRESSO.csv", index=False)
    df_st.to_csv(f"{OUTDIR}/05_steiger.csv", index=False)
    log(f"\n✓ Primary (Bellenguez) MR: saved {len(df_bell)} rows")

    # Step 3b: FinnGen validation
    df_fin, _, _, _ = run_forward_mr(exp_data, finn_assoc, "FinnGen_Kurki_2023",
                                      ad_sample=(6489, 170730))
    df_fin.to_csv(f"{OUTDIR}/12_FinnGen_validation.csv", index=False)
    log(f"✓ FinnGen validation saved")

    log("\n" + "="*70)
    log("COMPLETE")
    log("="*70)
