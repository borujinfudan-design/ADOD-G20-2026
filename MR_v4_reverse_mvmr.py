"""
MR v3 part 2: Reverse MR and MVMR
Reverse MR: AD (Bellenguez 2022) → each exposure
MVMR: Education + Smoking + BMI → AD
       Education + Alcohol + BMI → AD
       Education + SBP + LDL → AD
"""
import os, time, pickle, warnings, numpy as np, pandas as pd
import requests
from scipy import stats
import statsmodels.api as sm
warnings.filterwarnings('ignore')

OUTDIR = "MR_v3_Bellenguez_output"
API_BASE = "https://api.opengwas.io/api"
API_TOKEN = os.environ.get("OPENGWAS_TOKEN",
    "eyJhbGciOiJSUzI1NiIsImtpZCI6ImFwaS1qd3QiLCJ0eXAiOiJKV1QifQ.eyJpc3MiOiJhcGkub3Blbmd3YXMuaW8iLCJhdWQiOiJhcGkub3Blbmd3YXMuaW8iLCJzdWIiOiJib3J1amluZnVkYW5AZ21haWwuY29tIiwiaWF0IjoxNzc2MDA0MDM4LCJleHAiOjE3NzcyMTM2Mzh9.uJgm8omJ0ur5D_q8dG1z4AG6e4nwPkvx1nspQjMAEDMvtGErEl7Mc8ztLET8hAtI3MB2Z-pDqrxcAfD7VRFLBypxGrVbvlZcH-BCDhMXdBBqWTzd-Tl4Ik2tpAuaQTRDoiJxxqhVmpFEpxaSCCyKOlN_FEzWVpOKE7WfkxcWvQ_JyIWKfKfY8aKfqPLLS0pz5DnqcwjVnnZLrIkUor0chiuJ-KouwW_maR2fEc3DFjtsLhNZ-Rfs-UYIqxhrjucWK92YK_jh9Og-5RhFwk0eh_nTPuSLpUdT_QxsOcIGhKdLCNbs9S7ECLh17a5AWm6uxnbJe4knvDB0jlMlTNJXRw")
HDR = {"Content-Type":"application/json","Authorization":f"Bearer {API_TOKEN}"}
AD_BELLENGUEZ = "ebi-a-GCST90027158"

def log(m): print(m, flush=True)

def tophits(gid, pval=5e-8, clump=1):
    for attempt in range(4):
        try:
            r = requests.post(f"{API_BASE}/tophits",
                              json={"id":[gid],"pval":pval,"clump":clump},
                              headers=HDR, timeout=120)
            if r.status_code == 200:
                return pd.DataFrame(r.json())
            log(f"  [{gid}] tophits HTTP {r.status_code}, retry")
            time.sleep(5*(attempt+1))
        except Exception as e:
            log(f"  [{gid}] err: {str(e)[:80]}")
            time.sleep(5*(attempt+1))
    return pd.DataFrame()

def associations(variants, outcome_id, chunk_size=50):
    rows = []
    total = (len(variants)+chunk_size-1)//chunk_size
    for j, i in enumerate(range(0, len(variants), chunk_size)):
        ck = variants[i:i+chunk_size]
        for attempt in range(4):
            try:
                r = requests.post(f"{API_BASE}/associations",
                                  json={"variant":ck,"id":[outcome_id]},
                                  headers=HDR, timeout=60)
                if r.status_code == 200:
                    rows.extend(r.json()); break
                elif r.status_code == 429:
                    time.sleep(30)
                else:
                    time.sleep(5)
            except Exception:
                time.sleep(5)
        if (j+1) % 10 == 0:
            log(f"    [{outcome_id}] {j+1}/{total} chunks")
        time.sleep(0.5)
    return pd.DataFrame(rows)

def harmonize(exp_df, out_df):
    exp = exp_df.rename(columns={'rsid':'SNP','beta':'beta_exp','se':'se_exp',
                                  'ea':'A1_exp','nea':'A2_exp','eaf':'eaf_exp','p':'p_exp'})[
        ['SNP','beta_exp','se_exp','A1_exp','A2_exp','eaf_exp','p_exp']]
    out = out_df.rename(columns={'rsid':'SNP','beta':'beta_out','se':'se_out',
                                  'ea':'A1_out','nea':'A2_out','eaf':'eaf_out','p':'p_out'})[
        ['SNP','beta_out','se_out','A1_out','A2_out','eaf_out','p_out']]
    m = exp.merge(out, on='SNP')
    flip = (m['A1_out']==m['A2_exp']) & (m['A2_out']==m['A1_exp'])
    m.loc[flip,'beta_out'] = -m.loc[flip,'beta_out']
    m.loc[flip,'eaf_out']  = 1 - m.loc[flip,'eaf_out']
    valid = ((m['A1_out']==m['A1_exp']) & (m['A2_out']==m['A2_exp'])) | flip
    m = m[valid].copy()
    pal = ((m['A1_exp']=='A')&(m['A2_exp']=='T'))|((m['A1_exp']=='T')&(m['A2_exp']=='A'))|\
          ((m['A1_exp']=='C')&(m['A2_exp']=='G'))|((m['A1_exp']=='G')&(m['A2_exp']=='C'))
    m = m[~(pal & (m['eaf_exp']>0.42) & (m['eaf_exp']<0.58))]
    return m.reset_index(drop=True)

def mr_ivw(bx, by, sy, fe=False):
    w = 1.0/(sy**2)
    b = np.sum(w*bx*by)/np.sum(w*bx**2)
    n = len(bx)
    Q = np.sum(w*(by-b*bx)**2)
    if fe:
        se = np.sqrt(1.0/np.sum(w*bx**2))
    else:
        phi = max(1.0, Q/(n-1)) if n>1 else 1.0
        se = np.sqrt(phi/np.sum(w*bx**2))
    p = 2*stats.norm.sf(abs(b/se)) if se>0 else 1.0
    return {'method':'IVW','b':b,'se':se,'pval':p,'nsnp':n}

def mr_egger(bx, by, sy):
    n = len(bx)
    if n<3: return None
    w = 1.0/(sy**2); s = np.sign(np.sum(bx))
    X = sm.add_constant(bx*s)
    try:
        m = sm.WLS(by*s, X, weights=w).fit()
        return {'method':'MR Egger','b':m.params[1],'se':m.bse[1],'pval':m.pvalues[1],'nsnp':n,
                'intercept':m.params[0]*s,'intercept_pval':m.pvalues[0]}
    except: return None

def mr_wm(bx, by, sx, sy, nboot=300):
    n = len(bx)
    if n<3: return None
    bi = by/bx
    w = 1.0/(sy**2/bx**2); w = w/np.sum(w)
    o = np.argsort(bi); cum = np.cumsum(w[o])
    b = bi[o[min(np.searchsorted(cum,0.5), n-1)]]
    boot=[]
    for _ in range(nboot):
        bxb = bx+np.random.normal(0,sx); bxb[bxb==0]=1e-10
        bib = (by+np.random.normal(0,sy))/bxb
        wb = 1.0/(sy**2/bxb**2); wb=wb/np.sum(wb)
        ob = np.argsort(bib); cb=np.cumsum(wb[ob])
        boot.append(bib[ob[min(np.searchsorted(cb,0.5),n-1)]])
    se = np.std(boot)
    p = 2*stats.norm.sf(abs(b/se)) if se>0 else 1.0
    return {'method':'Weighted Median','b':b,'se':se,'pval':p,'nsnp':n}

# ============================================================
# Reverse MR: AD → exposures
# ============================================================
def reverse_mr():
    log("\n"+"="*70); log("REVERSE MR: AD (Bellenguez) → each exposure"); log("="*70)
    cache_fn = f"{OUTDIR}/ad_tophits_cache.pkl"
    if os.path.exists(cache_fn):
        ad_tops = pickle.load(open(cache_fn,'rb'))
        log(f"  Loaded cached AD tophits: {len(ad_tops)} SNPs")
    else:
        log(f"  Fetching AD tophits ({AD_BELLENGUEZ})...")
        ad_tops = tophits(AD_BELLENGUEZ, 5e-8, 1)
        log(f"  AD tophits: {len(ad_tops)} SNPs")
        pickle.dump(ad_tops, open(cache_fn,'wb'))
    if len(ad_tops) < 5:
        log("  Not enough AD SNPs for reverse MR")
        return pd.DataFrame()
    ad_snps = ad_tops['rsid'].dropna().tolist()
    exp_data = pickle.load(open(f"{OUTDIR}/exposure_cache.pkl",'rb'))
    rows = []
    for exp_name, d in exp_data.items():
        gid = d['gid']
        cache_e = f"{OUTDIR}/reverse_{exp_name}_cache.pkl"
        if os.path.exists(cache_e):
            assoc = pickle.load(open(cache_e,'rb'))
        else:
            log(f"\n  [{exp_name}] fetch AD SNPs in {gid}...")
            assoc = associations(ad_snps, gid)
            pickle.dump(assoc, open(cache_e,'wb'))
        if len(assoc) < 3:
            log(f"  [{exp_name}] too few AD→exp SNPs ({len(assoc)})"); continue
        h = harmonize(ad_tops, assoc)
        if len(h) < 3:
            log(f"  [{exp_name}] harmonized {len(h)}"); continue
        bx = h['beta_exp'].values.astype(float); by = h['beta_out'].values.astype(float)
        sx = h['se_exp'].values.astype(float); sy = h['se_out'].values.astype(float)
        ok = np.isfinite(bx)&np.isfinite(by)&np.isfinite(sx)&np.isfinite(sy)&(sx>0)&(sy>0)
        bx,by,sx,sy = bx[ok],by[ok],sx[ok],sy[ok]
        if len(bx) < 3: continue
        for m in [mr_ivw(bx,by,sy), mr_egger(bx,by,sy), mr_wm(bx,by,sx,sy)]:
            if m is None: continue
            m['exposure'] = 'Alzheimer disease (AD)'
            m['outcome']  = exp_name
            m['outcome_id'] = gid
            rows.append(m)
        ivw = mr_ivw(bx,by,sy)
        log(f"  [{exp_name}] n={len(bx)}, IVW b={ivw['b']:.3f} SE={ivw['se']:.3f} P={ivw['pval']:.2e}")
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUTDIR}/11_reverse_MR_formal.csv", index=False)
    log(f"\n✓ Reverse MR saved ({len(df)} rows)")
    return df

# ============================================================
# MVMR: combine 3 exposures → AD
# ============================================================
def mvmr_ivw(BX, by, sy):
    """Multivariable IVW. BX: n_snp x k. by: n_snp. sy: n_snp (outcome SE)."""
    w = 1.0/(sy**2)
    Wd = np.diag(w)
    XtWX = BX.T @ Wd @ BX
    XtWY = BX.T @ Wd @ by
    try:
        beta = np.linalg.solve(XtWX, XtWY)
        cov = np.linalg.inv(XtWX)
        se = np.sqrt(np.diag(cov))
        p = 2*stats.norm.sf(np.abs(beta/se))
    except np.linalg.LinAlgError:
        beta = np.full(BX.shape[1], np.nan)
        se = beta.copy(); p = beta.copy()
    return beta, se, p

def run_mvmr_combo(combo_name, exp_names, exp_data, ad_assoc):
    """For a combo like ['Education','BMI','Smoking'], build joint instrument set,
       harmonize each exposure to its own effect, harmonize outcome, run MVMR IVW."""
    log(f"\n  MVMR [{combo_name}]: {exp_names}")
    # Collect all SNPs from all exposures
    all_snps = set()
    for e in exp_names:
        all_snps.update(exp_data[e]['snps']['rsid'].dropna().tolist())
    all_snps = sorted(all_snps)
    log(f"    union of top hits: {len(all_snps)}")
    # Get exposure effects on each SNP for each trait (need ALL SNPs for ALL exposures)
    exp_effects = {}
    for e in exp_names:
        gid = exp_data[e]['gid']
        cache_fn = f"{OUTDIR}/mvmr_{e}_all_cache.pkl"
        if os.path.exists(cache_fn):
            df = pickle.load(open(cache_fn,'rb'))
        else:
            log(f"    fetch {e} ({gid}) on {len(all_snps)} SNPs...")
            df = associations(all_snps, gid)
            pickle.dump(df, open(cache_fn,'wb'))
        exp_effects[e] = df.set_index('rsid') if len(df) else pd.DataFrame()
    # Outcome effects
    outcome = ad_assoc.set_index('rsid')
    # Build design matrix
    rows = []
    for snp in all_snps:
        if snp not in outcome.index: continue
        o = outcome.loc[snp]
        if isinstance(o, pd.DataFrame): o = o.iloc[0]
        ea_ref = o['ea']; nea_ref = o['nea']
        # Collect betas from each exposure harmonized to reference
        betas = []; ses = []
        ok = True
        for e in exp_names:
            if snp not in exp_effects[e].index: ok=False; break
            s = exp_effects[e].loc[snp]
            if isinstance(s, pd.DataFrame): s = s.iloc[0]
            if pd.isna(s.get('beta')) or pd.isna(s.get('se')) or s['se']==0: ok=False; break
            if s['ea']==ea_ref and s['nea']==nea_ref:
                b = s['beta']
            elif s['ea']==nea_ref and s['nea']==ea_ref:
                b = -s['beta']
            else:
                ok=False; break
            betas.append(b); ses.append(s['se'])
        if ok:
            rows.append({'snp':snp, 'betas':betas, 'ses':ses,
                         'beta_out':o['beta'], 'se_out':o['se']})
    if len(rows) < 3:
        log(f"    only {len(rows)} harmonized across all 3 exposures; skip")
        return None
    BX = np.array([r['betas'] for r in rows], dtype=float)
    by = np.array([r['beta_out'] for r in rows], dtype=float)
    sy = np.array([r['se_out'] for r in rows], dtype=float)
    # Remove NaN/zero SE
    ok = np.isfinite(by)&np.isfinite(sy)&(sy>0)&np.all(np.isfinite(BX), axis=1)
    BX, by, sy = BX[ok], by[ok], sy[ok]
    if len(by)<3: return None
    beta, se, p = mvmr_ivw(BX, by, sy)
    log(f"    n_SNPs={len(by)}")
    recs = []
    for i, e in enumerate(exp_names):
        recs.append({'model':combo_name,'exposure':e,'b':beta[i],'se':se[i],
                     'pval':p[i],'OR':np.exp(beta[i]),
                     'OR_lci95':np.exp(beta[i]-1.96*se[i]),
                     'OR_uci95':np.exp(beta[i]+1.96*se[i]),
                     'nsnp':len(by)})
        log(f"    [{e}] OR={np.exp(beta[i]):.3f} ({np.exp(beta[i]-1.96*se[i]):.3f}-{np.exp(beta[i]+1.96*se[i]):.3f}) P={p[i]:.2e}")
    return pd.DataFrame(recs)

def mvmr_all():
    log("\n"+"="*70); log("MVMR: joint modelling"); log("="*70)
    exp_data = pickle.load(open(f"{OUTDIR}/exposure_cache.pkl",'rb'))
    ad_assoc = pickle.load(open(f"{OUTDIR}/ad_bellenguez_cache.pkl",'rb'))
    combos = [
        ('Education+Smoking+BMI', ['Education','Smoking_Initiation','BMI']),
        ('Education+Alcohol+BMI', ['Education','Alcohol_drinks_week','BMI']),
        ('Education+SBP+LDL',      ['Education','SBP','LDL_cholesterol']),
    ]
    all_rows = []
    for cname, exps in combos:
        # Make sure all exposures have data
        if not all(e in exp_data for e in exps):
            log(f"  skip {cname}: missing exposure"); continue
        df = run_mvmr_combo(cname, exps, exp_data, ad_assoc)
        if df is not None:
            all_rows.append(df)
    if all_rows:
        out = pd.concat(all_rows, ignore_index=True)
        out.to_csv(f"{OUTDIR}/13_MVMR_results.csv", index=False)
        log(f"\n✓ MVMR saved ({len(out)} rows)")
        return out
    return pd.DataFrame()

if __name__ == "__main__":
    rev = reverse_mr()
    mv = mvmr_all()
    log("\nDone part 2.")
