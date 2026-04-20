"""
B4 — Physical_activity at P < 5e-6 (relaxed threshold, as sensitivity)
B8 — Two-step mediation MR (BMI → T2D → AD; BMI → HDL → AD)
     Product-of-coefficients: indirect = b_X_M × b_M_Y
Requires: OpenGWAS API token
"""
import os, time, json, pickle, warnings, requests, numpy as np, pandas as pd
from scipy import stats
warnings.filterwarnings('ignore')

API = "https://api.opengwas.io/api"
TOKEN = os.environ.get("OPENGWAS_TOKEN",
    "eyJhbGciOiJSUzI1NiIsImtpZCI6ImFwaS1qd3QiLCJ0eXAiOiJKV1QifQ.eyJpc3MiOiJhcGkub3Blbmd3YXMuaW8iLCJhdWQiOiJhcGkub3Blbmd3YXMuaW8iLCJzdWIiOiJib3J1amluZnVkYW5AZ21haWwuY29tIiwiaWF0IjoxNzc2MDA0MDM4LCJleHAiOjE3NzcyMTM2Mzh9.uJgm8omJ0ur5D_q8dG1z4AG6e4nwPkvx1nspQjMAEDMvtGErEl7Mc8ztLET8hAtI3MB2Z-pDqrxcAfD7VRFLBypxGrVbvlZcH-BCDhMXdBBqWTzd-Tl4Ik2tpAuaQTRDoiJxxqhVmpFEpxaSCCyKOlN_FEzWVpOKE7WfkxcWvQ_JyIWKfKfY8aKfqPLLS0pz5DnqcwjVnnZLrIkUor0chiuJ-KouwW_maR2fEc3DFjtsLhNZ-Rfs-UYIqxhrjucWK92YK_jh9Og-5RhFwk0eh_nTPuSLpUdT_QxsOcIGhKdLCNbs9S7ECLh17a5AWm6uxnbJe4knvDB0jlMlTNJXRw")
HDR = {"Content-Type":"application/json","Authorization":f"Bearer {TOKEN}"}

ROOT = "/Users/jinboru/Documents/pyplots/3. GBD/投稿最终版"
CACHE = "/Users/jinboru/Documents/pyplots/3. GBD/MR_v3_Bellenguez_output"
OUT = f"{ROOT}/13_正文图表_v2/补充材料"

# GWAS IDs (from S1)
GWAS = {
    'Physical_activity': 'ukb-b-4710',
    'Alcohol_drinks_week':'ieu-b-73',
    'BMI':                'ieu-b-40',
    'Diabetes_T2D':       'ebi-a-GCST006867',
    'HDL_cholesterol':    'ieu-b-109',
    'AD_Bellenguez':      'ebi-a-GCST90027158',
}

def tophits(gwas_id, pval=5e-8, clump=1, r2=0.001, kb=10000):
    r = requests.post(f"{API}/tophits", headers=HDR, timeout=180, json={
        'id':[gwas_id],'pval':pval,'clump':clump,'r2':r2,'kb':kb,'force_server':1})
    r.raise_for_status()
    return pd.DataFrame(r.json())

def assoc(snps, gwas_id):
    # Chunked
    all_rows = []
    B = 100
    for i in range(0, len(snps), B):
        chunk = snps[i:i+B]
        r = requests.post(f"{API}/associations", headers=HDR, timeout=180, json={
            'variant': chunk, 'id': [gwas_id]})
        r.raise_for_status()
        all_rows.extend(r.json())
        time.sleep(0.1)
    return pd.DataFrame(all_rows)

def ivw(b_x, se_x, b_o, se_o):
    per = b_o / b_x
    se_per = se_o / np.abs(b_x)
    w = 1.0 / se_per**2
    b = (w*per).sum() / w.sum()
    se_fe = 1.0/np.sqrt(w.sum())
    Q = (w*(per-b)**2).sum()
    df = len(b_x)-1
    I2 = max(0,(Q-df)/Q)*100 if Q>0 else 0
    tau2 = max(0,(Q-df)/(w.sum()-(w**2).sum()/w.sum()))
    w_re = 1.0/(se_per**2 + tau2)
    b_re = (w_re*per).sum()/w_re.sum()
    se_re = 1.0/np.sqrt(w_re.sum())
    p = 2*(1-stats.norm.cdf(abs(b_re/se_re)))
    return dict(b=b_re, se=se_re, p=p, nsnp=len(b_x), Q=Q, I2=I2)

def harmonize(exp, out):
    exp = exp.set_index('rsid')
    out = out.rename(columns={'ea':'ea_o','nea':'nea_o','beta':'b_o','se':'se_o','p':'p_o'})
    # Handle both 'rsid' and 'name' as the key
    if 'rsid' in out.columns:
        out = out.set_index('rsid')
    elif 'name' in out.columns:
        out = out.set_index('name')
    m = exp.join(out[['ea_o','nea_o','b_o','se_o']], how='inner')
    flip = (m['ea']==m['nea_o']) & (m['nea']==m['ea_o'])
    m.loc[flip,'b_o'] = -m.loc[flip,'b_o']
    keep = ((m['ea']==m['ea_o']) & (m['nea']==m['nea_o'])) | flip
    m = m[keep]
    # drop palindromic ambiguous
    palin = (m['ea'].isin(['A','T']) & m['nea'].isin(['A','T'])) | \
            (m['ea'].isin(['C','G']) & m['nea'].isin(['C','G']))
    amb = palin & m['eaf'].between(0.42,0.58)
    m = m[~amb]
    return m.rename(columns={'beta':'b_x','se':'se_x'})


def run_uvmr(exp_df, gwas_out, label_out):
    """Univariable MR wrapper."""
    out = assoc(exp_df['rsid'].tolist(), gwas_out)
    h = harmonize(exp_df, out)
    if len(h)<3:
        return dict(error='too few SNPs', nsnp=len(h))
    r = ivw(h['b_x'].values, h['se_x'].values, h['b_o'].values, h['se_o'].values)
    r['outcome'] = label_out
    r['snps_used'] = len(h)
    return r


def b4_pa_5e6():
    print("\n=== B4: Physical_activity tophits at P<5e-6 ===")
    cache_file = f"{CACHE}/pa_5e6_tophits.pkl"
    if os.path.exists(cache_file):
        snps = pd.read_pickle(cache_file)
        print(f"  loaded from cache: {len(snps)} SNPs")
    else:
        snps = tophits(GWAS['Physical_activity'], pval=5e-6)
        snps.to_pickle(cache_file)
        print(f"  fetched: {len(snps)} SNPs")
    # Extract AD associations
    ad_file = f"{CACHE}/pa_5e6_to_ad.pkl"
    if os.path.exists(ad_file):
        ad_ass = pd.read_pickle(ad_file)
    else:
        ad_ass = assoc(snps['rsid'].tolist(), GWAS['AD_Bellenguez'])
        ad_ass.to_pickle(ad_file)
    print(f"  AD assoc obtained: {len(ad_ass)}")
    h = harmonize(snps, ad_ass)
    print(f"  Harmonized: {len(h)} SNPs")
    r = ivw(h['b_x'].values, h['se_x'].values, h['b_o'].values, h['se_o'].values)
    r['OR'] = float(np.exp(r['b'])); r['OR_lci95']=float(np.exp(r['b']-1.96*r['se']))
    r['OR_uci95'] = float(np.exp(r['b']+1.96*r['se']))
    print(f"  PA(5e-6) → AD IVW: OR={r['OR']:.3f} ({r['OR_lci95']:.3f}-{r['OR_uci95']:.3f})  P={r['p']:.3g}  nsnp={r['nsnp']}  I²={r['I2']:.1f}%")
    return r


def b8_mediation():
    print("\n=== B8: Two-step mediation MR ===")
    with open(f"{CACHE}/exposure_cache.pkl","rb") as fh:
        exp_cache = pickle.load(fh)
    results = []
    for (X, M, M_gwas) in [('BMI','T2D','Diabetes_T2D'),
                           ('BMI','HDL','HDL_cholesterol')]:
        print(f"\n  Path: {X} → {M} → AD")
        # Step 1: X tophits (already cached)
        bmi_snps = exp_cache[X]['snps']
        # Step 1a: b_X_M (BMI → T2D/HDL)
        cache_file = f"{CACHE}/{X}_to_{M_gwas}.pkl"
        if os.path.exists(cache_file):
            m_ass = pd.read_pickle(cache_file)
        else:
            m_ass = assoc(bmi_snps['rsid'].tolist(), GWAS[M_gwas])
            m_ass.to_pickle(cache_file)
        h_xm = harmonize(bmi_snps, m_ass)
        r_xm = ivw(h_xm['b_x'].values, h_xm['se_x'].values,
                   h_xm['b_o'].values, h_xm['se_o'].values)
        print(f"    [Step 1] {X} → {M}: b={r_xm['b']:.3f} SE={r_xm['se']:.3f} P={r_xm['p']:.3g} nsnp={r_xm['nsnp']}")

        # Step 2: b_M_Y from existing MR results (mediator → AD)
        s4 = pd.read_csv(f"{OUT}/S4_MR_all_methods_Bellenguez.csv")
        s4i = s4[(s4['method']=='IVW') & (s4['trait']==
                  ('Diabetes_T2D' if M=='T2D' else 'HDL_cholesterol'))]
        b_my, se_my = float(s4i['b']), float(s4i['se'])
        p_my = float(s4i['pval'])
        print(f"    [Step 2] {M} → AD: b={b_my:.3f} SE={se_my:.3f} P={p_my:.3g}")

        # Step 3: X → AD total (from S4)
        s4xy = s4[(s4['method']=='IVW') & (s4['trait']=='BMI')]
        b_xy = float(s4xy['b']); se_xy = float(s4xy['se'])
        print(f"    [Step 3] {X} → AD total: b={b_xy:.3f} SE={se_xy:.3f}")

        # Indirect (product-of-coefficients): b_ind = b_xm × b_my
        b_ind = r_xm['b'] * b_my
        # Delta-method SE
        se_ind = np.sqrt((r_xm['b']**2 * se_my**2) + (b_my**2 * r_xm['se']**2))
        z_ind = b_ind / se_ind
        p_ind = 2*(1 - stats.norm.cdf(abs(z_ind)))
        # Proportion mediated
        prop = b_ind / b_xy
        print(f"    >>> Indirect (X→M→Y): b={b_ind:.4f} SE={se_ind:.4f} P={p_ind:.3g}")
        print(f"    >>> Proportion mediated: {prop*100:.1f}%")
        results.append(dict(
            mediator=M, nsnp_XM=r_xm['nsnp'],
            b_XM=r_xm['b'], se_XM=r_xm['se'], p_XM=r_xm['p'],
            b_MY=b_my, se_MY=se_my, p_MY=p_my,
            b_XY_total=b_xy, se_XY_total=se_xy,
            b_indirect=b_ind, se_indirect=se_ind, p_indirect=p_ind,
            prop_mediated=prop))
    return pd.DataFrame(results)


def main():
    rows_b4 = []
    try:
        r = b4_pa_5e6()
        rows_b4.append({
            'analysis':'Physical_activity_5e-6_→_AD_Bellenguez',
            'nsnp': r['nsnp'], 'OR':r['OR'],
            'OR_lci95':r['OR_lci95'],'OR_uci95':r['OR_uci95'],
            'P':r['p'], 'I2_pct':r['I2'],
            'compare_5e-8':'5e-8: nsnp=15 OR=0.8015 (0.70-0.91) P=2.5e-3'})
    except Exception as e:
        print(f"  B4 error: {e}")
        rows_b4.append({'analysis':'B4','error':str(e)})
    pd.DataFrame(rows_b4).to_csv(f"{OUT}/S17_PA_pvalue_sensitivity.csv", index=False)
    print(f"Wrote: {OUT}/S17_PA_pvalue_sensitivity.csv")

    try:
        med_df = b8_mediation()
        med_df.to_csv(f"{OUT}/S18_Mediation_MR.csv", index=False)
        print(f"\nWrote: {OUT}/S18_Mediation_MR.csv")
        print(med_df.to_string(index=False))
    except Exception as e:
        print(f"  B8 error: {e}")
        import traceback; traceback.print_exc()


if __name__ == '__main__':
    main()
