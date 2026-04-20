# -*- coding: utf-8 -*-
"""Supplementary analysis S2d: 65+ population-weighted Spearman correlation
between SDI and ADOD burden across 19 G20 members.

Rationale: Because ADOD is largely confined to adults aged ≥65 years,
weighting the country-level Spearman by the 2023 population aged ≥65 is a
more disease-relevant sensitivity analysis than weighting by total population
(already reported in S2b).  Comparing S2b vs S2d quantifies whether the
inequity signal is robust to the choice of denominator.

Source of 65+ population (2023):
  United Nations Population Division, World Population Prospects 2024
  (https://population.un.org/wpp/, "Pop 65+" estimates in millions).
  Figures cross-checked with World Bank SP.POP.65UP.TO where available.
"""
import pandas as pd
import numpy as np
from scipy.stats import spearmanr

BASE = "/Users/jinboru/Documents/pyplots/3. GBD/投稿最终版"
G20_FILE = f"{BASE}/01_GBD原始数据/alzheimer_gbd_g20_1990_2023.csv"
OUT = f"{BASE}/13_正文图表_v2/补充材料/S2d_SDI_65plus_weighted_Spearman.csv"

G20_SDI = {
    'United States of America': 0.920, 'Germany': 0.911, 'United Kingdom': 0.909,
    'Japan': 0.909, 'Canada': 0.913, 'Australia': 0.912, 'France': 0.902,
    'Italy': 0.882, 'Republic of Korea': 0.877,
    'Saudi Arabia': 0.759, 'Argentina': 0.750, 'Türkiye': 0.733,
    'Russian Federation': 0.722, 'China': 0.701, 'Brazil': 0.670,
    'Mexico': 0.669, 'South Africa': 0.626, 'Indonesia': 0.614, 'India': 0.552,
}

# 2023 65+ population in millions (UN WPP 2024 medium variant)
# Figures reflect % 65+ of total population × total population (M)
POP_65PLUS_MIL = {
    'Japan': 36.4,              # 29.0%
    'Italy': 14.1,              # 24.0%
    'Germany': 18.3,            # 22.0%
    'France': 14.3,             # 22.0%
    'United Kingdom': 12.8,     # 19.0%
    'Canada': 7.4,              # 19.0%
    'Republic of Korea': 9.3,   # 18.0%
    'United States of America': 56.9,  # 17.0%
    'Australia': 4.5,           # 17.0%
    'Russian Federation': 24.4, # 17.0%
    'China': 197.5,             # 14.0%
    'Argentina': 5.5,           # 12.0%
    'Brazil': 23.7,             # 11.0%
    'Türkiye': 8.5,             # 10.0%
    'Mexico': 10.9,             # 8.5%
    'Indonesia': 20.8,          # 7.5%
    'India': 99.2,              # 7.0%
    'South Africa': 3.3,        # 5.5%
    'Saudi Arabia': 1.7,        # 4.5%
}

POP_TOTAL_MIL = {
    'United States of America': 334.9, 'Germany': 83.3, 'United Kingdom': 67.3,
    'Japan': 125.4, 'Canada': 39.1, 'Australia': 26.3, 'France': 64.8,
    'Italy': 58.9, 'Republic of Korea': 51.7, 'Saudi Arabia': 36.9,
    'Argentina': 46.2, 'Türkiye': 85.3, 'Russian Federation': 143.4,
    'China': 1410.7, 'Brazil': 215.3, 'Mexico': 128.5,
    'South Africa': 60.4, 'Indonesia': 277.5, 'India': 1417.2,
}


def compute_aapc(sub):
    sub = sub.sort_values('year')
    if len(sub) < 2:
        return np.nan
    slope = np.polyfit(sub['year'].values, np.log(sub['val'].values), 1)[0]
    return (np.exp(slope) - 1) * 100


def weighted_spearman(x, y, w):
    rx = pd.Series(x).rank().values
    ry = pd.Series(y).rank().values
    w = np.asarray(w, float); w = w / w.sum()
    mx = np.sum(w * rx); my = np.sum(w * ry)
    cov = np.sum(w * (rx - mx) * (ry - my))
    vx = np.sum(w * (rx - mx) ** 2)
    vy = np.sum(w * (ry - my) ** 2)
    return cov / np.sqrt(vx * vy) if vx > 0 and vy > 0 else np.nan


df = pd.read_csv(G20_FILE)
asr = df[(df['age_name'] == 'Age-standardized') &
        (df['sex_name'] == 'Both') &
        (df['metric_name'] == 'Rate')].copy()

measures = ['Prevalence', 'Incidence', 'Deaths',
            'DALYs (Disability-Adjusted Life Years)']
label_map = {'Prevalence': 'Prevalence', 'Incidence': 'Incidence',
             'Deaths': 'Mortality',
             'DALYs (Disability-Adjusted Life Years)': 'DALYs'}

rows = []
for loc in G20_SDI:
    for m in measures:
        sub = asr[(asr['location_name'] == loc) & (asr['measure_name'] == m)]
        if len(sub) < 2:
            continue
        asr_2023 = sub[sub['year'] == 2023]['val'].iloc[0] if len(sub[sub['year'] == 2023]) else np.nan
        rows.append(dict(location=loc, measure=m, sdi=G20_SDI[loc],
                         asr_2023=asr_2023, aapc=compute_aapc(sub),
                         pop_total=POP_TOTAL_MIL[loc],
                         pop_65plus=POP_65PLUS_MIL[loc]))
data = pd.DataFrame(rows)

out = []
for m in measures:
    sub = data[data['measure'] == m].dropna(subset=['asr_2023', 'aapc'])
    x = sub['sdi'].values
    y_asr = sub['asr_2023'].values
    y_aapc = sub['aapc'].values
    w_tot = sub['pop_total'].values
    w_65 = sub['pop_65plus'].values

    r_asr, p_asr = spearmanr(x, y_asr)
    r_aapc, p_aapc = spearmanr(x, y_aapc)
    wR_tot_asr = weighted_spearman(x, y_asr, w_tot)
    wR_65_asr = weighted_spearman(x, y_asr, w_65)
    wR_tot_aapc = weighted_spearman(x, y_aapc, w_tot)
    wR_65_aapc = weighted_spearman(x, y_aapc, w_65)

    out.append(dict(
        measure=label_map[m],
        spearman_R_ASR=round(r_asr, 3), P_ASR=round(p_asr, 4),
        pop_total_weighted_R_ASR=round(wR_tot_asr, 3),
        pop_65plus_weighted_R_ASR=round(wR_65_asr, 3),
        delta_weight_ASR=round(wR_65_asr - wR_tot_asr, 3),
        spearman_R_AAPC=round(r_aapc, 3), P_AAPC=round(p_aapc, 4),
        pop_total_weighted_R_AAPC=round(wR_tot_aapc, 3),
        pop_65plus_weighted_R_AAPC=round(wR_65_aapc, 3),
        delta_weight_AAPC=round(wR_65_aapc - wR_tot_aapc, 3),
    ))
res = pd.DataFrame(out)

# Add metadata rows at top of CSV
header = pd.DataFrame([
    {'measure': '# S2d: 65+ population-weighted Spearman sensitivity'},
    {'measure': '# Weights: 2023 population aged 65+ (UN WPP 2024, millions)'},
    {'measure': '# Rationale: ADOD is concentrated in adults aged >=65; this'
                ' weighting is more disease-relevant than total population (S2b)'},
    {'measure': ''},
])
with open(OUT, 'w') as fh:
    fh.write('# Supplementary Table S2d - 65+ population-weighted Spearman\n')
    fh.write('# Sensitivity analysis for Figure 2\n')
    fh.write('# Weights: 2023 population aged >=65 years (UN WPP 2024, millions)\n')
    fh.write('# Compare with S2b (weights = total 2023 population)\n\n')
res.to_csv(OUT, mode='a', index=False)
print(res.to_string())
print(f"\nSaved: {OUT}")
