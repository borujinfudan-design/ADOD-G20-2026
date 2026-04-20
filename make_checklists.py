# -*- coding: utf-8 -*-
"""Generate GATHER (18 items) and STROBE-MR (20 items) checklist PDFs with
item-by-item pointers to the locations in the manuscript where each item is
addressed.  Outputs:

    补充材料/GATHER_checklist.pdf
    补充材料/STROBE-MR_checklist.pdf
"""
from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                TableStyle, PageBreak)

OUT_DIR = Path("/Users/jinboru/Documents/pyplots/3. GBD/投稿最终版/13_正文图表_v2/补充材料")
OUT_DIR.mkdir(parents=True, exist_ok=True)

BODY = ParagraphStyle(
    'body', fontName='Helvetica', fontSize=8.5, leading=10.5,
    alignment=0, spaceAfter=0)
HEAD = ParagraphStyle(
    'head', fontName='Helvetica-Bold', fontSize=10.5, leading=13,
    spaceBefore=6, spaceAfter=3)
TITLE = ParagraphStyle(
    'title', fontName='Helvetica-Bold', fontSize=14, leading=17,
    spaceAfter=8, alignment=1)
SMALL = ParagraphStyle(
    'small', fontName='Helvetica-Oblique', fontSize=7.5, leading=9,
    spaceAfter=6, alignment=0)


def make_pdf(path: Path, title: str, subtitle: str, rows: list[list[str]],
             col_widths_mm=(12, 70, 90)) -> None:
    doc = SimpleDocTemplate(
        str(path), pagesize=A4,
        topMargin=14 * mm, bottomMargin=12 * mm,
        leftMargin=14 * mm, rightMargin=14 * mm,
        title=title, author='Authors of ADOD G20 manuscript')

    story = [Paragraph(title, TITLE), Paragraph(subtitle, SMALL)]
    header = [Paragraph('<b>#</b>', BODY),
              Paragraph('<b>Checklist item</b>', BODY),
              Paragraph('<b>Location / comment in the present manuscript</b>',
                        BODY)]
    tbl_rows = [header]
    for no, item, loc in rows:
        tbl_rows.append([
            Paragraph(no, BODY), Paragraph(item, BODY), Paragraph(loc, BODY)])

    col_widths = [w * mm for w in col_widths_mm]
    tbl = Table(tbl_rows, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e8eef7')),
        ('GRID',       (0, 0), (-1, -1), 0.4, colors.HexColor('#9bb2cf')),
        ('VALIGN',     (0, 0), (-1, -1), 'TOP'),
        ('LEFTPADDING',  (0, 0), (-1, -1), 3),
        ('RIGHTPADDING', (0, 0), (-1, -1), 3),
        ('TOPPADDING',   (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING',(0, 0), (-1, -1), 3),
    ]))
    story.append(tbl)
    doc.build(story)
    print(f"  → wrote {path.name}  ({path.stat().st_size/1024:.1f} KB)")


GATHER = [
    # Objectives and funding
    ("1",
     "Define the indicator(s), populations (age, sex, location, time), "
     "and time period(s) for which estimates were made.",
     "Abstract — Methods paragraph; Methods §Data sources. "
     "ADOD = GBD cause B.2.3; populations = 19 G20 sovereign members + "
     "IHME G20 aggregate; ages 40–44 to 95+ (twelve 5-year strata); "
     "sex = Both / Male / Female; period = 1990–2023 (observation) and "
     "2024–2050 (projection)."),
    ("2",
     "List the funding sources for the work.",
     "Declarations §Funding (to be completed by the corresponding author)."),
    # Data inputs
    ("3",
     "Describe how the data were identified and how they were accessed.",
     "Methods §Data sources; Declarations §Availability of data and materials. "
     "GBD 2023 downloaded 2024-09 from the IHME GBD Results Tool; an additional "
     "2001–2022 age-specific prevalence slice for 5 non-China countries was "
     "downloaded on 2026-04-20. WPP 2024 obtained from the UN DESA PPgp package. "
     "GWAS summary statistics retrieved from the IEU OpenGWAS API."),
    ("4",
     "Specify inclusion and exclusion criteria; identify ad-hoc exclusions.",
     "Methods §Data sources. Members = 19 G20 sovereign states (EU and AU "
     "excluded — see text for rationale). Six exemplar countries chosen to "
     "span the G20 SDI spectrum. Two Lancet factors (TBI, air pollution) and "
     "two others (social isolation, vision impairment) excluded from MR for "
     "lack of a suitable or instrument-producing GWAS."),
    ("5",
     "Provide information on all included data sources (reference, "
     "population represented, data collection method, years, sex/age range, "
     "diagnostic criteria, sample size).",
     "Methods §Data sources and Supplementary Table 1 (per-GWAS metadata for "
     "14 exposures + 2 AD outcomes: first author, year, OpenGWAS ID, ancestry, "
     "PMID, sample size, units). GBD hierarchy code B.2.3, WHO 2000 standard "
     "population weights."),
    ("6",
     "Identify and describe data inputs with potentially important biases.",
     "Methods §Data sources and Limitations (items 1, 2, 8). Partial UKB "
     "sample overlap quantified in Supplementary Table S12b. GBD LMIC "
     "diagnostic ascertainment heterogeneity flagged in Discussion §Limitations."),
    ("7",
     "Describe and give sources for data inputs that contribute to the "
     "analysis but were not synthesized as part of the study.",
     "UN WPP 2024 single-age populations (Methods §Data sources; "
     "Declarations §Availability of data and materials) — used as exogenous "
     "weights for crude₄₀₊ aggregation, age-standardisation cross-checks, "
     "and sex-stratified decomposition (S15)."),
    ("8",
     "Provide all data inputs in a machine-extractable file format, with "
     "relevant metadata; where data cannot be shared, provide a contact.",
     "Supplementary material contains raw and intermediate machine-readable "
     "CSVs: `alzheimer_gbd_g20_1990_2023.csv`, `gbd_total_data.csv`, "
     "`6countries_all_measures_available.csv`, and all `S*.csv` supplementary "
     "tables. GWAS summary statistics remain at OpenGWAS under the original "
     "PMID-linked license."),
    # Data analysis
    ("9",
     "Provide a conceptual overview of the data analysis method "
     "(diagram helpful).",
     "Background (last paragraph) outlines the three integrated frameworks "
     "(epidemiology, projection, causal MR); Figure 1–6 legends and Methods "
     "subsections map each step."),
    ("10",
     "Provide a detailed description of all steps of the analysis, including "
     "mathematical formulae (cleaning, pre-processing, adjustments, weighting, "
     "mathematical/statistical models).",
     "Methods §Trend, SDI and decomposition analyses (ASR, Joinpoint APC/AAPC, "
     "Spearman with Bonferroni α = 0.05/8, Das Gupta two- and three-factor "
     "formulae); Methods §Bayesian projection to 2050 (Prophet/ARIMA model "
     "specification, 2023-anchor correction, crude₄₀₊ aggregation, independent-"
     "normal PI propagation σ²_crude₄₀₊ = Σᵢ(wᵢ/W)² σᵢ²); Methods §Two-sample "
     "MR (IVW, MR-Egger, WM, MW mode, MR-RAPS, MR-PRESSO, Steiger, MVMR, "
     "mediation)."),
    ("11",
     "Describe how candidate models were evaluated and how the final "
     "model(s) were selected.",
     "Methods §Projection-model choice and upfront disclosure of PI "
     "calibration — Prophet chosen as point-forecast primary engine based on "
     "backtest MAPE; ARIMA designated as PI-calibrated sensitivity based on "
     "backtest 95 % CI coverage (Supplementary Tables S11, S16, S19). "
     "MVMR Sanderson–Windmeijer conditional F used to flag weak instruments "
     "(Supplementary Table S14)."),
    ("12",
     "Provide model-performance evaluation and relevant sensitivity analyses.",
     "Figure 4 primary backtest (720-cell 1990–2018→2019–2023); "
     "Supplementary Table S19 pre-pandemic 432-cell 1990–2016→2017–2019 "
     "sensitivity backtest; Supplementary Table S16 ARIMA vs Prophet "
     "head-to-head; Supplementary Table S17 Physical Activity P-threshold "
     "sensitivity; Supplementary Table S12b IVW overlap-bias upper bound."),
    ("13",
     "Describe methods for calculating uncertainty of estimates and "
     "enumerate sources accounted for and not accounted for.",
     "Joinpoint APC/AAPC 95 % CIs from Monte-Carlo permutation; Spearman R "
     "1 000-resample bootstrap 95 % CIs; polynomial 1 000-resample bootstrap "
     "95 % percentile bands; Prophet cell-level 95 % PIs propagated by "
     "independent-normal assumption (see Fig 5 caption); ARIMA 95 % CIs "
     "from AIC-selected order (Supplementary Table S16). Sources NOT "
     "accounted for: (i) potential positive correlation of cell residuals "
     "within country-measure (independence is conservative); (ii) "
     "demographic-projection uncertainty beyond 2023 age structure "
     "(explicitly fixed to 2023 WPP)."),
    ("14",
     "State how analyses account for data points with substantially "
     "different uncertainty intervals.",
     "Spearman tests use country-level ASRs and AAPCs without further "
     "weighting, with population-weighted sensitivity tests (S2b, S2d). "
     "wMAPE uses UN WPP 2024 population weights to down-weight low-rate "
     "young strata (40–44 y) where PE is otherwise amplified."),
    # Results and discussion
    ("15",
     "Provide published estimates in a machine-extractable file format.",
     "Supplementary Table S2 (full country × year × measure ASR and AAPC), "
     "S3 (Joinpoint APC), S9/S9b (decomposition), S10/S20 (projections) — "
     "all as CSV files in the supplementary material."),
    ("16",
     "Report quantitative uncertainty for estimates.",
     "95 % UI reported for every ASR (GBD 2023 native); 95 % CI for every "
     "Joinpoint APC/AAPC; 1 000-resample bootstrap 95 % CI for every "
     "Spearman R; 95 % PI for every Prophet cell and propagated aggregate; "
     "95 % CI for every MR IVW and sensitivity estimator."),
    ("17",
     "Interpret results in light of existing evidence; describe reasons for "
     "changes vs. earlier estimates.",
     "Discussion §Principal finding — comparison with Xu et al. 2025 "
     "(GBD 2021, 204 countries) and Ji et al. 2024 (SII/CIX). Discussion "
     "§Causal evidence — paradoxical protective MR directions reconciled "
     "with Nordestgaard 2017 (ref 23) and Larsson 2017 (ref 26). Methods "
     "§Trend explicitly notes that the earlier custom 19-country pooling "
     "was ≈ 8–10 % below IHME's official aggregate and has been replaced."),
    ("18",
     "Discuss limitations of the estimates, including modelling assumptions "
     "and data limitations that affect interpretation.",
     "Discussion §Strengths and limitations (eight-item limitations "
     "enumeration), including GBD LMIC ascertainment heterogeneity, "
     "European-only MR ancestry, Prophet PI under-coverage ≈ 40 %, MR "
     "paradoxical protective directions, conditional weak instruments, two "
     "Lancet factors without suitable GWAS, and formal UKB overlap-bias "
     "upper bound (Supplementary Table S12b)."),
]


STROBE_MR = [
    # Title and abstract
    ("1a",
     "Indicate Mendelian randomisation (MR) as the study's design in the "
     "title and/or the abstract.",
     "Title: \"… and Genetically Informed Risk Factor Prioritization\"; "
     "Abstract §Methods explicitly uses the term \"two-sample Mendelian "
     "randomization (MR)\"."),
    ("1b",
     "Provide an informative and balanced structured abstract.",
     "Structured abstract with Background / Methods / Results / Conclusions. "
     "MR results (3 Bonferroni-significant + 3 nominal) reported with "
     "effect sizes, 95 % CIs and P values."),
    # Introduction
    ("2",
     "Background/rationale — scientific background and explanation of "
     "why MR design is valuable here.",
     "Background §3 — positioning MR as a confounding-and-reverse-causation "
     "resistant alternative to observational risk-factor studies in dementia; "
     "citing Davey Smith & Hemani 2014 (ref 10), Davies 2018 (ref 11)."),
    ("3",
     "Objectives — state specific objectives, including pre-specified "
     "hypotheses.",
     "Background final paragraph: \"systematic two-sample MR analysis of 14 "
     "modifiable risk factors aligned with the 2024 Lancet Commission \" — "
     "14 exposures pre-specified; primary outcome Bellenguez 2022, "
     "replication FinnGen R10."),
    # Methods
    ("4",
     "Study design — report the study design early in the paper. "
     "Describe key elements of the study design early in the paper.",
     "Methods §Two-sample Mendelian randomization — two-sample design; "
     "primary: random-effects IVW; sensitivity: IVW-FE, MR-Egger, weighted "
     "median, weighted mode, MR-RAPS, MR-PRESSO; MVMR; mediation MR; reverse "
     "MR; FinnGen R10 replication."),
    ("5",
     "Data sources — describe the sources of exposure and outcome GWAS, "
     "including the population, study design, sample size and relevant "
     "characteristics.",
     "Methods §Data sources and Supplementary Table S1. 14 exposure GWAS "
     "from IEU OpenGWAS (European ancestry). Primary outcome Bellenguez "
     "2022 (111 326 cases / 677 663 controls, European); replication "
     "FinnGen R10 (6 489 cases / 170 730 controls)."),
    ("6",
     "Assumption 1 (relevance) — describe the approach to identify and "
     "report genetic variants that are robustly associated with exposures.",
     "Methods §Two-sample MR. Genome-wide significance P < 5 × 10⁻⁸ "
     "(alcohol: P < 5 × 10⁻⁶ to obtain ≥ 10 IVs; sensitivity S17); LD "
     "clumping r² < 0.001 / 10 000 kb / 1000 Genomes EUR; per-SNP F reported "
     "as instrument strength (Supplementary Table S6); all mean F 39–189, "
     "all min F ≥ 28.6."),
    ("7",
     "Assumption 2 (independence / exchangeability) — describe how the "
     "independence assumption is assessed; discuss remaining confounding.",
     "Methods §Two-sample MR and Discussion §Causal evidence. MR-Egger "
     "intercept tested for directional pleiotropy (Supplementary Table S12); "
     "MR-PRESSO global test and outlier correction; MVMR adjusts for "
     "education/smoking/BMI/alcohol/SBP/LDL (Supplementary Table S8)."),
    ("8",
     "Assumption 3 (exclusion restriction) — describe how the exclusion "
     "restriction is assessed (no pleiotropy).",
     "MR-Egger intercept test (directional pleiotropy; Supplementary Table "
     "S12); weighted-median and MR-RAPS consistent under partial invalidity; "
     "Steiger test confirms exposure→outcome direction (Supplementary Table "
     "S6); MR-PRESSO removes horizontal-pleiotropy outliers."),
    ("9",
     "Statistical methods — describe the statistical methods, including "
     "those for estimation, uncertainty, sensitivity analyses and subgroup "
     "analyses.",
     "Methods §Two-sample MR: IVW random-effects primary; IVW-FE, MR-Egger, "
     "weighted median, weighted mode, MR-RAPS, MR-PRESSO; Bonferroni α = "
     "0.05/14 = 3.57 × 10⁻³; Steiger; Cochran Q, I²; Sanderson–Windmeijer "
     "conditional F; two-step mediation MR with delta-method SE."),
    ("10",
     "Assessment of assumptions — describe any methods used to assess the "
     "validity of the underlying assumptions of MR.",
     "See items 6–8 above; formally tabulated in Supplementary Tables "
     "S6 (F, Steiger, PRESSO), S12 (Q, I², Egger intercept), S12b "
     "(IVW sample-overlap bias upper bound), S13 (leave-one-out), "
     "S14 (conditional F)."),
    ("11",
     "Additional analyses — describe any additional analyses (sensitivity, "
     "MVMR, mediation, cohort replication).",
     "Methods §Two-sample MR paragraphs 2–3. MVMR (3 models); two-step "
     "mediation MR; reverse MR; FinnGen R10 replication; LOO; physical "
     "activity P-threshold sensitivity (S17); IVW sample-overlap bound "
     "(S12b)."),
    # Results
    ("12",
     "Descriptive data — report the number of genetic variants and the "
     "F-statistics of the genetic instruments.",
     "Results §Mendelian randomization: \"All instruments were strong "
     "(mean F 39–189; no weak instruments)\"; per-exposure N SNPs reported "
     "in Figure 6 panels and Supplementary Table S6."),
    ("13",
     "Main results — report results for the primary analyses (including "
     "effect sizes and measures of uncertainty).",
     "Table 2 and Results §MR paragraph 2 — Bonferroni-significant BMI "
     "(OR 0.879, 95 % CI 0.824–0.938, P = 8.9 × 10⁻⁵), DBP (OR 0.984, "
     "P = 5.5 × 10⁻⁶), SBP (OR 0.993, P = 4.7 × 10⁻⁴); nominal HDL / "
     "smoking initiation / physical activity."),
    ("14",
     "Sensitivity analyses — report results from sensitivity analyses and "
     "indicate whether results are robust.",
     "Figure 6B cross-method concordance heatmap; Supplementary Table S6 "
     "MR-PRESSO corrected estimates; Supplementary Table S13 leave-one-out "
     "IVW; Supplementary Table S17 PA P-threshold reversal; Results §"
     "Heterogeneity, pleiotropy and sensitivity diagnostics."),
    ("15",
     "Additional-analysis results — report results from additional analyses "
     "such as MVMR, mediation, replication.",
     "Results §Reverse MR, multivariable MR and mediation. MVMR: BMI "
     "OR 0.898 (P = 4.9 × 10⁻⁵), smoking initiation OR 0.868 (P = 8.1 × "
     "10⁻⁴). Mediation: HDL explains 18.5 % of BMI's effect (P = 0.015). "
     "FinnGen R10 directional concordance: 5/14 exposures."),
    # Discussion
    ("16",
     "Key results — summarise the key results with reference to study "
     "objectives.",
     "Conclusions paragraph summarises Bonferroni-significant "
     "cardiometabolic-vascular axis (BMI, DBP, SBP), plus nominal "
     "lifestyle factors; MVMR confirms independence of BMI and smoking "
     "initiation; HDL partial mediation."),
    ("17",
     "Limitations — discuss limitations of the study, taking into account "
     "sources of potential bias or imprecision.",
     "Discussion §Strengths and limitations (items 2, 4, 5, 6, 7, 8): "
     "European-ancestry-only GWAS, paradoxical protective directions from "
     "selection/survival bias, non-robust LOO for smoking and PA, weak "
     "conditional F for alcohol/LDL-C, unmeasured exposures (TBI, air "
     "pollution, social isolation, vision), UKB–Bellenguez sample overlap "
     "formally bounded in S12b."),
    ("18",
     "Interpretation — give a cautious overall interpretation of results "
     "considering objectives, limitations, multiplicity of analyses, and "
     "other relevant evidence.",
     "Discussion §Causal evidence: MR estimates establish the causal "
     "relevance of cardiometabolic and lifestyle pathways for dementia, "
     "NOT the direction of effect at any single age; estimates should not "
     "guide individual clinical decisions. Generalisability to non-European "
     "populations is flagged in Limitations §2."),
    ("19",
     "Generalisability — discuss the generalisability of the study results "
     "(external validity).",
     "Discussion §Strengths and limitations (item 2); Discussion §Causal "
     "evidence and Discussion §Equity-aligned prevention roadmap — MR "
     "results valid for European-ancestry populations; non-European G20 "
     "members (China, India, Japan, South Africa, Mexico, Brazil, Türkiye, "
     "Saudi Arabia, Argentina, Indonesia, Korea) require ancestry-matched "
     "replication."),
    # Other information
    ("20",
     "Other information — sources of funding and other support; role of "
     "funders; conflict of interest; data and code sharing; ethical "
     "statements.",
     "Declarations §Funding (TBC); §Competing interests (none declared); "
     "§Availability of data and materials; §Code availability (GitHub + "
     "Zenodo DOI at acceptance); §Ethics approval and consent (public "
     "de-identified data; no ethics approval required)."),
]


def main():
    make_pdf(
        OUT_DIR / 'GATHER_checklist.pdf',
        "GATHER 18-item Reporting Checklist",
        "Guidelines for Accurate and Transparent Health Estimates Reporting "
        "(GATHER) — Stevens GA, et al. Lancet 2016;388:e19–e23. "
        "Completed for the GBD-epidemiological component of the present study "
        "(\"Health Inequities in Alzheimer's Disease and Other Dementias "
        "Across G20 Nations ...\").",
        GATHER)
    make_pdf(
        OUT_DIR / 'STROBE-MR_checklist.pdf',
        "STROBE-MR 20-item Reporting Checklist",
        "Strengthening the Reporting of Observational Studies in Epidemiology "
        "using Mendelian Randomization (STROBE-MR) — Skrivankova VW, et al. "
        "JAMA 2021;326:1614–1621. Completed for the Mendelian-randomization "
        "component (14 Lancet-aligned modifiable exposures against "
        "Bellenguez 2022 AD GWAS).",
        STROBE_MR)


if __name__ == '__main__':
    main()
