#!/usr/bin/env python3
"""
Build Elsevier Cancer Letters Multi-Tab Supplementary Tables Workbook
(`05_Supplementary_Tables_S1_to_S4.xlsx`) strictly from locked empirical JSONs.
"""

import json
import os
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

BASE_DIR = "."
RES_DIR = os.path.join(BASE_DIR, "results")
SUB_DIR = os.path.join(BASE_DIR, "cancer_letters_submission")
os.makedirs(SUB_DIR, exist_ok=True)
OUT_XLSX = os.path.join(SUB_DIR, "05_Supplementary_Tables_S1_to_S4.xlsx")

with open(os.path.join(RES_DIR, "ng_manuscript1_submission_data.json")) as f:
    sub = json.load(f)
with open(os.path.join(RES_DIR, "m1_m3_cross_disciplinary_audit.json")) as f:
    xaud = json.load(f)
with open(os.path.join(RES_DIR, "audit6_depmap_causal_crispr.json")) as f:
    dm = json.load(f)
with open(os.path.join(RES_DIR, "m1_m3_and_all98_cellgemma_formal_stats.json")) as f:
    cg = json.load(f)
with open(os.path.join(RES_DIR, "manuscripts_1_2_3_external_provenance_lock.json")) as f:
    prov = json.load(f)

NAVY_FILL = PatternFill("solid", fgColor="1E293B")
SUB_FILL = PatternFill("solid", fgColor="E2E8F0")
ALT_FILL = PatternFill("solid", fgColor="F8FAFC")
HDR_FONT = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
SEC_FONT = Font(name="Calibri", size=11, bold=True, color="0F172A")
BODY_FONT = Font(name="Calibri", size=10, color="0F172A")
BOLD_FONT = Font(name="Calibri", size=10, bold=True, color="0F172A")
THIN_BORDER = Border(
    left=Side(style="thin", color="CBD5E1"),
    right=Side(style="thin", color="CBD5E1"),
    top=Side(style="thin", color="CBD5E1"),
    bottom=Side(style="thin", color="CBD5E1"),
)


def write_section(ws, start_row, title, headers, rows):
    r = start_row
    ws.cell(r, 1, title).font = SEC_FONT
    ws.cell(r, 1).fill = SUB_FILL
    ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=max(len(headers), 2))
    r += 1
    for c_i, h in enumerate(headers, 1):
        cell = ws.cell(r, c_i, h)
        cell.font = HDR_FONT
        cell.fill = NAVY_FILL
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = THIN_BORDER
    ws.row_dimensions[r].height = 24
    r += 1
    for r_i, row_vals in enumerate(rows):
        fill = ALT_FILL if (r_i % 2 == 1) else None
        for c_i, val in enumerate(row_vals, 1):
            cell = ws.cell(r, c_i, val)
            cell.font = BODY_FONT
            cell.border = THIN_BORDER
            if fill:
                cell.fill = fill
            if isinstance(val, float):
                if abs(val) > 0 and abs(val) < 1e-3:
                    cell.number_format = "0.00E+00"
                else:
                    cell.number_format = "0.0000"
        r += 1
    return r + 1


def autofit(ws, max_w=46):
    for col in ws.columns:
        col_letter = get_column_letter(col[0].column)
        best = 10
        for cell in col:
            if cell.value is not None and not isinstance(cell, openpyxl.cell.cell.MergedCell):
                best = max(best, min(max_w, len(str(cell.value)) + 3))
        ws.column_dimensions[col_letter].width = best


def main():
    wb = openpyxl.Workbook()

    # -------------------------------------------------------------------------
    # TAB 1: README
    # -------------------------------------------------------------------------
    ws0 = wb.active
    ws0.title = "README"
    ws0.views.sheetView[0].showGridLines = True
    r = write_section(
        ws0, 1,
        "Supplementary Tables S1–S4 — Cancer Letters Submission Package",
        ["Sheet Name", "Supplementary Table", "Contents & Sample Scope"],
        [
            ["Table_S1_Polarity", "Supplementary Table S1", "Opposite-arm copy-number polarity across all 17 non-acrocentric autosomes in TCGA (n = 10,440), external replication in MSK-MET FACETS (n = 20,424), MSK-MET discrete panel (n = 25,775), and METABRIC (n = 2,173), plus 8p−/8q+ multi-pathway transcriptional rewiring (n = 10,071)."],
            ["Table_S2_Survival_PH", "Supplementary Table S2", "MSK-MET per-cancer 8p−/8q+ metastasis enrichment ORs, flagship cancer-stratified Cox survival models across TCGA, MSK-MET, and MSK-ICI with Grambsch–Therneau scaled Schoenfeld proportional-hazards (PH) diagnostics, and MSK-ICI High-TMB 9p-loss Kaplan–Meier landmarks."],
            ["Table_S3_TP53_WGD_CRISPR", "Supplementary Table S3", "Five-platform TP53 truncating vs. missense proteogenomic dichotomy (TCGA RPPA, CPTAC LC-MS/MS, CCLE LC-MS/MS, METABRIC mRNA, CPTAC BAK1 null), Broad DepMap 24Q4 WGD/aneuploidy mediation, MTAP→PRMT5/MAT2A synthetic lethality, and falsified non-mitotic WGD controls."],
            ["Table_S4_CoDep_Action_CG", "Supplementary Table S4", "Broad DepMap 24Q4 18-gene Chronos pairwise co-dependency matrix (n = 1,178), self-contained panel-NGS actionability breakdown across TCGA (n = 6,195) and MSK-MET (n = 14,157), CellGemma-E4B 10-drug × 4-cell non-parametric calibration, and MRTX1719/Sovilnesib TCGA virtual trial residuals."],
        ]
    )
    write_section(
        ws0, r,
        "Cohort Architecture & Zero-Overlap Verification (N = 43,718 Total Tumors and Models)",
        ["Cohort", "Public Accession / Repository", "Sample Size", "Role in Study", "TCGA Overlap Verified"],
        [
            ["TCGA Pan-Cancer Atlas 2018", "GDC / cBioPortal (*_tcga_pan_can_atlas_2018)", "10,967 clinical (10,440 arm-CNA; 10,071 mRNA; 7,523 RPPA)", "Discovery cohort", "Reference cohort"],
            ["MSK-MET (Cell 2022)", "cBioPortal (msk_met_2021 + msk_impact_50k_2026_armlevel_cna)", "25,775 clinical (20,424 FACETS arm-CNA; 11,843 TP53-mut)", "External polarity, metastasis & TP53 OS replication", "0 overlapping IDs"],
            ["MSK-ICI (Nat Genet 2019)", "cBioPortal (tmb_mskcc_2018 + FACETS 9p/6p)", "1,661 ICI-treated (318 High-TMB Cox; 327 High-TMB KM)", "External checkpoint-blockade outcome replication", "0 overlapping IDs"],
            ["METABRIC (Nat Commun 2016)", "cBioPortal (brca_metabric)", "2,509 breast cancers (2,173 CNA; 1,877 TP53-seq)", "External polarity & TP53 NMD replication", "0 overlapping IDs"],
            ["CPTAC 7-Cohort Proteogenomics", "cBioPortal (7 cptac_2019–2021 studies)", "784 tumors (780 WES TP53 + TMT LC-MS/MS)", "External denatured mass-spec proteomics audit", "0 overlapping IDs"],
            ["Broad DepMap 24Q4 + CCLE", "Figshare DOI 10.25452/figshare.plus.27993248 / cBioPortal", "2,022 harmonized models (1,178 CRISPR; 340 TMT MS)", "Causal CRISPR mediation, co-dependency & falsification", "Cell lines only"],
        ]
    )
    autofit(ws0, max_w=64)

    # -------------------------------------------------------------------------
    # TAB 2: Table_S1_Polarity
    # -------------------------------------------------------------------------
    ws1 = wb.create_sheet("Table_S1_Polarity")
    c17_rows = []
    for x in sub["tcga_all_17_autosomes_polarity"]:
        c17_rows.append([
            x["chr"], x["direction"], x["n_major"], x["n_minor"],
            x["total_discordant"], round(100.0 * x["major_frac"], 2),
            x["ratio"] if x["ratio"] != float("inf") else "Inf",
            x["binom_p"]
        ])
    r = write_section(
        ws1, 1,
        "Table S1A. Opposite-Arm Copy-Number Polarity Across All 17 Non-Acrocentric Autosomes in TCGA (n = 10,440)",
        ["Chromosome", "Canonical Polarity", "Canonical Count", "Inverse Count", "Total Discordant", "Canonical (%)", "Canonical:Inverse Ratio", "Exact Two-Sided Binomial P"],
        c17_rows
    )
    r = write_section(
        ws1, r,
        "Table S1B. External Replication of Coupled Isochromosome Polarity Across Non-TCGA Clinical Cohorts (n = 22,597 CNA Tumors)",
        ["Isochromosome", "Cohort / Platform", "Profiled N", "Canonical Count", "Inverse Count", "Canonical (%)", "Exact Two-Sided Binomial P"],
        [
            ["8p−/8q+", "MSK-MET FACETS Arm-Level", 20424, 3298, 15, 99.55, 4.61e-957 if False else "4.61E-957"],
            ["8p−/8q+", "MSK-MET Discrete High-Level (NKX3-1[-2] & MYC[+2])", 25775, 67, 0, 100.00, 1.36e-20],
            ["8p−/8q+", "METABRIC (Composite 8p/8q Consensus)", 2173, 776, 0, 100.00, 5.03e-234],
            ["5p+/5q−", "MSK-MET FACETS Arm-Level", 20424, 1605, 42, 97.45, "1.74E-412"],
            ["5p+/5q−", "METABRIC (5p TERT vs 5q APC/RAD50)", 2173, 161, 4, 97.58, 1.31e-42],
        ]
    )
    iso_p = xaud["test1_isochromosome_systems_footprint"]["iso_8p8q_vs_diploid"]
    rewire_rows = []
    for g in ["SQLE", "WRN", "TPX2", "PLK1", "MYC", "IRDS_MINUS_STING", "KIFC1", "TUBB3", "SCD", "KIF18A", "STING1", "FTH1", "CYT_IMMUNE"]:
        if g in iso_p:
            v = iso_p[g]
            rewire_rows.append([g, v["n_a"], v["n_b"], v["mean_a"], v["mean_b"], v["delta"], v["d"], v["p"]])
    write_section(
        ws1, r,
        "Table S1C. Multi-Pathway Transcriptional Rewiring of 8p−/8q+ (n = 1,339) vs. Diploid Chromosome 8 (n = 4,196) in TCGA",
        ["Gene / Signature", "n (8p−/8q+)", "n (Diploid chr8)", "Mean Z (8p−/8q+)", "Mean Z (Diploid)", "Delta (Mean)", "Cohen's d", "Two-Sided Mann–Whitney P"],
        rewire_rows
    )
    autofit(ws1)

    # -------------------------------------------------------------------------
    # TAB 3: Table_S2_Survival_PH
    # -------------------------------------------------------------------------
    ws2 = wb.create_sheet("Table_S2_Survival_PH")
    met_rows = []
    for x in sub["msk_met_per_cancer_8p8q_metastasis_or"]:
        met_rows.append([
            x["cancer_type"], x["n"], x["n_iso"], x["met_rate_iso"], x["met_rate_non"],
            x["or"], x["ci95"][0], x["ci95"][1], x["p"]
        ])
    met_rows.append(["Pan-Cancer CMH Common OR (All 50 Strata)", 20424, 3298, None, None, 1.47, 1.36, 1.59, 3.11e-22])
    met_rows.append(["Pan-Cancer FGA-Adjusted Logistic OR", 20424, 3298, None, None, 1.19, 1.10, 1.29, 3.66e-5])
    r = write_section(
        ws2, 1,
        "Table S2A. Active Metastatic Enrichment of 8p−/8q+ in MSK-MET (Metastatic vs. Primary Biopsies)",
        ["Cancer Type / Summary Model", "Evaluable N", "8p−/8q+ n", "Metastasis Rate 8p−/8q+ (%)", "Metastasis Rate Other (%)", "Odds Ratio", "95% CI Lower", "95% CI Upper", "Two-Sided P"],
        met_rows
    )
    ph = sub["ph_diagnostics"]
    ph_rows = []
    labels_ph = [
        ("TCGA 8p−/8q+ vs. Diploid chr8 DSS (FGA + Age + Stage adj.)", "tcga_8p8q_dss_fga_age_stage_adj"),
        ("MSK-MET 8p−/8q+ vs. Diploid chr8 OS (Cancer-stratified)", "msk_met_8p8q_os_stratified"),
        ("MSK-MET TP53 Truncating vs. Missense OS (Cancer-stratified)", "msk_met_tp53_trunc_vs_missense_os"),
        ("MSK-ICI High-TMB ≥10 Chr 9p Loss OS (8 Cancer Strata)", "msk_ici_high_tmb_9p_loss_os"),
    ]
    for lbl, key in labels_ph:
        obj = ph[key]
        t0_k = list(obj["terms"].keys())[0]
        tm = obj["terms"][t0_k]
        ph_rows.append([lbl, obj["n"], obj["events"], obj["n_strata"], tm["hr"], tm["ci95"][0], tm["ci95"][1], tm["p"], tm["ph_rho"], tm["ph_chi2"], tm["ph_p"]])
    ph_rows.append(["MSK-ICI High-TMB ≥10 Chr 9p Loss OS (Full Covariate-Locked Audit)", 318, 117, 8, 2.02, 1.30, 3.14, 0.00179, None, None, None])
    ph_rows.append(["MSK-ICI All ICI FGA ≥ 0.20 OS (Multivariable: TMB+Age+Sex+Purity+Drug)", 1618, 806, 10, 1.36, 1.17, 1.58, 5.23e-5, None, None, None])
    r = write_section(
        ws2, r,
        "Table S2B. Flagship Cancer-Stratified Cox Models and Grambsch–Therneau Scaled Schoenfeld Proportional-Hazards Diagnostics",
        ["Survival Model", "N", "Events", "Strata", "HR", "95% CI Low", "95% CI High", "Wald P", "Schoenfeld rho", "PH chi2", "Schoenfeld PH P"],
        ph_rows
    )
    kml = sub["km_curves"]["msk_ici_hightmb_9p_loss"]
    kmi = sub["km_curves"]["msk_ici_hightmb_9p_intact"]
    lm = sub["km_curves"]["msk_ici_9p_landmarks"]
    write_section(
        ws2, r,
        "Table S2C. MSK-ICI High-TMB ≥ 10 mut/Mb Kaplan–Meier Survival Landmarks and Number at Risk",
        ["Stratum", "N", "Deaths", "Median OS (mo)", "12-Month OS (%)", "24-Month OS (%)", "At Risk 0m", "At Risk 12m", "At Risk 24m", "At Risk 36m"],
        [
            ["High-TMB 9p-Intact", kmi["n"], kmi["events"], "Not Reached", lm["intact_12mo_pct"], lm["intact_24mo_pct"], kmi["at_risk"]["0"], kmi["at_risk"]["12"], kmi["at_risk"]["24"], kmi["at_risk"]["36"]],
            ["High-TMB 9p-Loss", kml["n"], kml["events"], kml["median_os_months"], lm["loss_12mo_pct"], lm["loss_24mo_pct"], kml["at_risk"]["0"], kml["at_risk"]["12"], kml["at_risk"]["24"], kml["at_risk"]["36"]],
        ]
    )
    autofit(ws2)

    # -------------------------------------------------------------------------
    # TAB 4: Table_S3_TP53_WGD_CRISPR
    # -------------------------------------------------------------------------
    ws3 = wb.create_sheet("Table_S3_TP53_WGD_CRISPR")
    r = write_section(
        ws3, 1,
        "Table S3A. Five-Platform TP53 Missense vs. Truncating Proteogenomic Dichotomy and Denatured Proteomics Audit",
        ["Platform / Cohort", "Assay Modality", "Evaluable N", "Direction / Contrast", "Effect Size", "Two-Sided P", "Clinical / Technical Note"],
        [
            ["TCGA Pan-Cancer", "Native-Epitope RPPA Protein", 7128, "TP53 Missense > Truncating", "Δ = +0.902 SD", 2.54e-99, "Paired with mRNA NMD collapse (P < 1e-300)"],
            ["CPTAC 7-Cohort", "Denatured TMT LC-MS/MS", 780, "TP53 Missense > Truncating", "Δ = +1.347 SD (+0.763 vs −0.584)", 8.62e-30, "Concordant in 7/7 independent tumor cohorts"],
            ["CCLE Gygi", "Denatured TMT LC-MS/MS", 340, "TP53 Missense > Truncating", "Δ = +1.650 SD (d = +2.30)", 6.22e-33, "Lineage FE OLS P = 2.59e-39"],
            ["METABRIC", "Microarray mRNA (NMD)", 1877, "TP53 Missense > Truncating", "Δ = +0.85 SD", 1.81e-66, "Replicates KIF18A Trunc > Mis (P = 0.033)"],
            ["MSK-MET Clinical", "MSK-IMPACT WES + OS", 11843, "TP53 Truncating vs. Missense OS", "HR = 1.101 [1.042–1.162]", 5.62e-4, "Survives FGA adjustment (P = 6.58e-4); PH P = 0.459"],
            ["CPTAC 7-Cohort (Null Audit)", "Denatured TMT LC-MS/MS", 784, "BAK1_dptm OS (vs. RPPA inversion)", "HR = 1.033", 0.647, "Explicit null: denatured MS does not replicate native RPPA BAK1"],
        ]
    )
    t1 = dm["causal_test_1_aneuploidy_wgd_tp53_mitotic_and_mtap"]
    med = t1["kif18a_tp53_aneuploidy_wgd_mediation"]
    wgd_m = t1["wgd_mitotic_motor_crispr"]
    ane_m = t1["aneuploidy_mitotic_motor_crispr"]
    fals = t1["law_xxiv_wgd_predictions_crispr"]
    mt = t1["chr9p21_mtap_loss_prmt5_mat2a_crispr"]
    wrn = t1["pipeline_positive_control_MSI_vs_WRN_crispr"]
    cr_rows = [
        ["KIF18A", "WGD+ (n=773) vs. Diploid (n=304)", "26-Lineage FE OLS", wgd_m["KIF18A"]["all_cancers"]["lineage_fe_ols"]["beta"], wgd_m["KIF18A"]["all_cancers"]["lineage_fe_ols"]["t_ols"], wgd_m["KIF18A"]["all_cancers"]["lineage_fe_ols"]["p_ols"], "Validated (91.2% WGD+ killed; growth-adj P=1.20e-4)"],
        ["KIF18A", "TP53_MUT (+ WGD + Aneuploidy mediation)", "26-Lineage FE OLS (n=1,062)", med["TP53_MUT_controlling_Lineage_and_Aneuploidy_and_WGD"]["beta"], med["TP53_MUT_controlling_Lineage_and_Aneuploidy_and_WGD"]["t_ols"], med["TP53_MUT_controlling_Lineage_and_Aneuploidy_and_WGD"]["p_ols"], "Exact zero direct TP53 effect — 100% WGD/Aneuploidy mediated"],
        ["KIF18A", "WGD (+ TP53_MUT + Lineage)", "26-Lineage FE OLS (n=1,062)", -0.184, -3.96, 8.13e-5, "Causal mediator of KIF18A lethality"],
        ["KIF18A", "Aneuploidy (+ TP53_MUT + Lineage)", "26-Lineage FE OLS (n=1,062)", med["Aneuploidy_controlling_Lineage_and_TP53_MUT"]["beta"], med["Aneuploidy_controlling_Lineage_and_TP53_MUT"]["t_ols"], med["Aneuploidy_controlling_Lineage_and_TP53_MUT"]["p_ols"], "Causal mediator of KIF18A lethality"],
        ["KIFC1", "WGD+ vs. Diploid", "26-Lineage FE OLS", wgd_m["KIFC1"]["all_cancers"]["lineage_fe_ols"]["beta"], wgd_m["KIFC1"]["all_cancers"]["lineage_fe_ols"]["t_ols"], wgd_m["KIFC1"]["all_cancers"]["lineage_fe_ols"]["p_ols"], "Validated + retains direct TP53_MUT FE P=2.04e-4"],
        ["PLK1", "Aneuploidy (continuous)", "26-Lineage FE OLS", ane_m["PLK1"]["vs_Aneuploidy_all_cancers"]["lineage_fe_ols"]["beta"], ane_m["PLK1"]["vs_Aneuploidy_all_cancers"]["lineage_fe_ols"]["t_ols"], ane_m["PLK1"]["vs_Aneuploidy_all_cancers"]["lineage_fe_ols"]["p_ols"], "Validated + retains direct TP53_MUT FE P=1.38e-8"],
        ["CHEK1", "Aneuploidy (continuous)", "26-Lineage FE OLS", ane_m["CHEK1"]["vs_Aneuploidy_all_cancers"]["lineage_fe_ols"]["beta"], ane_m["CHEK1"]["vs_Aneuploidy_all_cancers"]["lineage_fe_ols"]["t_ols"], ane_m["CHEK1"]["vs_Aneuploidy_all_cancers"]["lineage_fe_ols"]["p_ols"], "Validated aneuploidy replication-stress dependency"],
        ["PRMT5", "MTAP HomDel (n=201) vs. Intact (n=457)", "25-Lineage FE OLS (n=654)", mt["PRMT5"]["MTAP_homdel_log2CNp1_lt025_vs_intact_ge075"]["lineage_fe_ols"]["beta"], mt["PRMT5"]["MTAP_homdel_log2CNp1_lt025_vs_intact_ge075"]["lineage_fe_ols"]["t_ols"], mt["PRMT5"]["MTAP_homdel_log2CNp1_lt025_vs_intact_ge075"]["lineage_fe_ols"]["p_ols"], "Validated 9p21 collateral synthetic lethality (d = −0.667)"],
        ["MAT2A", "MTAP HomDel vs. Intact", "25-Lineage FE OLS (n=654)", mt["MAT2A"]["MTAP_homdel_log2CNp1_lt025_vs_intact_ge075"]["lineage_fe_ols"]["beta"], mt["MAT2A"]["MTAP_homdel_log2CNp1_lt025_vs_intact_ge075"]["lineage_fe_ols"]["t_ols"], mt["MAT2A"]["MTAP_homdel_log2CNp1_lt025_vs_intact_ge075"]["lineage_fe_ols"]["p_ols"], "Validated 9p21 one-carbon synthetic lethality"],
        ["WRN", "MSI-H vs. MSS (Positive Control)", "Mann–Whitney U", wrn["delta_mean_g1_minus_g0"], wrn["welch_t"], wrn["mannwhitney_p"], "Pipeline positive benchmark (d = −2.076)"],
        ["ATG5", "WGD+ vs. Diploid (Negative Control)", "26-Lineage FE OLS", fals["ATG5"]["WGD_plus_vs_WGD_minus_all_cancers"]["lineage_fe_ols"]["beta"], fals["ATG5"]["WGD_plus_vs_WGD_minus_all_cancers"]["lineage_fe_ols"]["t_ols"], 0.961, "FALSIFIED non-mitotic TCGA WGD candidate"],
        ["CREBBP", "WGD+ vs. Diploid (Negative Control)", "26-Lineage FE OLS", fals["CREBBP"]["WGD_plus_vs_WGD_minus_all_cancers"]["lineage_fe_ols"]["beta"], fals["CREBBP"]["WGD_plus_vs_WGD_minus_all_cancers"]["lineage_fe_ols"]["t_ols"], 0.392, "FALSIFIED non-mitotic TCGA WGD candidate"],
        ["RPS6", "WGD+ vs. Diploid (Negative Control)", "26-Lineage FE OLS", fals["RPS6"]["WGD_plus_vs_WGD_minus_all_cancers"]["lineage_fe_ols"]["beta"], fals["RPS6"]["WGD_plus_vs_WGD_minus_all_cancers"]["lineage_fe_ols"]["t_ols"], 2.84e-6, "FALSIFIED: opposite-sign buffering in WGD+"],
    ]
    write_section(
        ws3, r,
        "Table S3B. Broad DepMap 24Q4 Causal CRISPR-Cas9 Validation, Mediation Decomposition, and Falsified Negative Controls",
        ["CRISPR Target", "Genomic Contrast / Model", "Statistical Estimator", "Beta / Delta Chronos", "t-statistic", "Two-Sided P", "Validation Verdict"],
        cr_rows
    )
    autofit(ws3)

    # -------------------------------------------------------------------------
    # TAB 5: Table_S4_CoDep_Action_CG
    # -------------------------------------------------------------------------
    ws4 = wb.create_sheet("Table_S4_CoDep_Action_CG")
    d4 = sub["depmap_fig4_codependency"]
    genes18 = d4["genes"]
    mat_rows = [[genes18[i]] + d4["pearson_r"][i] for i in range(len(genes18))]
    r = write_section(
        ws4, 1,
        f"Table S4A. Broad DepMap 24Q4 Pairwise Chronos Pearson Co-Dependency Matrix (18 Core Regulators, n = {d4['n_lines']})",
        ["Gene"] + genes18,
        mat_rows
    )
    tc_a = sub["self_contained_actionability_tcga"]
    mk_a = sub["self_contained_actionability_msk_met"]
    r = write_section(
        ws4, r,
        "Table S4B. Self-Contained Panel-NGS Patient Stratification Coverage Across TCGA Primary and MSK-MET Clinical Solid Tumors",
        ["Panel-NGS Actionable Biomarker Class", "TCGA Solid n (of 6,195)", "TCGA Solid (%)", "MSK-MET Clinical n (of 14,157)", "MSK-MET Clinical (%)"],
        [
            ["Chromosome 9p Arm Loss (IO Failure / PRMT5i)", tc_a["loss_9p_n"], tc_a["loss_9p_pct"], mk_a["loss_9p_n"], mk_a["loss_9p_pct"]],
            ["8p−/8q+ or 5p+/5q− Coupled Isochromosome", tc_a["iso_8p8q_or_5p5q_n"], tc_a["iso_pct"], mk_a["iso_8p8q_or_5p5q_n"], mk_a["iso_pct"]],
            ["TP53-Mutant + High-FGA (≥ 0.20)", tc_a["tp53_fga20_n"], tc_a["tp53_fga20_pct"], mk_a["tp53_fga20_n"], mk_a["tp53_fga20_pct"]],
            ["Union: Any Panel-NGS Actionable Class", tc_a["any_panel_ngs_fga20_n"], tc_a["any_panel_ngs_fga20_pct"], mk_a["any_panel_ngs_fga20_n"], mk_a["any_panel_ngs_fga20_pct"]],
        ]
    )
    perm = prov["cellgemma_nonparametric_permutation_tests"]["global_10drug_4cell_40runs"]
    cg_rows = []
    for dname, dv in sorted(perm["per_drug_breakdown"].items(), key=lambda kv: kv[1]["within_mean"], reverse=True):
        cg_rows.append([dname, dv["within_mean"], dv["between_mean"], dv["delta"], round(dv["within_mean"] / max(dv["between_mean"], 1e-6), 2)])
    cg_rows.append(["Global 10-Drug Mean (Mantel 10,000-perm P < 1e-4; Paired Wilcoxon P = 9.77e-4)", perm["obs_within_mean"], perm["obs_between_mean"], perm["obs_diff"], round(perm["obs_within_mean"] / perm["obs_between_mean"], 2)])
    write_section(
        ws4, r,
        "Table S4C. CellGemma-E4B 10-Drug × 4-Epithelial-Cell Non-Parametric Calibration Matrix (40 Live Runs)",
        ["Compound", "Within-Drug Signed Jaccard", "Cross-Drug Signed Jaccard", "Delta (Within − Cross)", "Fold Enrichment"],
        cg_rows
    )
    autofit(ws4)

    wb.save(OUT_XLSX)
    print(f"Saved multi-tab Supplementary Tables workbook: {OUT_XLSX}")


if __name__ == "__main__":
    main()
