#!/usr/bin/env python3
"""
Formal Statistical Analysis Across All 98 Live CellGemma-E4B Perturbations
(Manuscript 1 Deep Audit, Manuscript 3 Deep Audit, and Cross-Disciplinary M1<->M2<->M3 Matrix)
=============================================================================================
Merges:
  1. results/cellgemma_manuscript_perturbations.json (24 runs)
  2. results/manuscript2_deep_cellgemma_suite.json   (36 runs)
  3. results/m1_m3_deep_cellgemma_suite.json         (38 runs)
  Total = 98 live Apple M5 GPU CellGemma-E4B two-stage perturbations.

Computes exact untruncated replicate recurrence (N=4 independent epithelial cells),
within-drug vs cross-drug signed Jaccard reproducibility (Mann-Whitney U),
TCGA patient-archetype virtual clinical trial deltas (prior-adjusted res_lfc),
combinatorial dual-CRISPR epistasis contrasts, and cross-disciplinary drug-pathway bridges.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

RES_DIR = Path("./results")
OUT_JSON = RES_DIR / "m1_m3_and_all98_cellgemma_formal_stats.json"


def full_sets(e: dict[str, Any]) -> tuple[list[str], list[str], set[str], set[str]]:
    up_l = list(e.get("stage1_all_up") or e.get("stage1_top_up") or [])
    dn_l = list(e.get("stage1_all_down") or e.get("stage1_top_down") or [])
    up_s = set(up_l)
    dn_s = set(dn_l)
    for mv in e.get("module_scores", {}).values():
        up_s.update(mv.get("stage1_up_genes", []))
        dn_s.update(mv.get("stage1_down_genes", []))
    return up_l, dn_l, up_s, dn_s


def signed_jaccard(ea: dict[str, Any], eb: dict[str, Any]) -> dict[str, float]:
    _, _, ua, da = full_sets(ea)
    _, _, ub, db = full_sets(eb)
    sa = {f"+{g}" for g in ua} | {f"-{g}" for g in da}
    sb = {f"+{g}" for g in ub} | {f"-{g}" for g in db}
    inter = len(sa & sb)
    union = len(sa | sb)
    opp = len((ua & db) | (da & ub))
    return {
        "j": round(inter / max(union, 1), 4),
        "same": inter,
        "opp": opp,
        "concordance": round((inter - opp) / max(inter + opp, 1), 4),
    }


def gene_info(e: dict[str, Any], g: str) -> dict[str, Any]:
    ul, dl, us, ds = full_sets(e)
    s1 = 1 if g in us else (-1 if g in ds else 0)
    rank = (ul.index(g) + 1) if g in ul else (-(dl.index(g) + 1) if g in dl else None)
    lfc = None
    res_lfc = None
    for mv in e.get("module_scores", {}).values():
        if g in mv.get("genes", {}):
            gi = mv["genes"][g]
            lfc = gi.get("lfc")
            res_lfc = gi.get("res_lfc")
            if rank is None and gi.get("stage1", "0") != "0":
                rank = int(str(gi["stage1"]))
    for item in e.get("stage2_top_up_lfc", []) + e.get("stage2_top_down_lfc", []):
        if item["gene"] == g:
            lfc = item.get("lfc")
            if "res_lfc" in item:
                res_lfc = item.get("res_lfc")
    return {"s1": s1, "rank": rank, "lfc": lfc, "res_lfc": res_lfc}


def main() -> None:
    d1 = json.load(open(RES_DIR / "cellgemma_manuscript_perturbations.json"))
    d2 = json.load(open(RES_DIR / "manuscript2_deep_cellgemma_suite.json"))
    d3 = json.load(open(RES_DIR / "m1_m3_deep_cellgemma_suite.json"))

    exps: dict[str, dict[str, Any]] = {}
    for src in (d1, d2, d3):
        for e in src["experiments"]:
            exps[e["id"]] = e

    print(f"=== TOTAL LIVE CELLGEMMA-E4B PERTURBATIONS LOADED: {len(exps)} ===")

    # =========================================================================
    # 1. GLOBAL 10-DRUG x 4-CELL REPLICATE STABILITY (40 REPLICATE RUNS!)
    # =========================================================================
    rep_groups = {
        "Sovilnesib": ["m1_sovilnesib", "m1_rep_sovilnesib_cell15", "m1_rep_sovilnesib_cell42", "m1_rep_sovilnesib_cell77"],
        "Volasertib": ["m1_volasertib", "m1_rep_volasertib_cell15", "m1_rep_volasertib_cell42", "m1_rep_volasertib_cell77"],
        "MRTX1719": ["m1_mrtx1719", "m1_rep_mrtx1719_cell15", "m1_rep_mrtx1719_cell42", "m1_rep_mrtx1719_cell77"],
        "Paclitaxel": ["m2_paclitaxel", "rep_paclitaxel_cell15", "rep_paclitaxel_cell42", "rep_paclitaxel_cell77"],
        "MMAE": ["m2_mmae", "rep_mmae_cell15", "rep_mmae_cell42", "rep_mmae_cell77"],
        "Exatecan": ["m2_exatecan", "rep_exatecan_cell15", "rep_exatecan_cell42", "rep_exatecan_cell77"],
        "SN-38": ["m2_sn38", "rep_sn38_cell15", "rep_sn38_cell42", "rep_sn38_cell77"],
        "RSL3": ["m2_rsl3", "rep_rsl3_cell15", "rep_rsl3_cell42", "rep_rsl3_cell77"],
        "Ruxolitinib": ["m3_ruxolitinib", "m3_rep_ruxolitinib_cell15", "m3_rep_ruxolitinib_cell42", "m3_rep_ruxolitinib_cell77"],
        "Decitabine": ["m3_decitabine", "m3_rep_decitabine_cell15", "m3_rep_decitabine_cell42", "m3_rep_decitabine_cell77"],
    }

    within_j, between_j = [], []
    per_drug_rep = {}
    drug_names = list(rep_groups.keys())
    for dname, eids in rep_groups.items():
        dj = []
        for i in range(len(eids)):
            for j in range(i + 1, len(eids)):
                val = signed_jaccard(exps[eids[i]], exps[eids[j]])["j"]
                dj.append(val)
                within_j.append(val)
        up_cnt, dn_cnt = {}, {}
        for eid in eids:
            _, _, us, ds = full_sets(exps[eid])
            for g in us:
                up_cnt[g] = up_cnt.get(g, 0) + 1
            for g in ds:
                dn_cnt[g] = dn_cnt.get(g, 0) + 1
        per_drug_rep[dname] = {
            "mean_j": round(float(np.mean(dj)), 4),
            "up_4of4": sorted([g for g, c in up_cnt.items() if c == 4]),
            "dn_4of4": sorted([g for g, c in dn_cnt.items() if c == 4]),
            "up_ge3": sorted([(g, c) for g, c in up_cnt.items() if c >= 3], key=lambda x: (-x[1], x[0]))[:20],
            "dn_ge3": sorted([(g, c) for g, c in dn_cnt.items() if c >= 3], key=lambda x: (-x[1], x[0]))[:20],
        }

    for i in range(len(drug_names)):
        for j in range(i + 1, len(drug_names)):
            for ea in rep_groups[drug_names[i]]:
                for eb in rep_groups[drug_names[j]]:
                    between_j.append(signed_jaccard(exps[ea], exps[eb])["j"])

    _, p_global_j = stats.mannwhitneyu(within_j, between_j, alternative="greater")

    # =========================================================================
    # 2. MANUSCRIPT 1 DEEP AUDIT (REPLICATES, DUAL-CRISPR, TCGA VIRTUAL TRIALS)
    # =========================================================================
    m1_keys = ["PPP1R15A", "FTH1", "FTL", "SCD", "GAPDH", "NDRG1", "MT-CO3", "MT-CO1", "MT2A", "PFKFB3", "MCL1", "BCL2L1", "B2M", "STAT1", "IFI6", "RNF213", "LRP1", "LOXL2", "IGFBP3", "ATG7", "SOD2", "MDM2", "KIF18A", "TPX2", "MKI67"]

    m1_rep_audit = {}
    for dname in ["Sovilnesib", "Volasertib", "MRTX1719"]:
        eids = rep_groups[dname]
        counts = {}
        for g in m1_keys:
            nu = sum(1 for eid in eids if g in full_sets(exps[eid])[2])
            nd = sum(1 for eid in eids if g in full_sets(exps[eid])[3])
            if nu >= 2 or nd >= 2:
                counts[g] = {"up": nu, "dn": nd}
        m1_rep_audit[dname] = counts

    m1_vct_ids = [
        "m1_vct_tp53trunc_highfga_sovilnesib",
        "m1_vct_tp53wt_diploid_sovilnesib",
        "m1_vct_9ploss_mtapdel_mrtx1719",
        "m1_vct_9pintact_hightmb_mrtx1719",
        "m1_vct_8ploss_8qgain_sovilnesib",
    ]
    m1_vct = {}
    for eid in m1_vct_ids:
        e = exps[eid]
        ul, dl, us, ds = full_sets(e)
        m1_vct[eid] = {
            "archetype": e.get("tcga_cancer"),
            "drug": e["name"],
            "top_up_15": ul[:15],
            "top_dn_15": dl[:15],
            "key_hits": {g: gene_info(e, g) for g in m1_keys if g in us or g in ds},
        }
    # Direct VCT contrasts
    def vct_contrast(id_a: str, id_b: str) -> dict[str, Any]:
        ua_l, da_l, ua_s, da_s = full_sets(exps[id_a])
        ub_l, db_l, ub_s, db_s = full_sets(exps[id_b])
        return {
            "jaccard": signed_jaccard(exps[id_a], exps[id_b]),
            "a_unique_up": [g for g in ua_l if g not in ub_s][:15],
            "a_unique_dn": [g for g in da_l if g not in db_s][:15],
            "b_unique_up": [g for g in ub_l if g not in ua_s][:15],
            "b_unique_dn": [g for g in db_l if g not in da_s][:15],
        }

    m1_vct["contrast_tp53trunc_vs_wt_sovilnesib"] = vct_contrast("m1_vct_tp53trunc_highfga_sovilnesib", "m1_vct_tp53wt_diploid_sovilnesib")
    m1_vct["contrast_9ploss_vs_9pintact_mrtx1719"] = vct_contrast("m1_vct_9ploss_mtapdel_mrtx1719", "m1_vct_9pintact_hightmb_mrtx1719")
    m1_vct["contrast_8p8q_vs_tp53wt_sovilnesib"] = vct_contrast("m1_vct_8ploss_8qgain_sovilnesib", "m1_vct_tp53wt_diploid_sovilnesib")

    # M1 Dual CRISPR epistasis
    m1_crispr_ids = [
        "m1_kif18a_kd", "m1_kifc1_kd", "m1_plk1_kd", "m1_prmt5_kd", "m1_mat2a_kd",
        "m1_dual_mtap_prmt5_kd", "m1_dual_tp53_kif18a_kd",
        "m1_dual_tp53_kifc1_kd", "m1_dual_tp53_plk1_kd", "m1_dual_mtap_mat2a_kd",
        "m1_x_m2_dual_kif18a_gpx4_kd", "m1_dual_myc_wrn_8p8q_phenocopy",
    ]
    m1_crispr = {}
    for eid in m1_crispr_ids:
        e = exps[eid]
        ul, dl, us, ds = full_sets(e)
        m1_crispr[eid] = {
            "name": e["name"],
            "n_up": len(ul), "n_dn": len(dl),
            "top_up_12": ul[:12], "top_dn_12": dl[:12],
            "j_vs_gpx4": signed_jaccard(e, exps["m2_gpx4_kd"])["j"],
            "j_vs_myc": signed_jaccard(e, exps["ctrl_myc_kd"])["j"],
            "j_vs_kif18a": signed_jaccard(e, exps["m1_kif18a_kd"])["j"],
            "j_vs_prmt5": signed_jaccard(e, exps["m1_prmt5_kd"])["j"],
        }

    # =========================================================================
    # 3. MANUSCRIPT 3 DEEP AUDIT (RUX/DECITABINE 4-CELL, BARICITINIB/WEE1/ATR,
    #    IFNB1/IFNG, TCGA IRDS-HIGH VIRTUAL TRIALS, GENETIC EPISTASIS)
    # =========================================================================
    m3_keys = [
        "B2M", "HLA-A", "HLA-B", "HLA-C", "TAP1", "TAPBP", "CALR",
        "STAT1", "ISG15", "IRF7", "IFNB1", "IFI6", "IFIT1", "IFIT2", "IFIT3", "MX1", "OAS1", "RNF213", "BST2",
        "STING1", "CGAS", "TBK1", "IRF3", "PRKDC", "XRCC5", "MSH2",
        "RICTOR", "MCL1", "BCL2L1", "FTH1", "FTL", "SCD", "P4HB", "GAPDH", "PFKFB3", "GPI", "MDM2", "CBLB", "PTGS2", "PPP1R15A", "AXL", "VIM", "LRP1", "LOXL2", "NDRG1", "IGFBP3",
    ]

    m3_rep_audit = {}
    for dname in ["Ruxolitinib", "Decitabine"]:
        eids = rep_groups[dname]
        counts = {}
        for g in m3_keys:
            nu = sum(1 for eid in eids if g in full_sets(exps[eid])[2])
            nd = sum(1 for eid in eids if g in full_sets(exps[eid])[3])
            if nu >= 2 or nd >= 2:
                counts[g] = {"up": nu, "dn": nd}
        m3_rep_audit[dname] = counts

    # Exact Fisher test: Decitabine (+FTH1 4/4? +MCL1/+BCL2L1) vs RSL3 (-FTH1 4/4) and Ruxolitinib (-B2M vs Exatecan!)
    dec_fth1_up = sum(1 for eid in rep_groups["Decitabine"] if "FTH1" in full_sets(exps[eid])[2])
    rsl3_fth1_dn = sum(1 for eid in rep_groups["RSL3"] if "FTH1" in full_sets(exps[eid])[3])
    # All non-Decitabine replicate runs (36 runs) for +FTH1
    other_fth1_up = sum(1 for dn, eids in rep_groups.items() if dn != "Decitabine" for eid in eids if "FTH1" in full_sets(exps[eid])[2])
    _, p_dec_fth1 = stats.fisher_exact([[dec_fth1_up, 4 - dec_fth1_up], [other_fth1_up, 36 - other_fth1_up]], alternative="greater")

    rux_mcl1_up = sum(1 for eid in rep_groups["Ruxolitinib"] if "MCL1" in full_sets(exps[eid])[2])
    dec_mcl1_up = sum(1 for eid in rep_groups["Decitabine"] if "MCL1" in full_sets(exps[eid])[2])
    dec_bcl2l1_up = sum(1 for eid in rep_groups["Decitabine"] if "BCL2L1" in full_sets(exps[eid])[2])
    rux_b2m_dn = sum(1 for eid in rep_groups["Ruxolitinib"] if "B2M" in full_sets(exps[eid])[3])
    rux_rictor_dn = sum(1 for eid in rep_groups["Ruxolitinib"] if "RICTOR" in full_sets(exps[eid])[3])
    rux_gpi_up = sum(1 for eid in rep_groups["Ruxolitinib"] if "GPI" in full_sets(exps[eid])[2])

    m3_special_ids = [
        "m3_class_baricitinib_cell0",
        "m3_class_adavosertib_wee1i_cell0",
        "m3_class_ceralasertib_atri_cell0",
        "m3_cytokine_ifnb1_tahoe",
        "m3_cytokine_ifng_tahoe",
        "m3_vct_irdshigh_stinglow_ruxolitinib",
        "m3_vct_irdslow_stinghigh_ruxolitinib",
        "m3_vct_irdshigh_stinglow_baricitinib",
        "m3_x_m2_vct_irdshigh_stinglow_exatecan",
    ]
    m3_special = {}
    for eid in m3_special_ids:
        e = exps[eid]
        ul, dl, us, ds = full_sets(e)
        m3_special[eid] = {
            "name": e["name"],
            "archetype": e.get("tcga_cancer"),
            "top_up_12": ul[:12],
            "top_dn_12": dl[:12],
            "key_hits": {g: gene_info(e, g) for g in m3_keys if g in us or g in ds},
        }

    m3_vct_contrasts = {
        "rux_irdshigh_vs_irdslow": vct_contrast("m3_vct_irdshigh_stinglow_ruxolitinib", "m3_vct_irdslow_stinghigh_ruxolitinib"),
        "exatecan_vs_rux_in_irdshigh": vct_contrast("m3_x_m2_vct_irdshigh_stinglow_exatecan", "m3_vct_irdshigh_stinglow_ruxolitinib"),
        "baricitinib_vs_rux_in_irdshigh": vct_contrast("m3_vct_irdshigh_stinglow_baricitinib", "m3_vct_irdshigh_stinglow_ruxolitinib"),
    }

    m3_crispr_ids = ["m3_sting1_kd", "m3_jak1_kd", "m3_crispr_stat1_kd", "m3_crispr_xrcc5_ku80_kd", "m3_dual_sting1_jak1_kd", "m3_dual_msh2_wee1_kd"]
    m3_crispr = {}
    for eid in m3_crispr_ids:
        e = exps[eid]
        ul, dl, us, ds = full_sets(e)
        m3_crispr[eid] = {
            "name": e["name"],
            "n_up": len(ul), "n_dn": len(dl),
            "top_up_12": ul[:12], "top_dn_12": dl[:12],
        }

    # Cross-drug ferroptosis-iron-polarity comparison across ALL 40 replicate runs (10 drugs x 4 cells!)
    cross_iron_table = {}
    for dname, eids in rep_groups.items():
        cross_iron_table[dname] = {
            "FTH1_up": sum(1 for eid in eids if "FTH1" in full_sets(exps[eid])[2]),
            "FTH1_dn": sum(1 for eid in eids if "FTH1" in full_sets(exps[eid])[3]),
            "SCD_dn": sum(1 for eid in eids if "SCD" in full_sets(exps[eid])[3]),
            "MCL1_up": sum(1 for eid in eids if "MCL1" in full_sets(exps[eid])[2]),
            "BCL2L1_up": sum(1 for eid in eids if "BCL2L1" in full_sets(exps[eid])[2]),
            "B2M_dn": sum(1 for eid in eids if "B2M" in full_sets(exps[eid])[3]),
            "ISG_dn": sum(1 for eid in eids if bool(full_sets(exps[eid])[3] & {"STAT1", "IFI6", "ISG15", "IFIT2", "MX1", "RNF213"})),
            "PFKFB3_up": sum(1 for eid in eids if "PFKFB3" in full_sets(exps[eid])[2]),
            "MT_OXPHOS_dn": sum(1 for eid in eids if bool(full_sets(exps[eid])[3] & {"MT-CO1", "MT-CO3", "MT-ND1", "MT-ND4", "MT-ND5"})),
        }

    out = {
        "total_live_cellgemma_runs": len(exps),
        "global_40run_replicate_stability": {
            "n_drugs": 10,
            "n_cells_per_drug": 4,
            "mean_within_drug_jaccard": round(float(np.mean(within_j)), 4),
            "mean_between_drug_jaccard": round(float(np.mean(between_j)), 4),
            "mw_p": float(p_global_j),
            "per_drug": per_drug_rep,
        },
        "cross_10drug_4cell_matrix": cross_iron_table,
        "decitabine_vs_other_fth1_fisher_p": float(p_dec_fth1),
        "m1_replicate_hits": m1_rep_audit,
        "m1_tcga_virtual_trials": m1_vct,
        "m1_crispr_epistasis": m1_crispr,
        "m3_replicate_hits": m3_rep_audit,
        "m3_special_and_vct": m3_special,
        "m3_vct_contrasts": m3_vct_contrasts,
        "m3_crispr_epistasis": m3_crispr,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"GLOBAL 10-DRUG x 4-CELL REPLICATE JACCARD: within={np.mean(within_j):.4f} vs between={np.mean(between_j):.4f} (MW p={p_global_j:.2e})")
    print(f"Decitabine +FTH1 ({dec_fth1_up}/4) vs all other 9 drugs ({other_fth1_up}/36): Fisher p={p_dec_fth1:.2e}")
    print("\n=== CROSS-10-DRUG x 4-CELL REPLICATE MATRIX (40 RUNS) ===")
    for dn, row in cross_iron_table.items():
        print(f"  {dn:12s}: FTH1+{row['FTH1_up']}/-{row['FTH1_dn']} | SCD-{row['SCD_dn']} | MCL1+{row['MCL1_up']} | BCL2L1+{row['BCL2L1_up']} | B2M-{row['B2M_dn']} | ISG-{row['ISG_dn']} | PFKFB3+{row['PFKFB3_up']} | OXPHOS-{row['MT_OXPHOS_dn']}")

    print("\n=== MANUSCRIPT 1 TCGA VIRTUAL CLINICAL TRIALS ===")
    for eid in m1_vct_ids:
        v = m1_vct[eid]
        kh = {k: (x["rank"], x["res_lfc"]) for k, x in v["key_hits"].items()}
        print(f"  {eid:38s}: {kh}")
    print("  TP53Trunc vs WT Sovilnesib J:", m1_vct["contrast_tp53trunc_vs_wt_sovilnesib"]["jaccard"], "Trunc-uniq-up:", m1_vct["contrast_tp53trunc_vs_wt_sovilnesib"]["a_unique_up"][:8], "Trunc-uniq-dn:", m1_vct["contrast_tp53trunc_vs_wt_sovilnesib"]["a_unique_dn"][:8])
    print("  9pLoss vs 9pIntact MRTX1719 J:", m1_vct["contrast_9ploss_vs_9pintact_mrtx1719"]["jaccard"], "9pLoss-uniq-up:", m1_vct["contrast_9ploss_vs_9pintact_mrtx1719"]["a_unique_up"][:8], "9pLoss-uniq-dn:", m1_vct["contrast_9ploss_vs_9pintact_mrtx1719"]["a_unique_dn"][:8])

    print("\n=== MANUSCRIPT 1 DUAL-CRISPR EPISTASIS ===")
    for eid in ["m1_dual_tp53_kifc1_kd", "m1_dual_tp53_plk1_kd", "m1_dual_mtap_mat2a_kd", "m1_x_m2_dual_kif18a_gpx4_kd", "m1_dual_myc_wrn_8p8q_phenocopy"]:
        c = m1_crispr[eid]
        print(f"  {eid:32s}: J_GPX4={c['j_vs_gpx4']:.3f} J_MYC={c['j_vs_myc']:.3f} J_KIF18A={c['j_vs_kif18a']:.3f} | Up={c['top_up_12'][:6]} | Dn={c['top_dn_12'][:6]}")

    print("\n=== MANUSCRIPT 3 SPECIAL DRUGS, CYTOKINES & TCGA IRDS-HIGH VIRTUAL TRIALS ===")
    for eid in m3_special_ids:
        v = m3_special[eid]
        kh = {k: (x["rank"], x["res_lfc"]) for k, x in v["key_hits"].items()}
        print(f"  {eid:40s}: {kh}")
    print("  Rux IRDS-Hi vs IRDS-Lo J:", m3_vct_contrasts["rux_irdshigh_vs_irdslow"]["jaccard"], "Hi-uniq-dn:", m3_vct_contrasts["rux_irdshigh_vs_irdslow"]["a_unique_dn"][:8])
    print("  Exatecan vs Rux in IRDS-Hi J:", m3_vct_contrasts["exatecan_vs_rux_in_irdshigh"]["jaccard"])

    print("\n=== MANUSCRIPT 3 CRISPR EPISTASIS ===")
    for eid in m3_crispr_ids:
        c = m3_crispr[eid]
        print(f"  {eid:28s}: Up={c['top_up_12'][:6]} | Dn={c['top_dn_12'][:6]}")


if __name__ == "__main__":
    main()
