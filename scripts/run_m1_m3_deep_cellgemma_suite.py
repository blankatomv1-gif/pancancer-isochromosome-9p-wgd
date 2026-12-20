#!/usr/bin/env python3
"""
Manuscripts 1 & 3 Deep CellGemma-E4B Perturbation & Cross-Disciplinary Virtual Trial Suite
==========================================================================================
Executes 38 new live local CellGemma-E4B two-stage perturbations on Apple M5 MLX GPU
+ official Google DeepMind Stage-2 ExpressionDecoders (bringing our 3-manuscript program
to 98 total live CellGemma perturbations), directly probing Manuscript 1 (Isochromosome
Polarity, 9p21/MTAP-PRMT5, TP53/WGD Mitotic Motors), Manuscript 3 (IRDS - STING1
Radiotherapy Reset, JAK1/2i, WEE1i/ATRi), and Cross-Disciplinary Bridges (M1 <-> M2 <-> M3):

  Manuscript 1 (19 new runs + 10 existing = 29 total M1 runs):
    - Arm M1-A (9 runs): Multi-cell replicate stability (cell_idx = 15, 42, 77; paired with
                         cell_idx = 0 -> N = 4 independent epithelial cells/drug) for
                         Sovilnesib (KIF18Ai), Volasertib (PLK1i), and MRTX1719 (MTA-PRMT5i).
    - Arm M1-B (5 runs): Combinatorial Dual-CRISPR Epistasis (k562):
                         TP53+KIFC1, TP53+PLK1, MTAP+MAT2A, KIF18A+GPX4 (cross-disciplinary
                         mitotic-motor x ferroptosis bridge!), MYC+WRN (8p-/8q+ phenocopy!).
    - Arm M1-C (5 runs): Real TCGA Patient-Archetype Virtual Clinical Trials (tahoe):
                         TCGA_TP53Trunc_HighFGA vs TCGA_TP53WT_Diploid x Sovilnesib;
                         TCGA_9pLoss_MTAPDel_HighTMB vs TCGA_9pIntact_HighTMB x MRTX1719;
                         TCGA_8pLoss_8qGain_Isochr x Sovilnesib.

  Manuscript 3 (19 new runs + 4 existing = 23 total M3 runs):
    - Arm M3-A (6 runs): Multi-cell replicate stability (cell_idx = 15, 42, 77; paired with
                         cell_idx = 0 -> N = 4 independent epithelial cells/drug) for
                         Ruxolitinib (1.0 uM) and Decitabine (1.0 uM).
    - Arm M3-B (5 runs): Orthogonal class, checkpoint-override & cytokine controls (tahoe):
                         Baricitinib (orthogonal JAK1/2i), Adavosertib (WEE1i for CDK1-Hi/MSH2-Lo),
                         Ceralasertib (ATRi), IFNB1 cytokine, IFNG cytokine.
    - Arm M3-C (4 runs): Real TCGA IRDS-High/STING1-Low vs IRDS-Low/STING1-High Virtual Trials
                         (tahoe, tilt_strength = 0.45 lifting ISGs above unstimulated floor!):
                         TCGA_IRDSHigh_STING1Low x Ruxolitinib, Baricitinib, Exatecan (cross-M2/M3!),
                         and TCGA_IRDSLow_STING1High x Ruxolitinib.
    - Arm M3-D (4 runs): Innate-sensing & DNA-repair genetic epistasis (k562):
                         STAT1 KD, XRCC5 (Ku80) KD, STING1+JAK1 Dual KD, MSH2+WEE1 Dual KD.

Saves incrementally after every single run to results/m1_m3_deep_cellgemma_suite.json.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
sys.path.insert(0, ".")

import numpy as np
import pandas as pd

from cellgemma_engine import CellGemmaEngine

BASE_DIR = Path(".")
DATA_DIR = BASE_DIR / "data"
OUT_JSON = BASE_DIR / "results" / "m1_m3_deep_cellgemma_suite.json"
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

TRUNC_TYPES = {"Nonsense_Mutation", "Frame_Shift_Del", "Frame_Shift_Ins", "Splice_Site"}


def compute_tcga_m1_m3_archetypes() -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
    """Computes exact empirical 734-gene Z-score centroids from real TCGA patients."""
    clin = pd.read_parquet(
        DATA_DIR / "tcga_pancan_clinical_master_extended.parquet",
        columns=["sampleId", "studyId", "FRACTION_GENOME_ALTERED", "TMB_NONSYNONYMOUS"],
    )
    arm = pd.read_parquet(
        DATA_DIR / "tcga_pancan_armlevel_cna.parquet",
        columns=["sampleId", "8p", "8q", "9p", "5p", "5q"],
    )
    mut = pd.read_parquet(
        DATA_DIR / "tcga_pancan_somatic_mutations.parquet",
        columns=["sampleId", "hugoGeneSymbol", "mutationType"],
    )
    mrna = pd.read_parquet(DATA_DIR / "tcga_pancan_master_mrna_zscores.parquet")

    gcols = [c for c in mrna.columns if c not in ("studyId", "patientId", "sampleId")]

    tp53_mut = mut[mut["hugoGeneSymbol"] == "TP53"]
    tp53_trunc_sids = set(tp53_mut[tp53_mut["mutationType"].isin(TRUNC_TYPES)]["sampleId"])
    tp53_any_sids = set(tp53_mut["sampleId"])

    df = clin.merge(arm, on="sampleId", how="left").merge(mrna, on="sampleId", how="inner")
    df["FGA"] = pd.to_numeric(df["FRACTION_GENOME_ALTERED"], errors="coerce")
    df["TMB"] = pd.to_numeric(df["TMB_NONSYNONYMOUS"], errors="coerce")
    df["IS_TP53_TRUNC"] = df["sampleId"].isin(tp53_trunc_sids)
    df["IS_TP53_WT"] = ~df["sampleId"].isin(tp53_any_sids)
    df["IRDS_MINUS_STING"] = (
        (df["IRF7"].astype(float) + df["IFNB1"].astype(float) + df["ISG15"].astype(float)) / 3.0
        - df["STING1"].astype(float)
    )

    q90_irds = float(df["IRDS_MINUS_STING"].quantile(0.90))
    q10_irds = float(df["IRDS_MINUS_STING"].quantile(0.10))

    cohorts = {
        "TCGA_TP53Trunc_HighFGA": df[(df["IS_TP53_TRUNC"]) & (df["FGA"] >= 0.30)],
        "TCGA_TP53WT_Diploid": df[(df["IS_TP53_WT"]) & (df["FGA"] <= 0.05)],
        "TCGA_9pLoss_MTAPDel_HighTMB": df[(df["TMB"] >= 10.0) & (df["9p"] == -1) & (df["MTAP"] <= -0.5)],
        "TCGA_9pIntact_HighTMB": df[(df["TMB"] >= 10.0) & (df["9p"] >= 0) & (df["MTAP"] >= 0.0)],
        "TCGA_8pLoss_8qGain_Isochr": df[(df["8p"] == -1) & (df["8q"] == 1)],
        "TCGA_IRDSHigh_STING1Low": df[df["IRDS_MINUS_STING"] >= q90_irds],
        "TCGA_IRDSLow_STING1High": df[df["IRDS_MINUS_STING"] <= q10_irds],
    }

    centroids: dict[str, dict[str, float]] = {}
    meta: dict[str, Any] = {}
    key_check = ["TP53", "KIF18A", "KIFC1", "PLK1", "MTAP", "CDKN2A", "PRMT5", "MYC", "WRN", "SQLE", "GPX4", "FTH1", "IRF7", "IFNB1", "ISG15", "STAT1", "MX1", "STING1", "CD8A", "IFNG"]

    for name, grp in cohorts.items():
        med = grp[gcols].clip(-3.0, 3.0).median(axis=0)
        cent = {str(k).upper(): round(float(v), 4) for k, v in med.items() if np.isfinite(v)}
        centroids[name] = cent
        meta[name] = {
            "n_patients": int(len(grp)),
            "markers": {g: cent.get(g) for g in key_check if g in cent},
        }
    return centroids, meta


def main() -> None:
    centroids, archetype_meta = compute_tcga_m1_m3_archetypes()
    print("[TCGA M1/M3 Archetypes Computed]")
    for k, v in archetype_meta.items():
        print(f"  {k:30s} (n={v['n_patients']:4d}):", {m: v["markers"][m] for m in list(v["markers"].keys())[:8]}, flush=True)

    existing_by_id: dict[str, dict[str, Any]] = {}
    if OUT_JSON.exists():
        try:
            prev = json.load(open(OUT_JSON, encoding="utf-8"))
            for item in prev.get("experiments", []):
                existing_by_id[item["id"]] = item
            print(f"[Resume] Loaded {len(existing_by_id)} cached runs", flush=True)
        except Exception:
            pass

    experiments: list[dict[str, Any]] = []

    # =========================================================================
    # MANUSCRIPT 1 (19 NEW RUNS)
    # =========================================================================
    # Arm M1-A: Replicate single-cell robustness across 3 new Tahoe cells (15, 42, 77)
    for drug_name, conc in [("Sovilnesib", 0.5), ("Volasertib", 0.5), ("MRTX1719", 0.5)]:
        for cidx, seed in [(15, 101), (42, 202), (77, 303)]:
            experiments.append({
                "id": f"m1_rep_{drug_name.lower()}_cell{cidx}",
                "manuscript": "Manuscript 1",
                "arm": "M1A_Replicate_Robustness",
                "dataset": "tahoe",
                "kind": "drug",
                "name": drug_name,
                "concentration_um": conc,
                "cell_idx": cidx,
                "seed": seed,
                "hypothesis": f"Replicate cell_idx={cidx} stability for {drug_name}",
            })

    # Arm M1-B: Combinatorial Dual-CRISPR Epistasis (5 k562 runs)
    experiments.extend([
        {
            "id": "m1_dual_tp53_kifc1_kd",
            "manuscript": "Manuscript 1",
            "arm": "M1B_Genetic_Epistasis",
            "dataset": "k562",
            "kind": "dual_crispr",
            "name": "TP53 + KIFC1 Dual KD",
            "genes_target": ["TP53", "KIFC1"],
            "cell_idx": 0,
            "seed": 42,
            "hypothesis": "Direct TP53-mutant synthetic lethality with KIFC1 (DepMap FE p=2.0e-4)",
        },
        {
            "id": "m1_dual_tp53_plk1_kd",
            "manuscript": "Manuscript 1",
            "arm": "M1B_Genetic_Epistasis",
            "dataset": "k562",
            "kind": "dual_crispr",
            "name": "TP53 + PLK1 Dual KD",
            "genes_target": ["TP53", "PLK1"],
            "cell_idx": 0,
            "seed": 42,
            "hypothesis": "Direct TP53-mutant synthetic lethality with PLK1 (DepMap FE p=1.4e-8)",
        },
        {
            "id": "m1_dual_mtap_mat2a_kd",
            "manuscript": "Manuscript 1",
            "arm": "M1B_Genetic_Epistasis",
            "dataset": "k562",
            "kind": "dual_crispr",
            "name": "MTAP + MAT2A Dual KD",
            "genes_target": ["MTAP", "MAT2A"],
            "cell_idx": 0,
            "seed": 42,
            "hypothesis": "9p21 MTAP-deleted collateral lethality via SAM depletion (MAT2A)",
        },
        {
            "id": "m1_x_m2_dual_kif18a_gpx4_kd",
            "manuscript": "Cross-M1-M2",
            "arm": "M1B_Genetic_Epistasis",
            "dataset": "k562",
            "kind": "dual_crispr",
            "name": "KIF18A + GPX4 Dual KD",
            "genes_target": ["KIF18A", "GPX4"],
            "cell_idx": 0,
            "seed": 42,
            "hypothesis": "Cross-disciplinary bridge: mitotic kinesin (M1) x ferroptosis (M2) epistasis",
        },
        {
            "id": "m1_dual_myc_wrn_8p8q_phenocopy",
            "manuscript": "Manuscript 1",
            "arm": "M1B_Genetic_Epistasis",
            "dataset": "k562",
            "kind": "dual_crispr",
            "name": "MYC + WRN Dual KD",
            "genes_target": ["MYC", "WRN"],
            "cell_idx": 0,
            "seed": 42,
            "hypothesis": "Chr8 8p(WRN)/8q(MYC) isochromosome axis co-perturbation",
        },
    ])

    # Arm M1-C: Real TCGA Patient-Archetype Virtual Clinical Trials (5 tahoe runs)
    experiments.extend([
        {
            "id": "m1_vct_tp53trunc_highfga_sovilnesib",
            "manuscript": "Manuscript 1",
            "arm": "M1C_TCGA_Virtual_Trial",
            "dataset": "tahoe",
            "kind": "drug",
            "name": "Sovilnesib",
            "concentration_um": 0.5,
            "cell_idx": 0,
            "custom_zscores": centroids["TCGA_TP53Trunc_HighFGA"],
            "custom_profile_label": "TCGA_TP53Trunc_HighFGA",
            "tilt_strength": 0.35,
            "seed": 42,
            "hypothesis": "Real TCGA TP53-truncating High-FGA (>=0.30) tumor response to Sovilnesib (KIF18Ai)",
        },
        {
            "id": "m1_vct_tp53wt_diploid_sovilnesib",
            "manuscript": "Manuscript 1",
            "arm": "M1C_TCGA_Virtual_Trial",
            "dataset": "tahoe",
            "kind": "drug",
            "name": "Sovilnesib",
            "concentration_um": 0.5,
            "cell_idx": 0,
            "custom_zscores": centroids["TCGA_TP53WT_Diploid"],
            "custom_profile_label": "TCGA_TP53WT_Diploid",
            "tilt_strength": 0.35,
            "seed": 42,
            "hypothesis": "Real TCGA TP53-WT diploid (FGA<=0.05) comparator response to Sovilnesib",
        },
        {
            "id": "m1_vct_9ploss_mtapdel_mrtx1719",
            "manuscript": "Manuscript 1",
            "arm": "M1C_TCGA_Virtual_Trial",
            "dataset": "tahoe",
            "kind": "drug",
            "name": "MRTX1719",
            "concentration_um": 0.5,
            "cell_idx": 0,
            "custom_zscores": centroids["TCGA_9pLoss_MTAPDel_HighTMB"],
            "custom_profile_label": "TCGA_9pLoss_MTAPDel_HighTMB",
            "tilt_strength": 0.35,
            "seed": 42,
            "hypothesis": "Real TCGA High-TMB + 9p/MTAP-deleted tumor response to MTA-coop PRMT5i MRTX1719",
        },
        {
            "id": "m1_vct_9pintact_hightmb_mrtx1719",
            "manuscript": "Manuscript 1",
            "arm": "M1C_TCGA_Virtual_Trial",
            "dataset": "tahoe",
            "kind": "drug",
            "name": "MRTX1719",
            "concentration_um": 0.5,
            "cell_idx": 0,
            "custom_zscores": centroids["TCGA_9pIntact_HighTMB"],
            "custom_profile_label": "TCGA_9pIntact_HighTMB",
            "tilt_strength": 0.35,
            "seed": 42,
            "hypothesis": "Real TCGA High-TMB + 9p-intact comparator response to MRTX1719",
        },
        {
            "id": "m1_vct_8ploss_8qgain_sovilnesib",
            "manuscript": "Manuscript 1",
            "arm": "M1C_TCGA_Virtual_Trial",
            "dataset": "tahoe",
            "kind": "drug",
            "name": "Sovilnesib",
            "concentration_um": 0.5,
            "cell_idx": 0,
            "custom_zscores": centroids["TCGA_8pLoss_8qGain_Isochr"],
            "custom_profile_label": "TCGA_8pLoss_8qGain_Isochr",
            "tilt_strength": 0.35,
            "seed": 42,
            "hypothesis": "Real TCGA metastatic 8p-Loss/8q-Gain isochromosome tumor response to Sovilnesib",
        },
    ])

    # =========================================================================
    # MANUSCRIPT 3 (19 NEW RUNS)
    # =========================================================================
    # Arm M3-A: Replicate single-cell robustness across 3 new Tahoe cells (15, 42, 77)
    for drug_name, conc in [("Ruxolitinib", 1.0), ("Decitabine", 1.0)]:
        for cidx, seed in [(15, 101), (42, 202), (77, 303)]:
            experiments.append({
                "id": f"m3_rep_{drug_name.lower()}_cell{cidx}",
                "manuscript": "Manuscript 3",
                "arm": "M3A_Replicate_Robustness",
                "dataset": "tahoe",
                "kind": "drug",
                "name": drug_name,
                "concentration_um": conc,
                "cell_idx": cidx,
                "seed": seed,
                "hypothesis": f"Replicate cell_idx={cidx} stability for {drug_name}",
            })

    # Arm M3-B: Orthogonal class, checkpoint-override & cytokine controls (5 runs)
    experiments.extend([
        {
            "id": "m3_class_baricitinib_cell0",
            "manuscript": "Manuscript 3",
            "arm": "M3B_Class_And_Cytokine",
            "dataset": "tahoe",
            "kind": "drug",
            "name": "Baricitinib",
            "concentration_um": 1.0,
            "cell_idx": 0,
            "seed": 42,
            "hypothesis": "Orthogonal clinical JAK1/2i testing class-wide -B2M/-RICTOR/+MCL1 liabilities",
        },
        {
            "id": "m3_class_adavosertib_wee1i_cell0",
            "manuscript": "Manuscript 3",
            "arm": "M3B_Class_And_Cytokine",
            "dataset": "tahoe",
            "kind": "drug",
            "name": "Adavosertib",
            "concentration_um": 0.5,
            "cell_idx": 0,
            "seed": 42,
            "hypothesis": "WEE1i targeting Manuscript 3 CDK1-High/MSH2-Low MMR checkpoint override",
        },
        {
            "id": "m3_class_ceralasertib_atri_cell0",
            "manuscript": "Manuscript 3",
            "arm": "M3B_Class_And_Cytokine",
            "dataset": "tahoe",
            "kind": "drug",
            "name": "Ceralasertib",
            "concentration_um": 0.5,
            "cell_idx": 0,
            "seed": 42,
            "hypothesis": "ATRi radiosensitizer testing ISG/MHC-I preservation vs JAK1/2i",
        },
        {
            "id": "m3_cytokine_ifnb1_tahoe",
            "manuscript": "Manuscript 3",
            "arm": "M3B_Class_And_Cytokine",
            "dataset": "tahoe",
            "kind": "cytokine",
            "name": "IFNB1",
            "cytokine": "IFNB1",
            "cell_idx": 0,
            "seed": 42,
            "hypothesis": "Direct Type-I IFN-beta stimulation quantifying endogenous IRDS activation",
        },
        {
            "id": "m3_cytokine_ifng_tahoe",
            "manuscript": "Manuscript 3",
            "arm": "M3B_Class_And_Cytokine",
            "dataset": "tahoe",
            "kind": "cytokine",
            "name": "IFNG",
            "cytokine": "IFNG",
            "cell_idx": 0,
            "seed": 42,
            "hypothesis": "Direct Type-II IFN-gamma stimulation quantifying STAT1/MHC-I vs IRDS induction",
        },
    ])

    # Arm M3-C: Real TCGA IRDS-High/STING1-Low vs IRDS-Low/STING1-High Virtual Trials (4 runs, tilt=0.45)
    experiments.extend([
        {
            "id": "m3_vct_irdshigh_stinglow_ruxolitinib",
            "manuscript": "Manuscript 3",
            "arm": "M3C_TCGA_Virtual_Trial",
            "dataset": "tahoe",
            "kind": "drug",
            "name": "Ruxolitinib",
            "concentration_um": 1.0,
            "cell_idx": 0,
            "custom_zscores": centroids["TCGA_IRDSHigh_STING1Low"],
            "custom_profile_label": "TCGA_IRDSHigh_STING1Low",
            "tilt_strength": 0.45,
            "seed": 42,
            "hypothesis": "Real TCGA IRDS-High/STING1-Low radioresistant archetype treated with Ruxolitinib",
        },
        {
            "id": "m3_vct_irdslow_stinghigh_ruxolitinib",
            "manuscript": "Manuscript 3",
            "arm": "M3C_TCGA_Virtual_Trial",
            "dataset": "tahoe",
            "kind": "drug",
            "name": "Ruxolitinib",
            "concentration_um": 1.0,
            "cell_idx": 0,
            "custom_zscores": centroids["TCGA_IRDSLow_STING1High"],
            "custom_profile_label": "TCGA_IRDSLow_STING1High",
            "tilt_strength": 0.45,
            "seed": 42,
            "hypothesis": "Real TCGA IRDS-Low/STING1-High radiosensitive comparator treated with Ruxolitinib",
        },
        {
            "id": "m3_vct_irdshigh_stinglow_baricitinib",
            "manuscript": "Manuscript 3",
            "arm": "M3C_TCGA_Virtual_Trial",
            "dataset": "tahoe",
            "kind": "drug",
            "name": "Baricitinib",
            "concentration_um": 1.0,
            "cell_idx": 0,
            "custom_zscores": centroids["TCGA_IRDSHigh_STING1Low"],
            "custom_profile_label": "TCGA_IRDSHigh_STING1Low",
            "tilt_strength": 0.45,
            "seed": 42,
            "hypothesis": "Orthogonal JAK1/2i Baricitinib in real TCGA IRDS-High/STING1-Low radioresistant tumors",
        },
        {
            "id": "m3_x_m2_vct_irdshigh_stinglow_exatecan",
            "manuscript": "Cross-M2-M3",
            "arm": "M3C_TCGA_Virtual_Trial",
            "dataset": "tahoe",
            "kind": "drug",
            "name": "Exatecan",
            "concentration_um": 0.5,
            "cell_idx": 0,
            "custom_zscores": centroids["TCGA_IRDSHigh_STING1Low"],
            "custom_profile_label": "TCGA_IRDSHigh_STING1Low",
            "tilt_strength": 0.45,
            "seed": 42,
            "hypothesis": "Cross-M2/M3 test: does Topo-I Exatecan quench chronic IRDS WITHOUT -B2M drop?",
        },
    ])

    # Arm M3-D: Innate-Sensing & DNA-Repair Genetic Epistasis (4 k562 runs)
    experiments.extend([
        {
            "id": "m3_crispr_stat1_kd",
            "manuscript": "Manuscript 3",
            "arm": "M3D_Genetic_Epistasis",
            "dataset": "k562",
            "kind": "crispr",
            "name": "STAT1 KD",
            "genes_target": ["STAT1"],
            "cell_idx": 0,
            "seed": 42,
            "hypothesis": "Direct genetic ablation of canonical IRDS transcription factor STAT1",
        },
        {
            "id": "m3_crispr_xrcc5_ku80_kd",
            "manuscript": "Manuscript 3",
            "arm": "M3D_Genetic_Epistasis",
            "dataset": "k562",
            "kind": "crispr",
            "name": "XRCC5 KD",
            "genes_target": ["XRCC5"],
            "cell_idx": 0,
            "seed": 42,
            "hypothesis": "Ku80 NHEJ core ablation testing OLIG2_meth - XRCC5_dptm lock",
        },
        {
            "id": "m3_dual_sting1_jak1_kd",
            "manuscript": "Manuscript 3",
            "arm": "M3D_Genetic_Epistasis",
            "dataset": "k562",
            "kind": "dual_crispr",
            "name": "STING1 + JAK1 Dual KD",
            "genes_target": ["STING1", "JAK1"],
            "cell_idx": 0,
            "seed": 42,
            "hypothesis": "Genetic phenocopy of JAK1 blockade inside STING1-silenced tumors",
        },
        {
            "id": "m3_dual_msh2_wee1_kd",
            "manuscript": "Manuscript 3",
            "arm": "M3D_Genetic_Epistasis",
            "dataset": "k562",
            "kind": "dual_crispr",
            "name": "MSH2 + WEE1 Dual KD",
            "genes_target": ["MSH2", "WEE1"],
            "cell_idx": 0,
            "seed": 42,
            "hypothesis": "Genetic test of WEE1 radiosensitization inside MSH2-low MMR-deficient tumors",
        },
    ])

    engine = CellGemmaEngine()
    engine.ensure_model()

    results_list: list[dict[str, Any]] = []
    t0_all = time.time()

    for idx, spec in enumerate(experiments, 1):
        eid = spec["id"]
        if eid in existing_by_id:
            print(f"[{idx:02d}/{len(experiments)}] SKIP (cached): {eid}", flush=True)
            results_list.append(existing_by_id[eid])
            continue

        print(f"[{idx:02d}/{len(experiments)}] Running {eid} ({spec['arm']}) ...", flush=True)
        res = engine.predict(
            dataset=spec["dataset"],
            kind=spec["kind"],
            name=spec["name"],
            concentration_um=spec.get("concentration_um", 0.5),
            genes_target=spec.get("genes_target"),
            cytokine=spec.get("cytokine", ""),
            cell_idx=spec.get("cell_idx", 0),
            custom_zscores=spec.get("custom_zscores"),
            custom_profile_label=spec.get("custom_profile_label"),
            tilt_strength=spec.get("tilt_strength", 0.35),
            temperature=0.7,
            max_new_tokens=384,
            seed=spec.get("seed", 42),
        )
        res["id"] = eid
        res["manuscript"] = spec["manuscript"]
        res["arm"] = spec["arm"]
        res["hypothesis"] = spec["hypothesis"]
        results_list.append(res)
        existing_by_id[eid] = res

        gs = res["generation_stats"]
        print(
            f"   -> {gs['elapsed_seconds']}s ({gs['tokens_per_sec']} t/s) | "
            f"S1 +{res['stage1_counts']['n_up']}/-{res['stage1_counts']['n_down']} | "
            f"Up: {res['stage1_top_up'][:5]} | Dn: {res['stage1_top_down'][:5]}",
            flush=True,
        )

        payload = {
            "suite_name": "Manuscripts 1 & 3 Deep CellGemma-E4B & Cross-Disciplinary Virtual Trial Suite",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "backend": engine.backend,
            "model_id": engine.mlx_model_id if engine.backend == "mlx" else engine.hf_model_id,
            "decoders_repo": "google/cellgemma-e4b",
            "tcga_archetype_metadata": archetype_meta,
            "completed_experiments": len(results_list),
            "planned_experiments": len(experiments),
            "total_elapsed_seconds": round(time.time() - t0_all, 2),
            "experiments": results_list,
        }
        with open(OUT_JSON, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    print(
        f"\n[DONE] All {len(results_list)}/{len(experiments)} M1/M3 Deep CellGemma runs saved to {OUT_JSON} "
        f"in {time.time() - t0_all:.1f}s.",
        flush=True,
    )


if __name__ == "__main__":
    main()
