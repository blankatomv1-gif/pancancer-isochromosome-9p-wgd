# Pan-Cancer Isochromosome Polarity, Chromosome 9p Immunotherapy Escape, and WGD-Mediated Mitotic Vulnerability

Reproducible analysis code, locked summary statistics, and figure/table generation scripts accompanying the original research manuscript:

> **Directional isochromosome selection, chromosome 9p immunotherapy escape, and WGD-mediated mitotic vulnerability stratify 52.4% of advanced solid tumors**  
> Om D. Panda  
> Rutgers Robert Wood Johnson Medical School, Rutgers, The State University of New Jersey, 675 Hoes Lane West, Piscataway, NJ 08854, USA  
> Corresponding author: `odp9@rwjms.rutgers.edu`

---

## Overview

Across **43,718 de-identified human tumors and cancer models** integrating six public cohorts (**TCGA PanCancer Atlas**, **MSK-MET**, **MSK-ICI**, **METABRIC**, **CPTAC 7-cohort LC-MS/MS**, and **Broad DepMap 24Q4 CRISPR/CCLE**), this repository provides end-to-end statistical and visualization code establishing:

1. **Directional Opposite-Arm Isochromosome Polarity & Metastatic Selection:** Canonical 8p−/8q+ (`99.6%` polarity; `3,298:15` in MSK-MET, `776:0` in METABRIC) and 5p+/5q− (`97.4%` polarity) undergo active, FGA-independent metastatic selection (`CMH OR = 1.47`, `FGA-adjusted OR = 1.19`) and rewire `SQLE`, mitotic motors (`TPX2`, `PLK1`, `KIFC1`, `KIF18A`), `TUBB3`, and chronic `IRDS − STING1`.
2. **Chromosome 9p Loss in High-TMB Immunotherapy & Causal *MTAP*–*PRMT5* Lethality:** FACETS chromosome 9p arm loss inside FDA-label High-TMB (`>= 10 mutations/Mb`) MSK-ICI tumors doubles mortality (`HR = 2.02`, *P* = 0.00179; 24-month OS `50.8%` vs. `72.7%`; Schoenfeld proportional-hazards *P* = 0.602) while creating causal *MTAP*–*PRMT5*/*MAT2A* CRISPR synthetic lethality in DepMap 24Q4 (`FE P = 1.32e-14`).
3. **Five-Platform *TP53* Allelic Dichotomy & Strict WGD Mediation of *KIF18A* Lethality:** *TP53*-truncating alleles undergo consistent nonsense-mediated decay across five proteomic/transcriptomic platforms, worsen clinical overall survival relative to *TP53*-missense mutations across 11,843 *TP53*-mutant tumors (`HR = 1.101`, *P* = 5.62e-4), and drive *KIF18A* CRISPR vulnerability strictly through whole-genome doubling (WGD) and aneuploidy (direct *TP53* mediation *P* = 0.995), contrasting with WGD-independent direct *TP53* lethality for *PLK1* and *KIFC1*.
4. **Causal Co-Dependency Architecture & Self-Contained Panel-NGS Stratification:** Routine DNA panel-NGS profiling of 9p loss, 8p−/8q+ or 5p+/5q− isochromosomes, and *TP53* mutation with `FGA >= 0.20` stratifies **38.95%** of TCGA primary solid tumors (*n* = 6,195) and **52.39%** of advanced MSK-MET solid tumors (*n* = 14,157).
5. **Hypothesis-Generating *In Silico* Perturbation Prioritization:** Replicate-calibrated `google/cellgemma-e4b` virtual trials (10,000-iteration Mantel permutation *P* < 1.0e-4; paired Wilcoxon *P* = 9.77e-4) prioritizing preclinical combination hypotheses (`MRTX1719 + GPX4i` and `sovilnesib + PFKFB3i`).

---

## Repository Structure

```text
.
├── scripts/
│   ├── audit6_msk_replication.py                             # MSK-MET & MSK-ICI FACETS polarity, metastatic OR, High-TMB 9p Cox/KM, TP53 survival
│   ├── audit6_metabric_replication.py                        # METABRIC external CNA polarity & TP53 NMD dichotomy
│   ├── audit6_cptac_proteomics.py                            # CPTAC 7-cohort LC-MS/MS TP53 & BAK1 proteogenomics
│   ├── audit6_depmap_crispr_causal.py                        # Broad DepMap 24Q4 CRISPR Chronos causal mediation & co-dependencies
│   ├── audit6_internal_causal_and_meff.py                    # Effective test-burden & internal causal diagnostics
│   ├── run_ng_manuscript1_submission_stats.py                # Self-contained panel-NGS actionability, Schoenfeld PH tests, 18x18 co-dependency matrix
│   ├── verify_and_lock_external_provenance_and_jaccard_perm.py # 10,000-iteration Mantel permutation & paired Wilcoxon calibration
│   ├── cellgemma_engine.py                                   # Local HuggingFace CellGemma-E4B Stage-1/Stage-2 perturbation runner
│   ├── run_m1_m3_cross_disciplinary_audit.py                 # Cross-pathway 8p-/8q+, 9p/RT, and DepMap co-dependency audit
│   ├── run_m1_m3_deep_cellgemma_suite.py                     # Genotype-conditioned MRTX1719, sovilnesib, volasertib, dual-CRISPR runs
│   ├── analyze_all_98_cellgemma_m1_m3_stats.py               # Replicate-level CellGemma statistical aggregation
│   ├── generate_ng_manuscript1_figures_1_to_5.py             # Figures 1-5 source rendering
│   ├── build_cancer_letters_figures_and_ga.py                # 300 DPI LZW TIFF & vector PDF Figures 1-5 + Graphical Abstract
│   └── build_cancer_letters_supp_tables.py                   # Multi-tab Excel Supplementary Tables S1-S4 generator
├── results_summary/                                          # Locked cohort-level aggregate JSON outputs (zero individual-level restricted data)
├── supplementary/
│   └── Supplementary_Tables_S1_to_S4.xlsx                    # Complete multi-tab Supplementary Tables S1-S4
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

---

## Public Data Accessions

All analyses rely exclusively on publicly available, de-identified datasets (no raw patient-level files are redistributed in this repository):

- **TCGA PanCancer Atlas 2018** (cBioPortal / GDC): `*_tcga_pan_can_atlas_2018`
- **MSK-MET 2021** (cBioPortal): `msk_met_2021` (with FACETS arm-level CNA `msk_impact_50k_2026_armlevel_cna`)
- **MSK-ICI 2018** (cBioPortal): `tmb_mskcc_2018`
- **METABRIC** (cBioPortal): `brca_metabric`
- **CPTAC LC-MS/MS Proteogenomics** (cBioPortal): `brca_cptac_2020`, `coad_cptac_2019`, `gbm_cptac_2021`, `luad_cptac_2020`, `lusc_cptac_2021`, `paad_cptac_2021`, `ucec_cptac_2020`
- **Broad DepMap 24Q4 & CCLE** (DepMap Portal / cBioPortal): `CRISPRGeneEffect.csv`, `OmicsSomaticMutationsMatrixDamaging.csv`, `OmicsSomaticMutationsMatrixHotspot.csv`, `ccle_broad_2019`, `ccle_broad_2025`
- **Pretrained Perturbation Model** (HuggingFace): `google/cellgemma-e4b`

---

## Environment & Reproduction

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

To regenerate Supplementary Tables S1–S4 directly from the locked aggregate summary statistics in `results_summary/`:

```bash
ln -s results_summary results
python scripts/build_cancer_letters_supp_tables.py
```

To re-run all external cohort audits from scratch, download the public cBioPortal and DepMap tables listed above into `./data/` and execute `scripts/audit6_*.py`, `scripts/run_ng_manuscript1_submission_stats.py`, and `scripts/verify_and_lock_external_provenance_and_jaccard_perm.py`.

---

## License

This codebase is released under the [MIT License](LICENSE).
