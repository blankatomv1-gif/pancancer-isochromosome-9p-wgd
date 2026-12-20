#!/usr/bin/env python3
"""
Publication-Grade Internal Statistical, Multiple-Testing (M_eff), Immortal-Time Landmark,
Propensity-Score IPTW, CIMP-Deconfounding, and Leave-One-Lineage-Out (LOLO) Audit
of the Six Flagship Discoveries in TCGA (N = 10,967).
"""

import json
import os
import time
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit

warnings.filterwarnings("ignore")

from swarm300_cox_validator import fit_stratified_cox, build_clinical_covariates

BASE_DIR = "."
DATA_DIR = f"{BASE_DIR}/data"
OUT_JSON = f"{BASE_DIR}/results/audit6_internal_causal_and_meff.json"


def fit_weighted_stratified_cox(X, times, events, strata, weights, l2_reg=1e-4):
    """Breslow Stratified Cox PH with stabilized IPTW subject weights and robust sandwich SEs."""
    valid = (
        np.all(np.isfinite(X), axis=1)
        & np.isfinite(times)
        & np.isfinite(events)
        & np.isfinite(weights)
        & (times > 0)
        & (weights > 0)
    )
    Xv = X[valid].astype(np.float64)
    tv = times[valid].astype(np.float64)
    ev = events[valid].astype(np.float64)
    wv = weights[valid].astype(np.float64)
    sv = strata[valid]

    n, p = Xv.shape
    strata_groups = []
    for c in np.unique(sv):
        idx = np.where(sv == c)[0]
        if len(idx) < 5 or np.sum(ev[idx]) < 2:
            continue
        ord_asc = np.argsort(tv[idx], kind="mergesort")
        Xc = Xv[idx[ord_asc]]
        tc = tv[idx[ord_asc]]
        ec = ev[idx[ord_asc]]
        wc = wv[idx[ord_asc]]
        uniq_t, inv_idx = np.unique(tc, return_inverse=True)
        strata_groups.append((Xc, tc, ec, wc, uniq_t, inv_idx))

    beta = np.zeros(p, dtype=np.float64)
    for _ in range(28):
        grad = -l2_reg * beta
        hess = -l2_reg * np.eye(p, dtype=np.float64)
        for Xc, tc, ec, wc, uniq_t, inv_idx in strata_groups:
            eta = np.clip(Xc @ beta, -25.0, 25.0)
            w_risk = wc * np.exp(eta)
            wX = Xc * w_risk[:, None]
            m_u = len(uniq_t)
            w_u = np.bincount(inv_idx, weights=w_risk, minlength=m_u)
            d_u = np.bincount(inv_idx, weights=wc * ec, minlength=m_u)
            S0 = np.cumsum(w_u[::-1])[::-1]
            ev_u = np.where(d_u > 0)[0]
            if len(ev_u) == 0:
                continue
            wX_u = np.zeros((m_u, p), dtype=np.float64)
            np.add.at(wX_u, inv_idx, wX)
            S1 = np.cumsum(wX_u[::-1], axis=0)[::-1]
            grad += (wc * ec) @ Xc - np.sum((d_u[ev_u, None] / S0[ev_u, None]) * S1[ev_u], axis=0)

            wXX = wX[:, :, None] * Xc[:, None, :]
            wXX_u = np.zeros((m_u, p, p), dtype=np.float64)
            np.add.at(wXX_u, inv_idx, wXX)
            S2 = np.cumsum(wXX_u[::-1], axis=0)[::-1]
            s0_e = S0[ev_u]
            E_X = S1[ev_u] / s0_e[:, None]
            E_XX = S2[ev_u] / s0_e[:, None, None]
            var_X = E_XX - E_X[:, :, None] * E_X[:, None, :]
            hess -= np.sum(d_u[ev_u, None, None] * var_X, axis=0)
        try:
            step = np.linalg.solve(-hess, grad)
        except np.linalg.LinAlgError:
            break
        sn = float(np.max(np.abs(step)))
        if sn > 1.5:
            step *= 1.5 / sn
        beta += step
        if float(np.max(np.abs(step))) < 1e-6:
            break

    # Compute Lin-Wei robust sandwich variance for IPTW
    inv_info = np.linalg.inv(-hess)
    meat = np.zeros((p, p), dtype=np.float64)
    for Xc, tc, ec, wc, uniq_t, inv_idx in strata_groups:
        eta = np.clip(Xc @ beta, -25.0, 25.0)
        expr = np.exp(eta)
        w_risk = wc * expr
        m_u = len(uniq_t)
        w_u = np.bincount(inv_idx, weights=w_risk, minlength=m_u)
        d_u = np.bincount(inv_idx, weights=wc * ec, minlength=m_u)
        S0 = np.cumsum(w_u[::-1])[::-1]
        wX_u = np.zeros((m_u, p), dtype=np.float64)
        np.add.at(wX_u, inv_idx, Xc * w_risk[:, None])
        S1 = np.cumsum(wX_u[::-1], axis=0)[::-1]
        E_X = S1 / np.maximum(S0[:, None], 1e-12)

        # Score residual per subject i in stratum
        dh0 = d_u / np.maximum(S0, 1e-12)
        cum_dh0 = np.cumsum(dh0)
        cum_dh0_EX = np.cumsum(dh0[:, None] * E_X, axis=0)
        u_i = wc[:, None] * (
            ec[:, None] * (Xc - E_X[inv_idx])
            - expr[:, None] * (Xc * cum_dh0[inv_idx, None] - cum_dh0_EX[inv_idx])
        )
        meat += u_i.T @ u_i

    rob_cov = inv_info @ meat @ inv_info
    se = np.sqrt(np.maximum(np.diag(rob_cov), 1e-14))
    z = beta / se
    pval = 2.0 * stats.norm.sf(np.abs(z))
    hr = np.exp(np.clip(beta, -10.0, 10.0))
    return {
        "n": int(sum(len(g[1]) for g in strata_groups)),
        "events": int(sum(np.sum(g[2]) for g in strata_groups)),
        "hr": hr.tolist(),
        "hr_ci95": [
            [float(np.exp(b - 1.96 * s)), float(np.exp(b + 1.96 * s))]
            for b, s in zip(beta, se)
        ],
        "z": z.tolist(),
        "p": pval.tolist(),
    }


def compute_effective_tests(X_wc):
    """
    Nyholt (2004) & Li-Ji (2005) eigenvalue-based effective number of independent features
    from the empirical correlation matrix of 1,452 within-cancer standardized features.
    """
    X0 = np.nan_to_num(X_wc, nan=0.0)
    # Standardize columns
    sd = np.std(X0, axis=0)
    keep = sd > 1e-8
    Z = (X0[:, keep] - np.mean(X0[:, keep], axis=0)) / sd[keep]
    R = (Z.T @ Z) / Z.shape[0]
    eigvals = np.linalg.eigvalsh(R)
    eigvals = np.maximum(eigvals, 0.0)
    M = len(eigvals)
    # Nyholt M_eff = 1 + (M - 1) * (1 - Var(lambda) / M)
    var_lam = float(np.var(eigvals, ddof=1))
    meff_nyholt = 1.0 + (M - 1.0) * (1.0 - var_lam / M)
    # Li & Ji (2005): sum(I(lam >= 1) + (lam - floor(lam)))
    meff_liji = float(np.sum((eigvals >= 1.0).astype(float) + (eigvals - np.floor(eigvals)) * (eigvals > 0)))
    # Galwey (2009): (sum(sqrt(lam)))^2 / sum(lam)
    meff_galwey = float((np.sum(np.sqrt(eigvals)) ** 2) / np.sum(eigvals))
    return {
        "nominal_features": int(X_wc.shape[1]),
        "nonconstant_features": int(M),
        "meff_features_nyholt": round(meff_nyholt, 1),
        "meff_features_liji": round(meff_liji, 1),
        "meff_features_galwey": round(meff_galwey, 1),
        "top10_eigenvalues": [round(float(x), 2) for x in eigvals[::-1][:10]],
        "pct_variance_top100_pcs": round(float(np.sum(eigvals[::-1][:100]) / np.sum(eigvals) * 100.0), 2),
    }


def main():
    t0 = time.time()
    npz = np.load(f"{DATA_DIR}/swarm300_harmonized_cache.npz", allow_pickle=True)
    with open(f"{DATA_DIR}/swarm300_metadata.json") as f:
        meta = json.load(f)

    names = [str(x) for x in meta["feat_names"]]
    fidx = {nm: i for i, nm in enumerate(names)}
    X_wc = npz["X_wc"].astype(np.float64)
    X_raw = npz["X_raw"].astype(np.float64)
    cancers = np.array([str(x) for x in npz["strata"]])
    uniq_cancers, strata = np.unique(cancers, return_inverse=True)
    strata = strata.astype(np.int32)

    os_t, os_e = npz["os_t"].astype(np.float64), npz["os_e"].astype(np.float64)
    dss_t, dss_e = npz["dss_t"].astype(np.float64), npz["dss_e"].astype(np.float64)
    pfs_t, pfs_e = npz["pfs_t"].astype(np.float64), npz["pfs_e"].astype(np.float64)
    cov5, _ = build_clinical_covariates(npz, include_purity=True)

    out = {}

    # 1. Multiple-Testing Effective Rank Audit
    meff = compute_effective_tests(X_wc)
    # Effective independent tests for 1-way, 2-way, and 3-way spaces under Li-Ji P_eff & ~18 effective outcome dimensions
    p_eff = meff["meff_features_liji"]
    k_eff = 18.0  # 4 survival endpoints + PD + ~13 orthogonal modifier gates
    m_eff_2way = (p_eff * (p_eff - 1) / 2.0) * k_eff
    m_eff_3pole = (p_eff * (p_eff - 1) * (p_eff - 2) / 6.0) * k_eff
    meff["effective_2way_hypotheses_liji"] = int(m_eff_2way)
    meff["effective_3pole_hypotheses_liji"] = int(m_eff_3pole)
    meff["fwer_005_2way_threshold_p"] = float(0.05 / m_eff_2way)
    meff["fwer_005_3pole_spectral_p"] = float(0.05 / m_eff_3pole)
    meff["fwer_005_naive_355B_bonferroni_p"] = float(0.05 / 355_755_809_184.0)
    out["multiple_testing_audit"] = meff

    # 2. Discovery #1: Centromeric Polarity Lineage-by-Lineage Consistency Audit
    arm_m = pd.read_parquet(f"{DATA_DIR}/tcga_pancan_armlevel_cna.parquet")
    c5_pos = int(((arm_m["5p"] > 0) & (arm_m["5q"] < 0)).sum())
    c5_neg = int(((arm_m["5p"] < 0) & (arm_m["5q"] > 0)).sum())
    c8_pos = int(((arm_m["8p"] < 0) & (arm_m["8q"] > 0)).sum())
    c8_neg = int(((arm_m["8p"] > 0) & (arm_m["8q"] < 0)).sum())

    c5_lineages = 0
    c5_lineages_consistent = 0
    c8_lineages = 0
    c8_lineages_consistent = 0
    for acr, g in arm_m.groupby("studyId"):
        a5, b5 = int(((g["5p"] > 0) & (arm_m.loc[g.index, "5q"] < 0)).sum()), int(((g["5p"] < 0) & (arm_m.loc[g.index, "5q"] > 0)).sum())
        if a5 + b5 >= 3:
            c5_lineages += 1
            if a5 > b5:
                c5_lineages_consistent += 1
        a8, b8 = int(((g["8p"] < 0) & (arm_m.loc[g.index, "8q"] > 0)).sum()), int(((g["8p"] > 0) & (arm_m.loc[g.index, "8q"] < 0)).sum())
        if a8 + b8 >= 3:
            c8_lineages += 1
            if a8 > b8:
                c8_lineages_consistent += 1

    out["discovery1_centromeric_polarity"] = {
        "n_arm_profiled": int(len(arm_m)),
        "chr5_5pGain_5qLoss": c5_pos,
        "chr5_5pLoss_5qGain": c5_neg,
        "chr5_ratio": round(c5_pos / max(c5_neg, 1), 2),
        "chr5_binomial_p": float(stats.binomtest(c5_pos, c5_pos + c5_neg, 0.5).pvalue),
        "chr5_lineages_consistent": f"{c5_lineages_consistent}/{c5_lineages}",
        "chr8_8pLoss_8qGain": c8_pos,
        "chr8_8pGain_8qLoss": c8_neg,
        "chr8_ratio": round(c8_pos / max(c8_neg, 1), 2),
        "chr8_binomial_p": float(stats.binomtest(c8_pos, c8_pos + c8_neg, 0.5).pvalue),
        "chr8_lineages_consistent": f"{c8_lineages_consistent}/{c8_lineages}",
    }

    # 3. Discovery #2: High-TMB x High-FGA Aneuploid Immune Erasure (Stratified vs Unstratified Transparency)
    tmb_raw = npz["tmb_raw"].astype(np.float64)
    fga_raw = npz["fga_raw"].astype(np.float64)
    cyt_cols = [fidx[g] for g in ["CD8A", "GZMB", "IFNG", "PRF1", "CXCL9", "CXCL10"] if g in fidx]
    cyt_score = np.nanmean(X_wc[:, cyt_cols], axis=1)
    hi_tmb = np.isfinite(tmb_raw) & (tmb_raw >= 10.0) & np.isfinite(fga_raw)

    cyt_lo_fga = cyt_score[hi_tmb & (fga_raw < 0.20)]
    cyt_hi_fga = cyt_score[hi_tmb & (fga_raw >= 0.20)]
    cyt_lo_fga = cyt_lo_fga[np.isfinite(cyt_lo_fga)]
    cyt_hi_fga = cyt_hi_fga[np.isfinite(cyt_hi_fga)]
    t_cyt, p_cyt = stats.ttest_ind(cyt_hi_fga, cyt_lo_fga, equal_var=False)

    # Unstratified vs 33-cancer-stratified Cox in High-TMB TCGA (mostly pre-immunotherapy era!)
    hi_fga_ind = (fga_raw >= 0.20).astype(np.float64)
    X_d2 = np.column_stack([hi_fga_ind[hi_tmb], cov5[hi_tmb][:, [0, 1, 3, 4]]])  # exclude FGA col 2 from cov5
    fit_d2_unstrat = fit_stratified_cox(X_d2, os_t[hi_tmb], os_e[hi_tmb], np.zeros(int(hi_tmb.sum()), dtype=np.int32))
    fit_d2_strat = fit_stratified_cox(X_d2, os_t[hi_tmb], os_e[hi_tmb], strata[hi_tmb])
    # Also 9p_arm loss + 6p_arm gain inside High-TMB
    arm9p = X_raw[:, fidx["9p_arm"]] if "9p_arm" in fidx else np.zeros(len(os_t))
    arm6p = X_raw[:, fidx["6p_arm"]] if "6p_arm" in fidx else np.zeros(len(os_t))
    valid_9p = hi_tmb & np.isfinite(arm9p) & np.isfinite(cyt_score)
    r_9p_cyt, p_9p_cyt = stats.pearsonr(arm9p[valid_9p], cyt_score[valid_9p])

    out["discovery2_aneuploid_immune_erasure_tcga"] = {
        "n_high_tmb_ge10": int(hi_tmb.sum()),
        "cyt_z_low_fga": round(float(np.mean(cyt_lo_fga)), 4),
        "cyt_z_high_fga": round(float(np.mean(cyt_hi_fga)), 4),
        "cyt_welch_t": round(float(t_cyt), 3),
        "cyt_welch_p": float(p_cyt),
        "chr9p_copy_vs_cyt_r_in_hiTMB": round(float(r_9p_cyt), 4),
        "chr9p_copy_vs_cyt_p_in_hiTMB": float(p_9p_cyt),
        "tcga_pre_ici_os_unstratified_hr": round(float(fit_d2_unstrat["hr"][0]), 4),
        "tcga_pre_ici_os_unstratified_p": float(fit_d2_unstrat["p"][0]),
        "tcga_pre_ici_os_cancer_stratified_hr": round(float(fit_d2_strat["hr"][0]), 4),
        "tcga_pre_ici_os_cancer_stratified_p": float(fit_d2_strat["p"][0]),
    }

    # 4. Discovery #3: Non-CNS Epithelial Neural Stem-Cell Mimicry (Excluding CNS/Neuro/Melanoma)
    cns_neuro = {"LGG", "GBM", "PCPG", "SKCM", "UVM"}
    non_cns = np.array([c not in cns_neuro for c in cancers])
    l1cam = X_wc[:, fidx["L1CAM"]]
    rest = X_wc[:, fidx["REST"]]
    srrm4 = X_wc[:, fidx["SRRM4"]] if "SRRM4" in fidx else np.zeros(len(os_t))
    neuro_axis = (l1cam - 0.5 * rest + 0.5 * srrm4) / np.sqrt(1.5)
    fit_l1_noncns = fit_stratified_cox(
        np.column_stack([l1cam[non_cns], cov5[non_cns]]),
        dss_t[non_cns],
        dss_e[non_cns],
        strata[non_cns],
    )
    fit_neuro_noncns = fit_stratified_cox(
        np.column_stack([neuro_axis[non_cns], cov5[non_cns]]),
        dss_t[non_cns],
        dss_e[non_cns],
        strata[non_cns],
    )
    out["discovery3_non_cns_neural_mimicry"] = {
        "excluded_lineages": sorted(list(cns_neuro)),
        "l1cam_non_cns_dss": {
            "n": fit_l1_noncns["n"],
            "events": fit_l1_noncns["events"],
            "hr": round(fit_l1_noncns["hr"][0], 4),
            "ci95": [round(x, 4) for x in fit_l1_noncns["hr_ci95"][0]],
            "z": round(fit_l1_noncns["z"][0], 3),
            "p": fit_l1_noncns["p"][0],
        },
        "composite_L1CAM_SRRM4_minus_REST_non_cns_dss": {
            "n": fit_neuro_noncns["n"],
            "events": fit_neuro_noncns["events"],
            "hr": round(fit_neuro_noncns["hr"][0], 4),
            "ci95": [round(x, 4) for x in fit_neuro_noncns["hr_ci95"][0]],
            "z": round(fit_neuro_noncns["z"][0], 3),
            "p": fit_neuro_noncns["p"][0],
        },
    }

    # 5. Discovery #4: Tubulin Isotype Switching & Mitotic Motor Addiction
    tub_score = (X_wc[:, fidx["TUBA1C"]] + X_wc[:, fidx["TUBB6"]] + X_wc[:, fidx["TUBB3"]]) / np.sqrt(3.0)
    fit_tub = fit_stratified_cox(np.column_stack([tub_score, cov5]), dss_t, dss_e, strata)
    kif18a = X_wc[:, fidx["KIF18A"]]
    kifc1 = X_wc[:, fidx["KIFC1"]]
    tp53_tr = X_raw[:, fidx["TP53_TRUNC_mut"]]
    tp53_ms = X_raw[:, fidx["TP53_MISSENSE_mut"]]
    valid_p53 = np.isfinite(kif18a) & np.isfinite(tp53_tr) & np.isfinite(tp53_ms)
    wt_m = valid_p53 & (tp53_tr == 0) & (tp53_ms == 0)
    ms_m = valid_p53 & (tp53_ms == 1) & (tp53_tr == 0)
    tr_m = valid_p53 & (tp53_tr == 1)
    out["discovery4_tubulin_and_motors_tcga"] = {
        "tubulin_triad_TUBA1C_TUBB6_TUBB3_dss": {
            "n": fit_tub["n"],
            "events": fit_tub["events"],
            "hr": round(fit_tub["hr"][0], 4),
            "ci95": [round(x, 4) for x in fit_tub["hr_ci95"][0]],
            "z": round(fit_tub["z"][0], 3),
            "p": fit_tub["p"][0],
        },
        "kif18a_wc_z_by_tp53_allele": {
            "wt_mean": round(float(np.mean(kif18a[wt_m])), 4),
            "missense_mean": round(float(np.mean(kif18a[ms_m])), 4),
            "truncating_mean": round(float(np.mean(kif18a[tr_m])), 4),
            "p_trunc_vs_wt": float(stats.ttest_ind(kif18a[tr_m], kif18a[wt_m], equal_var=False).pvalue),
            "p_trunc_vs_missense": float(stats.ttest_ind(kif18a[tr_m], kif18a[ms_m], equal_var=False).pvalue),
        },
    }

    # 6. Discovery #5: Exhaustive Causal Inference & Confounding Audit of CD274_meth x Radiotherapy!
    rt = npz["rt_bin"].astype(np.float64)
    cd274_m = X_wc[:, fidx["CD274_meth"]]
    # Compute global CIMP (mean promoter methylation across all *_meth features per patient!)
    meth_cols = [i for i, nm in enumerate(names) if nm.endswith("_meth") and nm != "CD274_meth"]
    cimp_score = np.nanmean(X_wc[:, meth_cols], axis=1)
    idh1_mut = np.nan_to_num(X_raw[:, fidx["IDH1_R132H_mut"]], nan=0.0) if "IDH1_R132H_mut" in fidx else np.zeros(len(rt))

    valid_rt = np.isfinite(rt) & np.isfinite(cd274_m) & np.isfinite(dss_t) & (dss_t > 0) & np.isfinite(dss_e)

    # (a) Baseline full-cohort Stratified Cox
    X_rt_base = np.column_stack([cd274_m, rt, cd274_m * rt, cov5])
    fit_rt_base = fit_stratified_cox(X_rt_base, dss_t, dss_e, strata)

    # (b) Controlling simultaneously for Global CIMP Hypermethylation + IDH1_R132H!
    X_rt_cimp = np.column_stack([cd274_m, rt, cd274_m * rt, cimp_score, idh1_mut, cov5])
    fit_rt_cimp = fit_stratified_cox(X_rt_cimp, dss_t, dss_e, strata)

    # (c) Strictly Non-Glioma / Non-CNS Solid Carcinomas (dropping LGG & GBM completely!)
    non_glioma = np.array([c not in {"LGG", "GBM"} for c in cancers])
    fit_rt_nonglioma = fit_stratified_cox(
        X_rt_cimp[non_glioma], dss_t[non_glioma], dss_e[non_glioma], strata[non_glioma]
    )
    rt1_ng = non_glioma & (rt == 1)
    fit_rt1_ng_sub = fit_stratified_cox(
        np.column_stack([cd274_m[rt1_ng], cimp_score[rt1_ng], cov5[rt1_ng]]),
        dss_t[rt1_ng],
        dss_e[rt1_ng],
        strata[rt1_ng],
    )

    # (d) Immortal-Time Bias Elimination: 3-Month (>=3.0m) & 6-Month (>=6.0m) Landmark Survival!
    lm3 = dss_t >= 3.0
    lm6 = dss_t >= 6.0
    fit_rt_lm3 = fit_stratified_cox(X_rt_cimp[lm3], dss_t[lm3] - 3.0, dss_e[lm3], strata[lm3])
    fit_rt_lm6 = fit_stratified_cox(X_rt_cimp[lm6], dss_t[lm6] - 6.0, dss_e[lm6], strata[lm6])

    # (e) Propensity-Score Stabilized IPTW (Inverse Probability of Treatment Weighting) + 3m Landmark!
    # Estimate P(RT=1 | Cancer dummy + cov5 + cimp_score) via L2-regularized logistic regression
    v_iptw = valid_rt & np.isfinite(cimp_score) & np.all(np.isfinite(cov5), axis=1) & (dss_t >= 3.0)
    s_iptw = strata[v_iptw]
    uniq_s_i, s_inv_i = np.unique(s_iptw, return_inverse=True)
    cancer_dummies = np.eye(len(uniq_s_i))[s_inv_i][:, 1:]
    X_ps = np.column_stack([np.ones(int(v_iptw.sum())), cancer_dummies, cov5[v_iptw], cimp_score[v_iptw]])
    y_ps = rt[v_iptw]
    # Newton-Raphson logistic regression for propensity score
    w_ps = np.zeros(X_ps.shape[1])
    for _ in range(20):
        p_hat = np.clip(expit(X_ps @ w_ps), 1e-5, 1.0 - 1e-5)
        g = X_ps.T @ (y_ps - p_hat) - 1.0 * w_ps
        H = -(X_ps.T * (p_hat * (1.0 - p_hat))) @ X_ps - 1.0 * np.eye(X_ps.shape[1])
        step = np.linalg.solve(H, g)
        w_ps -= step
        if np.max(np.abs(step)) < 1e-6:
            break
    ps = np.clip(expit(X_ps @ w_ps), 0.05, 0.95)
    p_stratum = np.zeros_like(ps)
    for s_val in np.unique(s_inv_i):
        ms = s_inv_i == s_val
        p_stratum[ms] = np.clip(np.mean(y_ps[ms]), 0.05, 0.95)
    sw = np.where(y_ps == 1, p_stratum / ps, (1.0 - p_stratum) / (1.0 - ps))
    sw = np.clip(sw, 0.25, 4.0)
    fit_rt_iptw = fit_weighted_stratified_cox(
        X_rt_cimp[v_iptw], dss_t[v_iptw] - 3.0, dss_e[v_iptw], strata[v_iptw], sw
    )
    # Within-LGG IDH1 + 1p/19q codeletion subtype confounding check
    lgg_m = cancers == "LGG"
    arm1p = np.nan_to_num(X_raw[:, fidx["1p_arm"]], nan=0.0)
    arm19q = np.nan_to_num(X_raw[:, fidx["19q_arm"]], nan=0.0)
    fit_lgg_subtype_adj = fit_stratified_cox(
        np.column_stack([cd274_m[lgg_m], rt[lgg_m], (cd274_m * rt)[lgg_m], idh1_mut[lgg_m], arm1p[lgg_m], arm19q[lgg_m], cov5[lgg_m]]),
        dss_t[lgg_m],
        dss_e[lgg_m],
        strata[lgg_m],
    )

    # (f) Leave-One-Lineage-Out (LOLO) 33-cancer jackknife on CD274_meth x RT interaction
    lolo_hrs = {}
    for c_drop in uniq_cancers:
        keep_c = cancers != c_drop
        f_lolo = fit_stratified_cox(X_rt_base[keep_c], dss_t[keep_c], dss_e[keep_c], strata[keep_c])
        lolo_hrs[str(c_drop)] = {
            "hr_int": round(float(f_lolo["hr"][2]), 4),
            "p_int": float(f_lolo["p"][2]),
        }
    worst_drop = max(lolo_hrs.items(), key=lambda kv: kv[1]["p_int"])
    best_drop = min(lolo_hrs.items(), key=lambda kv: kv[1]["p_int"])

    # Also check Chronic IRDS - STING1 x RT under non-glioma + 3m landmark!
    irds = (X_wc[:, fidx["IRF7"]] + X_wc[:, fidx["IFNB1"]] + X_wc[:, fidx["ISG15"]] - X_wc[:, fidx["STING1"]]) / 2.0
    X_irds = np.column_stack([irds, rt, irds * rt, cimp_score, cov5])
    fit_irds_lm3 = fit_stratified_cox(X_irds[lm3], dss_t[lm3] - 3.0, dss_e[lm3], strata[lm3])
    fit_irds_ng = fit_stratified_cox(X_irds[non_glioma], dss_t[non_glioma], dss_e[non_glioma], strata[non_glioma])

    out["discovery5_rt_causal_bias_audit"] = {
        "baseline_cd274_meth_x_rt_dss": {
            "n": fit_rt_base["n"],
            "events": fit_rt_base["events"],
            "hr_int": round(fit_rt_base["hr"][2], 4),
            "ci95": [round(x, 4) for x in fit_rt_base["hr_ci95"][2]],
            "p_int": fit_rt_base["p"][2],
        },
        "cimp_and_idh1_adjusted_dss": {
            "n": fit_rt_cimp["n"],
            "hr_int": round(fit_rt_cimp["hr"][2], 4),
            "ci95": [round(x, 4) for x in fit_rt_cimp["hr_ci95"][2]],
            "p_int": fit_rt_cimp["p"][2],
        },
        "non_glioma_no_LGG_no_GBM_cimp_adjusted": {
            "n": fit_rt_nonglioma["n"],
            "events": fit_rt_nonglioma["events"],
            "hr_int": round(fit_rt_nonglioma["hr"][2], 4),
            "ci95": [round(x, 4) for x in fit_rt_nonglioma["hr_ci95"][2]],
            "p_int": fit_rt_nonglioma["p"][2],
            "rt1_subgroup_hr": round(fit_rt1_ng_sub["hr"][0], 4),
            "rt1_subgroup_p": fit_rt1_ng_sub["p"][0],
        },
        "landmark_3month_cimp_adjusted": {
            "n": fit_rt_lm3["n"],
            "events": fit_rt_lm3["events"],
            "hr_int": round(fit_rt_lm3["hr"][2], 4),
            "p_int": fit_rt_lm3["p"][2],
        },
        "landmark_6month_cimp_adjusted": {
            "n": fit_rt_lm6["n"],
            "events": fit_rt_lm6["events"],
            "hr_int": round(fit_rt_lm6["hr"][2], 4),
            "p_int": fit_rt_lm6["p"][2],
        },
        "iptw_stratum_stabilized_plus_3m_landmark": {
            "n": fit_rt_iptw["n"],
            "events": fit_rt_iptw["events"],
            "hr_int": round(fit_rt_iptw["hr"][2], 4),
            "ci95": [round(x, 4) for x in fit_rt_iptw["hr_ci95"][2]],
            "p_int": fit_rt_iptw["p"][2],
        },
        "within_LGG_IDH1_1p19q_subtype_deconfounded": {
            "n": fit_lgg_subtype_adj["n"],
            "events": fit_lgg_subtype_adj["events"],
            "hr_int": round(fit_lgg_subtype_adj["hr"][2], 4),
            "p_int": fit_lgg_subtype_adj["p"][2],
        },
        "lolo_jackknife_worst_dropped_lineage": {
            "dropped_cancer": worst_drop[0],
            "hr_int": worst_drop[1]["hr_int"],
            "p_int": worst_drop[1]["p_int"],
        },
        "lolo_jackknife_strongest_dropped_lineage": {
            "dropped_cancer": best_drop[0],
            "hr_int": best_drop[1]["hr_int"],
            "p_int": best_drop[1]["p_int"],
        },
        "chronic_irds_minus_sting1_x_rt": {
            "landmark_3m_hr_int": round(fit_irds_lm3["hr"][2], 4),
            "landmark_3m_p_int": fit_irds_lm3["p"][2],
            "non_glioma_hr_int": round(fit_irds_ng["hr"][2], 4),
            "non_glioma_p_int": fit_irds_ng["p"][2],
        },
    }

    # 7. Discovery #6: BAK1 mRNA vs RPPA Protein & TP53 Allelic Neutralization LOLO Audit
    bak_m = X_wc[:, fidx["BAK1"]]
    bak_p = X_wc[:, fidx["BAK1_rppa"]]
    bak_d = X_wc[:, fidx["BAK1_dptm"]]
    fit_bak_m = fit_stratified_cox(np.column_stack([bak_m, cov5]), os_t, os_e, strata)
    fit_bak_p = fit_stratified_cox(np.column_stack([bak_p, cov5]), os_t, os_e, strata)
    fit_bak_d = fit_stratified_cox(np.column_stack([bak_d, cov5]), os_t, os_e, strata)

    lolo_bak = {}
    for c_drop in uniq_cancers:
        keep_c = cancers != c_drop
        fb = fit_stratified_cox(np.column_stack([bak_d[keep_c], cov5[keep_c]]), os_t[keep_c], os_e[keep_c], strata[keep_c])
        lolo_bak[str(c_drop)] = {"hr": round(float(fb["hr"][0]), 4), "p": float(fb["p"][0])}
    worst_bak = max(lolo_bak.items(), key=lambda kv: kv[1]["p"])

    out["discovery6_bak1_tp53_audit"] = {
        "bak1_mrna_multivar_os": {"hr": round(fit_bak_m["hr"][0], 4), "p": fit_bak_m["p"][0]},
        "bak1_rppa_multivar_os": {"hr": round(fit_bak_p["hr"][0], 4), "p": fit_bak_p["p"][0]},
        "bak1_dptm_multivar_os": {
            "n": fit_bak_d["n"],
            "events": fit_bak_d["events"],
            "hr": round(fit_bak_d["hr"][0], 4),
            "ci95": [round(x, 4) for x in fit_bak_d["hr_ci95"][0]],
            "p": fit_bak_d["p"][0],
        },
        "bak1_dptm_lolo_worst_drop": {"dropped": worst_bak[0], **worst_bak[1]},
    }

    out["elapsed_sec"] = round(time.time() - t0, 2)
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
