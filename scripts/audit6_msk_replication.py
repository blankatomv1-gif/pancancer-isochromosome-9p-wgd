#!/usr/bin/env python3
"""
External Replication Audit 1 (`audit6_msk_replication.py`):
Rigorous Non-TCGA Validation of Flagship Pan-Cancer Discoveries #1, #2, and #6
Across Independent Memorial Sloan Kettering Clinical Sequencing Cohorts via cBioPortal REST API:
  1. Discovery #1: Centromeric Polarity Asymmetry (`5p+/5q-`, `8p-/8q+`) & Metastatic Selection
     in `msk_met_2021` (MSK MetTropism, Cell 2021; N = 25,775 non-TCGA tumors), tested on BOTH:
       (a) `msk_met_2021_cna` discrete gene-level CNA across all N = 25,775 profiled tumors, and
       (b) Exact sample-matched MSK-IMPACT FACETS chromosome-arm CNA (`msk_impact_50k_2026_armlevel_cna`).
  2. Discovery #2: Aneuploid Immune / Checkpoint-Inhibitor Survival Erasure in `tmb_mskcc_2018`
     (Samstein et al., Nat Genet 2019; N = 1,661 anti-PD-1 / anti-CTLA-4 treated MSKCC patients),
     linked by exact `P-00xxxxx` sample/patient IDs to `FGA`, `9p21` (`CDKN2A`/`CDKN2B`), and
     `6p` (`HLA-A`/`HLA-B` + FACETS `9p`/`6p` arm loss & allele-specific `HLA` LOH).
  3. Discovery #6 (Genomic Arm): `TP53` Truncating (Nonsense/Frameshift/Splice) vs `TP53` Missense
     vs `TP53` WT across N = 25,775 tumors in `msk_met_2021` (`FGA`, Metastasis rate, and
     `CANCER_TYPE`-stratified Overall Survival).

Zero fabrication. Zero TCGA overlap (programmatically verified).
"""

import os
import sys
import json
import time
import warnings
from collections import Counter, defaultdict

import numpy as np
import requests
from scipy import stats, optimize

warnings.filterwarnings("ignore")

BASE_DIR = "."
CACHE_DIR = os.path.join(BASE_DIR, "data", "msk_cbioportal_cache")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
OUT_JSON = os.path.join(RESULTS_DIR, "audit6_msk_external.json")
TCGA_META_JSON = os.path.join(BASE_DIR, "data", "swarm300_metadata.json")

os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

sys.path.insert(0, BASE_DIR)
from swarm300_cox_validator import fit_stratified_cox

CBIOPORTAL_API = "https://www.cbioportal.org/api"


# =============================================================================
# 0. Reproducible cBioPortal REST API Fetcher with Local Disk Cache
# =============================================================================

def api_fetch_cached(cache_name: str, method: str, endpoint: str, payload=None, refresh: bool = False):
    cache_path = os.path.join(CACHE_DIR, f"{cache_name}.json")
    if (not refresh) and os.path.exists(cache_path):
        with open(cache_path, "r") as f:
            return json.load(f)

    url = f"{CBIOPORTAL_API}{endpoint}"
    for attempt in range(4):
        try:
            if method.upper() == "GET":
                resp = requests.get(url, timeout=90, headers={"Accept": "application/json"})
            else:
                resp = requests.post(
                    url,
                    json=payload,
                    timeout=90,
                    headers={"Accept": "application/json", "Content-Type": "application/json"},
                )
            resp.raise_for_status()
            data = resp.json()
            with open(cache_path, "w") as f:
                json.dump(data, f)
            return data
        except Exception as exc:
            if attempt == 3:
                raise RuntimeError(f"Failed cBioPortal request {method} {url}: {exc}") from exc
            time.sleep(2.0 * (attempt + 1))


# =============================================================================
# 1. Exact Statistical Estimators (Binomial, CMH, FE-Logistic, Stratified Cox, FE-OLS)
# =============================================================================

def exact_binomial_asymmetry(n_canonical: int, n_inverse: int):
    from scipy.special import gammaln
    total = int(n_canonical + n_inverse)
    if total == 0:
        return {
            "n_canonical": 0,
            "n_inverse": 0,
            "n_discordant_total": 0,
            "ratio_canonical_to_inverse": None,
            "canonical_fraction": None,
            "binom_two_sided_p": 1.0,
            "binom_two_sided_log10_p": 0.0,
        }
    bt = stats.binomtest(int(n_canonical), total, p=0.5, alternative="two-sided")
    ci = bt.proportion_ci(confidence_level=0.95, method="exact")
    ratio = float(n_canonical) / float(n_inverse) if n_inverse > 0 else float("inf")
    # Exact log10 two-sided binomial p-value (immune to float64 underflow < 1e-308)
    k_min = min(int(n_canonical), int(n_inverse))
    log_terms = [
        gammaln(total + 1) - gammaln(j + 1) - gammaln(total - j + 1) - total * np.log(2.0)
        for j in range(k_min + 1)
    ]
    m_max = max(log_terms)
    log_one_tail = m_max + np.log(sum(np.exp(lt - m_max) for lt in log_terms))
    log_two_sided = min(0.0, np.log(2.0) + log_one_tail)
    log10_p = float(log_two_sided / np.log(10.0))
    return {
        "n_canonical": int(n_canonical),
        "n_inverse": int(n_inverse),
        "n_discordant_total": total,
        "ratio_canonical_to_inverse": round(ratio, 4) if np.isfinite(ratio) else "inf",
        "canonical_fraction": round(float(n_canonical) / total, 6),
        "canonical_fraction_ci95_exact": [round(float(ci.low), 6), round(float(ci.high), 6)],
        "binom_two_sided_p": float(bt.pvalue),
        "binom_two_sided_log10_p": round(log10_p, 3),
    }


def cmh_stratified_test(exposed: np.ndarray, outcome: np.ndarray, strata: np.ndarray):
    """
    Exact Cochran-Mantel-Haenszel (CMH) common odds ratio across CANCER_TYPE strata
    with Robins-Breslow-Greenland (1986) 95% confidence interval and MH chi-square p-value.
    """
    valid = np.isfinite(exposed) & np.isfinite(outcome) & (strata != "") & (strata != "NA")
    x = (exposed[valid] > 0.5).astype(np.int64)
    y = (outcome[valid] > 0.5).astype(np.int64)
    s = strata[valid]

    # Also compute unadjusted 2x2 Fisher exact
    a_tot = int(np.sum((x == 1) & (y == 1)))
    b_tot = int(np.sum((x == 1) & (y == 0)))
    c_tot = int(np.sum((x == 0) & (y == 1)))
    d_tot = int(np.sum((x == 0) & (y == 0)))
    unadj_or, unadj_p = stats.fisher_exact([[a_tot, b_tot], [c_tot, d_tot]])

    R = 0.0
    S_val = 0.0
    P_rbg = 0.0
    Q_rbg = 0.0
    U_rbg = 0.0
    mh_num = 0.0
    mh_var = 0.0
    n_informative_strata = 0
    n_in_informative = 0

    for sc in np.unique(s):
        m = s == sc
        nk = int(np.sum(m))
        if nk < 2:
            continue
        xk = x[m]
        yk = y[m]
        a = float(np.sum((xk == 1) & (yk == 1)))
        b = float(np.sum((xk == 1) & (yk == 0)))
        c = float(np.sum((xk == 0) & (yk == 1)))
        d = float(np.sum((xk == 0) & (yk == 0)))
        r1 = a + b
        r0 = c + d
        c1 = a + c
        c0 = b + d
        if r1 == 0 or r0 == 0 or c1 == 0 or c0 == 0:
            continue

        n_informative_strata += 1
        n_in_informative += nk

        R += (a * d) / nk
        S_val += (b * c) / nk
        P_rbg += ((a + d) * a * d) / (nk ** 2)
        Q_rbg += ((a + d) * b * c + (b + c) * a * d) / (nk ** 2)
        U_rbg += ((b + c) * b * c) / (nk ** 2)

        e_a = (r1 * c1) / nk
        v_a = (r1 * r0 * c1 * c0) / ((nk ** 2) * (nk - 1.0))
        mh_num += (a - e_a)
        mh_var += v_a

    if R <= 0 or S_val <= 0 or mh_var <= 0:
        return {
            "n_total": int(len(x)),
            "n_informative": int(n_in_informative),
            "n_strata_informative": int(n_informative_strata),
            "exposed_outcome_rate": round(a_tot / max(a_tot + b_tot, 1), 6),
            "unexposed_outcome_rate": round(c_tot / max(c_tot + d_tot, 1), 6),
            "counts_2x2": {"exp_pos": a_tot, "exp_neg": b_tot, "unexp_pos": c_tot, "unexp_neg": d_tot},
            "unadjusted_or": float(unadj_or) if np.isfinite(unadj_or) else None,
            "unadjusted_fisher_p": float(unadj_p),
            "cmh_or": None,
            "cmh_ci95": None,
            "cmh_z": None,
            "cmh_p": None,
        }

    or_mh = R / S_val
    var_log_or = (P_rbg / (2.0 * (R ** 2))) + (Q_rbg / (2.0 * R * S_val)) + (U_rbg / (2.0 * (S_val ** 2)))
    se_log_or = float(np.sqrt(max(var_log_or, 1e-15)))
    ci_lo = float(np.exp(np.log(or_mh) - 1.96 * se_log_or))
    ci_hi = float(np.exp(np.log(or_mh) + 1.96 * se_log_or))
    z_mh = float(mh_num / np.sqrt(mh_var))
    p_mh = float(2.0 * stats.norm.sf(abs(z_mh)))

    return {
        "n_total": int(len(x)),
        "n_informative": int(n_in_informative),
        "n_strata_informative": int(n_informative_strata),
        "exposed_n": int(a_tot + b_tot),
        "exposed_events": int(a_tot),
        "exposed_outcome_rate": round(a_tot / max(a_tot + b_tot, 1), 6),
        "unexposed_n": int(c_tot + d_tot),
        "unexposed_events": int(c_tot),
        "unexposed_outcome_rate": round(c_tot / max(c_tot + d_tot, 1), 6),
        "unadjusted_or": round(float(unadj_or), 5) if np.isfinite(unadj_or) else "inf",
        "unadjusted_fisher_p": float(unadj_p),
        "cmh_or": round(float(or_mh), 5),
        "cmh_ci95": [round(ci_lo, 5), round(ci_hi, 5)],
        "cmh_z": round(z_mh, 4),
        "cmh_p": p_mh,
    }


def fit_cancer_fe_logistic(X_vars: np.ndarray, var_names: list, y_bin: np.ndarray, strata: np.ndarray):
    """
    Exact Newton-Raphson multivariable logistic regression with CANCER_TYPE fixed effects.
    Applies zero penalty to primary covariates X_vars and tiny 1e-5 ridge to cancer fixed effects
    for numerical stability on sparse strata. Drops strata with zero outcome variance.
    """
    valid = np.all(np.isfinite(X_vars), axis=1) & np.isfinite(y_bin) & (strata != "")
    Xv = X_vars[valid].astype(np.float64)
    yv = (y_bin[valid] > 0.5).astype(np.float64)
    sv = strata[valid]

    keep = np.zeros(len(yv), dtype=bool)
    kept_cancers = []
    for c in np.unique(sv):
        mc = sv == c
        if np.sum(mc) >= 5 and np.sum(yv[mc] == 1) >= 1 and np.sum(yv[mc] == 0) >= 1:
            keep |= mc
            kept_cancers.append(c)
    if len(kept_cancers) == 0:
        return None

    Xv = Xv[keep]
    yv = yv[keep]
    sv = sv[keep]
    n, p_feat = Xv.shape

    # Cancer fixed-effect indicator matrix (one column per cancer type, no global intercept needed)
    _, c_inv = np.unique(sv, return_inverse=True)
    n_c = len(kept_cancers)
    C_mat = np.zeros((n, n_c), dtype=np.float64)
    C_mat[np.arange(n), c_inv] = 1.0

    X_full = np.hstack([Xv, C_mat])
    p_tot = X_full.shape[1]
    pen = np.zeros(p_tot, dtype=np.float64)
    pen[:p_feat] = 1e-6
    pen[p_feat:] = 1e-5

    beta = np.zeros(p_tot, dtype=np.float64)
    # Initialize cancer intercepts at empirical log-odds
    for j in range(n_c):
        mj = c_inv == j
        pj = np.clip(np.mean(yv[mj]), 0.01, 0.99)
        beta[p_feat + j] = np.log(pj / (1.0 - pj))

    for _ in range(30):
        eta = np.clip(X_full @ beta, -25.0, 25.0)
        p_hat = 1.0 / (1.0 + np.exp(-eta))
        w = np.maximum(p_hat * (1.0 - p_hat), 1e-10)
        grad = X_full.T @ (yv - p_hat) - pen * beta
        H = (X_full.T * w[None, :]) @ X_full + np.diag(pen)
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            break
        max_s = float(np.max(np.abs(step)))
        if max_s > 2.0:
            step *= 2.0 / max_s
        beta += step
        if float(np.max(np.abs(step))) < 1e-7:
            break

    eta = np.clip(X_full @ beta, -25.0, 25.0)
    p_hat = 1.0 / (1.0 + np.exp(-eta))
    w = np.maximum(p_hat * (1.0 - p_hat), 1e-10)
    H = (X_full.T * w[None, :]) @ X_full + np.diag(pen)
    try:
        cov = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return None

    out_terms = {}
    for j, nm in enumerate(var_names):
        bj = float(beta[j])
        sej = float(np.sqrt(max(cov[j, j], 1e-15)))
        zj = bj / sej
        pj = float(2.0 * stats.norm.sf(abs(zj)))
        out_terms[nm] = {
            "beta": round(bj, 5),
            "se": round(sej, 5),
            "or": round(float(np.exp(np.clip(bj, -10, 10))), 5),
            "or_ci95": [
                round(float(np.exp(np.clip(bj - 1.96 * sej, -10, 10))), 5),
                round(float(np.exp(np.clip(bj + 1.96 * sej, -10, 10))), 5),
            ],
            "z": round(zj, 4),
            "p": pj,
        }
    return {
        "n": int(n),
        "events": int(np.sum(yv)),
        "n_cancer_strata": int(n_c),
        "terms": out_terms,
    }


def fit_cancer_fe_ols(X_vars: np.ndarray, var_names: list, y_cont: np.ndarray, strata: np.ndarray):
    """
    Exact within-CANCER_TYPE demeaned Fixed-Effects OLS with HC1 heteroskedasticity-robust SEs.
    """
    valid = np.all(np.isfinite(X_vars), axis=1) & np.isfinite(y_cont) & (strata != "")
    Xv = X_vars[valid].astype(np.float64).copy()
    yv = y_cont[valid].astype(np.float64).copy()
    sv = strata[valid]

    keep = np.zeros(len(yv), dtype=bool)
    n_c = 0
    for c in np.unique(sv):
        mc = sv == c
        if np.sum(mc) >= 3:
            keep |= mc
            n_c += 1
    Xv = Xv[keep]
    yv = yv[keep]
    sv = sv[keep]
    n, k = Xv.shape

    # Demean within each cancer stratum (Frisch-Waugh-Lovell exact FE absorption)
    for c in np.unique(sv):
        mc = sv == c
        yv[mc] -= np.mean(yv[mc])
        Xv[mc] -= np.mean(Xv[mc], axis=0, keepdims=True)

    XtX_inv = np.linalg.pinv(Xv.T @ Xv)
    beta = XtX_inv @ (Xv.T @ yv)
    resid = yv - Xv @ beta
    dof = max(n - n_c - k, 1)
    # HC1 robust covariance adjusted for absorbed cancer FEs
    scale = float(n) / float(dof)
    meat = (Xv.T * (resid ** 2)[None, :]) @ Xv
    cov_hc1 = scale * (XtX_inv @ meat @ XtX_inv)

    terms = {}
    for j, nm in enumerate(var_names):
        bj = float(beta[j])
        sej = float(np.sqrt(max(cov_hc1[j, j], 1e-16)))
        tj = bj / sej
        pj = float(2.0 * stats.t.sf(abs(tj), df=dof))
        terms[nm] = {
            "beta": round(bj, 6),
            "se_hc1": round(sej, 6),
            "ci95": [round(bj - 1.96 * sej, 6), round(bj + 1.96 * sej, 6)],
            "t": round(tj, 4),
            "p": pj,
        }
    return {"n": int(n), "n_cancer_strata": int(n_c), "terms": terms}


def run_cox_suite(
    X_vars: np.ndarray,
    var_names: list,
    times: np.ndarray,
    events: np.ndarray,
    strata: np.ndarray,
    min_stratum_events: int = 2,
    min_stratum_n: int = 5,
):
    """
    Wrapper around `fit_stratified_cox` from `swarm300_cox_validator.py`.
    When min_stratum_events==2 and min_stratum_n==5, calls `fit_stratified_cox` directly.
    Also supports min_stratum_events==1 / min_stratum_n==2 for small immunotherapy subgroup checks.
    """
    if min_stratum_events == 2 and min_stratum_n == 5:
        res = fit_stratified_cox(X_vars, times, events, strata)
    else:
        # Exact same Breslow partial likelihood Newton-Raphson with relaxed stratum threshold
        valid = (
            np.all(np.isfinite(X_vars), axis=1)
            & np.isfinite(times)
            & np.isfinite(events)
            & (times > 0)
        )
        Xv = X_vars[valid].astype(np.float64)
        tv = times[valid].astype(np.float64)
        ev = events[valid].astype(np.float64)
        sv = strata[valid]
        n, p = Xv.shape
        if n < p + 10 or np.sum(ev) < max(8, p * 2):
            return None
        strata_groups = []
        for c in np.unique(sv):
            idx = np.where(sv == c)[0]
            if len(idx) < min_stratum_n or np.sum(ev[idx]) < min_stratum_events:
                continue
            ord_asc = np.argsort(tv[idx], kind="mergesort")
            Xc = Xv[idx[ord_asc]]
            tc = tv[idx[ord_asc]]
            ec = ev[idx[ord_asc]]
            uniq_t, inv_idx = np.unique(tc, return_inverse=True)
            strata_groups.append((Xc, tc, ec, uniq_t, inv_idx))
        if not strata_groups:
            return None
        n_used = sum(len(g[1]) for g in strata_groups)
        ev_used = int(sum(np.sum(g[2]) for g in strata_groups))
        l2_reg = 1e-4
        beta = np.zeros(p, dtype=np.float64)
        for _ in range(28):
            grad = -l2_reg * beta
            hess = -l2_reg * np.eye(p, dtype=np.float64)
            for Xc, tc, ec, uniq_t, inv_idx in strata_groups:
                eta = np.clip(Xc @ beta, -25.0, 25.0)
                w = np.exp(eta)
                wX = Xc * w[:, None]
                m_u = len(uniq_t)
                w_u = np.bincount(inv_idx, weights=w, minlength=m_u)
                d_u = np.bincount(inv_idx, weights=ec, minlength=m_u)
                S0 = np.cumsum(w_u[::-1])[::-1]
                ev_u = np.where(d_u > 0)[0]
                if len(ev_u) == 0:
                    continue
                wX_u = np.zeros((m_u, p), dtype=np.float64)
                np.add.at(wX_u, inv_idx, wX)
                S1 = np.cumsum(wX_u[::-1], axis=0)[::-1]
                grad += ec @ Xc - np.sum((d_u[ev_u, None] / S0[ev_u, None]) * S1[ev_u], axis=0)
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
            step_norm = float(np.max(np.abs(step)))
            if step_norm > 1.5:
                step = step * (1.5 / step_norm)
            beta += step
            if float(np.max(np.abs(step))) < 1e-6:
                break
        try:
            cov = np.linalg.inv(-hess)
        except np.linalg.LinAlgError:
            return None
        se = np.sqrt(np.maximum(np.diag(cov), 1e-14))
        z = beta / se
        pval = 2.0 * stats.norm.sf(np.abs(z))
        hr = np.exp(np.clip(beta, -10.0, 10.0))
        hr_lo = np.exp(np.clip(beta - 1.96 * se, -10.0, 10.0))
        hr_hi = np.exp(np.clip(beta + 1.96 * se, -10.0, 10.0))
        res = {
            "n": int(n_used),
            "events": int(ev_used),
            "n_strata": len(strata_groups),
            "beta": beta.tolist(),
            "se": se.tolist(),
            "z": z.tolist(),
            "p": pval.tolist(),
            "hr": hr.tolist(),
            "hr_ci95": [[float(lo), float(hi)] for lo, hi in zip(hr_lo, hr_hi)],
        }

    if res is None:
        return None
    terms = {}
    for j, nm in enumerate(var_names):
        terms[nm] = {
            "beta": round(float(res["beta"][j]), 5),
            "se": round(float(res["se"][j]), 5),
            "hr": round(float(res["hr"][j]), 5),
            "hr_ci95": [round(float(res["hr_ci95"][j][0]), 5), round(float(res["hr_ci95"][j][1]), 5)],
            "z": round(float(res["z"][j]), 4),
            "p": float(res["p"][j]),
        }
    return {
        "n": int(res["n"]),
        "events": int(res["events"]),
        "n_strata": int(res["n_strata"]),
        "terms": terms,
    }


def km_median_os(times: np.ndarray, events: np.ndarray):
    """Exact Kaplan-Meier median survival time (months)."""
    valid = np.isfinite(times) & np.isfinite(events) & (times >= 0)
    t = times[valid]
    e = events[valid]
    if len(t) == 0:
        return None
    uniq_t = np.unique(t[e == 1])
    surv = 1.0
    for ut in np.sort(uniq_t):
        at_risk = np.sum(t >= ut)
        deaths = np.sum((t == ut) & (e == 1))
        if at_risk > 0:
            surv *= (1.0 - deaths / at_risk)
            if surv <= 0.5:
                return round(float(ut), 3)
    return "NR"


def zscore_valid(arr: np.ndarray, mask: np.ndarray = None):
    out = np.full(len(arr), np.nan, dtype=np.float64)
    m = np.isfinite(arr) if mask is None else (np.isfinite(arr) & mask)
    if np.sum(m) < 2:
        return out
    mu = float(np.mean(arr[m]))
    sd = float(np.std(arr[m]))
    if sd < 1e-12:
        sd = 1.0
    out[m] = (arr[m] - mu) / sd
    return out


def impute_within_cancer_median(arr: np.ndarray, strata: np.ndarray):
    out = arr.astype(np.float64).copy()
    glob_med = float(np.nanmedian(out)) if np.any(np.isfinite(out)) else 0.0
    for c in np.unique(strata):
        mc = strata == c
        fin = mc & np.isfinite(out)
        med = float(np.median(out[fin])) if np.any(fin) else glob_med
        out[mc & ~np.isfinite(out)] = med
    return out


# =============================================================================
# 2. Main Audit Pipeline
# =============================================================================

def main():
    t_start = time.time()
    refresh = "--refresh" in sys.argv
    print("=" * 80)
    print("EXTERNAL REPLICATION AUDIT 1: MSK-MET (N=25,775) & MSK-ICI (N=1,661)")
    print("=" * 80)

    # -------------------------------------------------------------------------
    # STEP 0: Fetch `msk_met_2021` & `tmb_mskcc_2018` & Verify ZERO TCGA Overlap
    # -------------------------------------------------------------------------
    print("[Step 0] Fetching MSK-MET (msk_met_2021) and MSK-ICI (tmb_mskcc_2018) sample & clinical tables...")
    met_samples_raw = api_fetch_cached(
        "msk_met_2021_samples", "GET", "/studies/msk_met_2021/samples?projection=SUMMARY", refresh=refresh
    )
    met_cna_sample_ids = api_fetch_cached(
        "msk_met_2021_cna_sids", "GET", "/sample-lists/msk_met_2021_cna/sample-ids", refresh=refresh
    )
    met_seq_sample_ids = api_fetch_cached(
        "msk_met_2021_seq_sids", "GET", "/sample-lists/msk_met_2021_sequenced/sample-ids", refresh=refresh
    )
    met_clin_s = api_fetch_cached(
        "msk_met_2021_clin_sample",
        "GET",
        "/studies/msk_met_2021/clinical-data?clinicalDataType=SAMPLE&projection=SUMMARY",
        refresh=refresh,
    )
    met_clin_p = api_fetch_cached(
        "msk_met_2021_clin_patient",
        "GET",
        "/studies/msk_met_2021/clinical-data?clinicalDataType=PATIENT&projection=SUMMARY",
        refresh=refresh,
    )

    tmb_samples_raw = api_fetch_cached(
        "tmb_mskcc_2018_samples", "GET", "/studies/tmb_mskcc_2018/samples?projection=SUMMARY", refresh=refresh
    )
    tmb_clin_s = api_fetch_cached(
        "tmb_mskcc_2018_clin_sample",
        "GET",
        "/studies/tmb_mskcc_2018/clinical-data?clinicalDataType=SAMPLE&projection=SUMMARY",
        refresh=refresh,
    )
    tmb_clin_p = api_fetch_cached(
        "tmb_mskcc_2018_clin_patient",
        "GET",
        "/studies/tmb_mskcc_2018/clinical-data?clinicalDataType=PATIENT&projection=SUMMARY",
        refresh=refresh,
    )

    # Verify zero TCGA overlap against local TCGA metadata & TCGA- prefix
    tcga_barcodes, tcga_patients = set(), set()
    if os.path.exists(TCGA_META_JSON):
        with open(TCGA_META_JSON, "r") as f:
            tmeta = json.load(f)
        for b in tmeta.get("samples", tmeta.get("sample_ids", [])):
            tcga_barcodes.add(str(b))
            tcga_patients.add(str(b)[:12])

    met_sids = [s["sampleId"] for s in met_samples_raw]
    met_pids = [s["patientId"] for s in met_samples_raw]
    tmb_sids = [s["sampleId"] for s in tmb_samples_raw]
    tmb_pids = [s["patientId"] for s in tmb_samples_raw]

    tcga_overlap_check = {
        "msk_met_2021_n_samples": len(met_sids),
        "msk_met_2021_n_unique_patients": len(set(met_pids)),
        "msk_met_2021_n_cna_profiled": len(met_cna_sample_ids),
        "msk_met_2021_n_mutation_profiled": len(met_seq_sample_ids),
        "msk_met_2021_tcga_prefix_matches": sum(s.upper().startswith("TCGA") or p.upper().startswith("TCGA") for s, p in zip(met_sids, met_pids)),
        "msk_met_2021_local_tcga_id_overlap": len((set(met_sids) | set(met_pids)) & (tcga_barcodes | tcga_patients)),
        "tmb_mskcc_2018_n_samples": len(tmb_sids),
        "tmb_mskcc_2018_n_unique_patients": len(set(tmb_pids)),
        "tmb_mskcc_2018_tcga_prefix_matches": sum(s.upper().startswith("TCGA") or p.upper().startswith("TCGA") for s, p in zip(tmb_sids, tmb_pids)),
        "tmb_mskcc_2018_local_tcga_id_overlap": len((set(tmb_sids) | set(tmb_pids)) & (tcga_barcodes | tcga_patients)),
    }
    assert tcga_overlap_check["msk_met_2021_tcga_prefix_matches"] == 0
    assert tcga_overlap_check["tmb_mskcc_2018_tcga_prefix_matches"] == 0
    print(f"  Verified ZERO TCGA overlap: msk_met_2021 N={len(met_sids)}, tmb_mskcc_2018 N={len(tmb_sids)}")

    # Build aligned arrays for `msk_met_2021` (N = 25,775)
    n_met = len(met_samples_raw)
    met_sid_to_idx = {s["sampleId"]: i for i, s in enumerate(met_samples_raw)}
    met_pid_to_idx = {s["patientId"]: i for i, s in enumerate(met_samples_raw)}

    met_cancer = np.array([""] * n_met, dtype=object)
    met_sample_type = np.array([""] * n_met, dtype=object)
    met_msi_type = np.array([""] * n_met, dtype=object)
    met_gene_panel = np.array([""] * n_met, dtype=object)
    met_is_dist_met = np.array([""] * n_met, dtype=object)
    met_fga = np.full(n_met, np.nan, dtype=np.float64)
    met_tmb = np.full(n_met, np.nan, dtype=np.float64)
    met_purity = np.full(n_met, np.nan, dtype=np.float64)
    met_site_count = np.full(n_met, np.nan, dtype=np.float64)

    for r in met_clin_s:
        idx = met_sid_to_idx.get(r["sampleId"])
        if idx is None:
            continue
        aid = r["clinicalAttributeId"]
        val = r["value"]
        if aid == "CANCER_TYPE":
            met_cancer[idx] = str(val)
        elif aid == "SAMPLE_TYPE":
            met_sample_type[idx] = str(val)
        elif aid == "MSI_TYPE":
            met_msi_type[idx] = str(val)
        elif aid == "GENE_PANEL":
            met_gene_panel[idx] = str(val)
        elif aid == "IS_DIST_MET_MAPPED":
            met_is_dist_met[idx] = str(val)
        elif aid in ("FGA", "FRACTION_GENOME_ALTERED"):
            try:
                if np.isnan(met_fga[idx]):
                    met_fga[idx] = float(val)
            except ValueError:
                pass
        elif aid == "TMB_NONSYNONYMOUS":
            try:
                met_tmb[idx] = float(val)
            except ValueError:
                pass
        elif aid == "TUMOR_PURITY":
            try:
                met_purity[idx] = float(val)
            except ValueError:
                pass
        elif aid == "MET_SITE_COUNT":
            try:
                met_site_count[idx] = float(val)
            except ValueError:
                pass

    met_os_months = np.full(n_met, np.nan, dtype=np.float64)
    met_os_event = np.full(n_met, np.nan, dtype=np.float64)
    met_age = np.full(n_met, np.nan, dtype=np.float64)
    met_sex_male = np.full(n_met, np.nan, dtype=np.float64)

    for r in met_clin_p:
        idx = met_pid_to_idx.get(r["patientId"])
        if idx is None:
            continue
        aid = r["clinicalAttributeId"]
        val = r["value"]
        if aid == "OS_MONTHS":
            try:
                met_os_months[idx] = float(val)
            except ValueError:
                pass
        elif aid == "OS_STATUS":
            if str(val).startswith("1"):
                met_os_event[idx] = 1.0
            elif str(val).startswith("0"):
                met_os_event[idx] = 0.0
        elif aid == "AGE_AT_SEQUENCING":
            try:
                met_age[idx] = float(val)
            except ValueError:
                pass
        elif aid == "SEX":
            if str(val) == "Male":
                met_sex_male[idx] = 1.0
            elif str(val) == "Female":
                met_sex_male[idx] = 0.0

    met_is_metastasis = np.where(
        met_sample_type == "Metastasis",
        1.0,
        np.where(met_sample_type == "Primary", 0.0, np.nan),
    )

    # Precompute standardized clinical covariates for `msk_met_2021`
    met_age_z = zscore_valid(impute_within_cancer_median(met_age, met_cancer))
    met_sex_z = zscore_valid(impute_within_cancer_median(met_sex_male, met_cancer))
    met_pur_z = zscore_valid(impute_within_cancer_median(met_purity, met_cancer))
    met_logtmb_z = zscore_valid(impute_within_cancer_median(np.log1p(np.maximum(0.0, met_tmb)), met_cancer))
    met_fga_z = zscore_valid(impute_within_cancer_median(met_fga, met_cancer))

    # =========================================================================
    # STEP 1: Discovery #1 — Centromeric Polarity Asymmetry in `msk_met_2021`
    # =========================================================================
    print("[Step 1] Auditing Discovery #1: Centromeric Polarity Asymmetry & Metastatic Selection in msk_met_2021...")

    # Candidate genes requested in prompt + IMPACT468 distal 8p DUSP4 (8p12)
    candidate_genes = {
        # Chr 5p
        "TERT": (7015, "5p15.33"),
        "SDHA": (6389, "5p15.33"),
        "DROSHA": (29102, "5p13.3"),
        "IL7R": (3575, "5p13.2"),
        "RICTOR": (253260, "5p13.1"),
        # Chr 5q
        "APC": (324, "5q22.2"),
        "RAD50": (10111, "5q31.1"),
        "PIK3R1": (5295, "5q13.1"),
        "NPM1": (4869, "5q35.1"),
        "MAP3K1": (4214, "5q11.2"),
        # Chr 8p (distal vs pericentromeric 8p11.23)
        "WRN": (7486, "8p12_not_on_panel"),
        "TNFRSF10B": (8795, "8p21.3_not_on_panel"),
        "TNFRSF10C": (8794, "8p21.3_not_on_panel"),
        "PPP2R2A": (5520, "8p21.2_not_on_panel"),
        "NKX3-1": (4824, "8p21.2"),
        "DUSP4": (1846, "8p12"),
        "FGFR1": (2260, "8p11.23_pericentromeric_amplicon"),
        # Chr 8q
        "MYC": (4609, "8q24.21"),
        "RAD21": (5885, "8q24.11"),
        "NBN": (4683, "8q21.3"),
        "PTK2": (5747, "8q24.3_not_on_panel"),
        # Chr 9p
        "CDKN2A": (1029, "9p21.3"),
        "CDKN2B": (1030, "9p21.3"),
        "MTAP": (4507, "9p21.3"),
        "JAK2": (3717, "9p24.1"),
        # Chr 6p
        "HLA-A": (3105, "6p22.1"),
        "HLA-B": (3106, "6p21.33"),
        "HLA-C": (3107, "6p21.33"),
        "CCND3": (896, "6p21.1"),
        "PIM1": (5292, "6p21.2"),
    }

    entrez_list = [v[0] for v in candidate_genes.values()]
    entrez_to_sym = {v[0]: k for k, v in candidate_genes.items()}

    met_cna_rows = api_fetch_cached(
        "msk_met_2021_cna_markers",
        "POST",
        "/molecular-profiles/msk_met_2021_cna/molecular-data/fetch?projection=SUMMARY",
        payload={"sampleListId": "msk_met_2021_cna", "entrezGeneIds": entrez_list},
        refresh=refresh,
    )

    # Verify exact CNA sample coverage & discrete value distribution per gene
    met_cna_set = set(met_cna_sample_ids)
    assert len(met_cna_set) == n_met, "Expected all 25,775 msk_met_2021 samples in msk_met_2021_cna"

    cna_mat = {}
    gene_coverage_summary = {}
    rows_by_sym = defaultdict(list)
    for row in met_cna_rows:
        sym = entrez_to_sym.get(row["entrezGeneId"])
        if sym is not None:
            rows_by_sym[sym].append(row)

    for sym, (eid, band) in candidate_genes.items():
        rlist = rows_by_sym[sym]
        if len(rlist) == 0:
            gene_coverage_summary[sym] = {
                "entrezGeneId": eid,
                "cytoband": band,
                "covered_on_msk_met_2021_cna": False,
                "n_rows_returned": 0,
                "value_counts": {},
            }
            continue
        arr = np.zeros(n_met, dtype=np.int32)
        val_counter = Counter()
        for r in rlist:
            idx = met_sid_to_idx.get(r["sampleId"])
            if idx is not None:
                v = int(r["value"])
                arr[idx] = v
                val_counter[str(v)] += 1
        cna_mat[sym] = arr
        gene_coverage_summary[sym] = {
            "entrezGeneId": eid,
            "cytoband": band,
            "covered_on_msk_met_2021_cna": True,
            "n_rows_returned": len(rlist),
            "value_counts": dict(val_counter),
        }

    # Helper to compute consensus arm sign on covered genes (conflict-free >0 vs <0, and sum sign)
    def arm_discrete_consensus(genes_pos_list):
        stack = np.column_stack([cna_mat[g] for g in genes_pos_list if g in cna_mat])
        has_gain = np.any(stack > 0, axis=1)
        has_loss = np.any(stack < 0, axis=1)
        pure_gain = has_gain & (~has_loss)
        pure_loss = has_loss & (~has_gain)
        sum_sign = np.sign(np.sum(stack, axis=1))
        return pure_gain, pure_loss, sum_sign

    g5p_gain, g5p_loss, g5p_sum = arm_discrete_consensus(["TERT", "RICTOR", "SDHA", "DROSHA", "IL7R"])
    g5q_gain, g5q_loss, g5q_sum = arm_discrete_consensus(["APC", "RAD50", "PIK3R1", "NPM1", "MAP3K1"])
    g8p_dist_gain, g8p_dist_loss, g8p_dist_sum = arm_discrete_consensus(["NKX3-1", "DUSP4"])
    g8p_nkx_gain, g8p_nkx_loss, _ = arm_discrete_consensus(["NKX3-1"])
    g8q_gain, g8q_loss, g8q_sum = arm_discrete_consensus(["MYC", "RAD21", "NBN"])
    g9p_gain, g9p_loss, _ = arm_discrete_consensus(["CDKN2A", "CDKN2B", "JAK2"])
    g6p_gain, g6p_loss, _ = arm_discrete_consensus(["HLA-A", "HLA-B", "CCND3", "PIM1"])

    discrete_asymmetry = {
        "note_on_msk_met_2021_cna_encoding": (
            "msk_met_2021_cna returns explicit rows for all 25,775 samples on panel-covered genes, "
            "using MSK-IMPACT clinical discrete thresholds {-2 (deep deletion), 0 (no high-level call), +2 (high-level amplification)}; "
            "single-copy hemizygous arm gains/losses (+1/-1) are not emitted in msk_met_2021_cna (evaluated below via exact sample-matched FACETS armlevel_cna)."
        ),
        "chr5_TERT_vs_APC_anchor": exact_binomial_asymmetry(
            int(np.sum((cna_mat["TERT"] > 0) & (cna_mat["APC"] < 0))),
            int(np.sum((cna_mat["TERT"] < 0) & (cna_mat["APC"] > 0))),
        ),
        "chr5_canonical_5gene_pure_consensus_5pGain_5qLoss": exact_binomial_asymmetry(
            int(np.sum(g5p_gain & g5q_loss)),
            int(np.sum(g5p_loss & g5q_gain)),
        ),
        "chr5_canonical_5gene_sum_sign_5pGain_5qLoss": exact_binomial_asymmetry(
            int(np.sum((g5p_sum > 0) & (g5q_sum < 0))),
            int(np.sum((g5p_sum < 0) & (g5q_sum > 0))),
        ),
        "chr8_NKX3_1_vs_MYC_anchor": exact_binomial_asymmetry(
            int(np.sum((cna_mat["NKX3-1"] < 0) & (cna_mat["MYC"] > 0))),
            int(np.sum((cna_mat["NKX3-1"] > 0) & (cna_mat["MYC"] < 0))),
        ),
        "chr8_NKX3_1_8p21_vs_8q_3gene_consensus": exact_binomial_asymmetry(
            int(np.sum(g8p_nkx_loss & g8q_gain)),
            int(np.sum(g8p_nkx_gain & g8q_loss)),
        ),
        "chr8_distal8p_NKX3_1_DUSP4_vs_8q_3gene_pure_consensus": exact_binomial_asymmetry(
            int(np.sum(g8p_dist_loss & g8q_gain)),
            int(np.sum(g8p_dist_gain & g8q_loss)),
        ),
        "chr8_pericentromeric_FGFR1_8p11_amplicon_diagnostic_vs_MYC": exact_binomial_asymmetry(
            int(np.sum((cna_mat["FGFR1"] < 0) & (cna_mat["MYC"] > 0))),
            int(np.sum((cna_mat["FGFR1"] > 0) & (cna_mat["MYC"] < 0))),
        ),
        "single_arm_high_level_directional_skew_across_25775_tumors": {
            "chr5p_5gene_gain_vs_loss": exact_binomial_asymmetry(int(np.sum(g5p_gain)), int(np.sum(g5p_loss))),
            "chr5q_5gene_loss_vs_gain": exact_binomial_asymmetry(int(np.sum(g5q_loss)), int(np.sum(g5q_gain))),
            "chr8p_distal_NKX3_1_DUSP4_loss_vs_gain": exact_binomial_asymmetry(int(np.sum(g8p_dist_loss)), int(np.sum(g8p_dist_gain))),
            "chr8q_3gene_gain_vs_loss": exact_binomial_asymmetry(int(np.sum(g8q_gain)), int(np.sum(g8q_loss))),
            "chr9p_CDKN2A_CDKN2B_JAK2_loss_vs_gain": exact_binomial_asymmetry(int(np.sum(g9p_loss)), int(np.sum(g9p_gain))),
            "chr6p_HLA_CCND3_PIM1_gain_vs_loss": exact_binomial_asymmetry(int(np.sum(g6p_gain)), int(np.sum(g6p_loss))),
        },
    }

    # Fetch exact sample-matched FACETS chromosome-arm calls (`msk_impact_50k_2026_armlevel_cna`)
    # to capture single-copy (+1/-1) arm-level polarity on exact `msk_met_2021` sampleIds!
    print("  Fetching exact sample-matched FACETS chromosome-arm CNA for msk_met_2021 & tmb_mskcc_2018...")
    facets_arms_to_fetch = [
        "5p_status", "5q_status", "8p_status", "8q_status",
        "3p_status", "3q_status", "17p_status", "17q_status",
        "9p_status", "6p_status",
    ]
    facets_arm_maps = {}
    for arm_id in facets_arms_to_fetch:
        rows = api_fetch_cached(
            f"msk_50k_facets_{arm_id}",
            "GET",
            f"/generic-assay-data/msk_impact_50k_2026_armlevel_cna/generic-assay/{arm_id}?projection=SUMMARY",
            refresh=refresh,
        )
        facets_arm_maps[arm_id] = {r["sampleId"]: r["value"] for r in rows}

    def map_facets_arm_to_met(arm_id):
        arr = np.full(n_met, np.nan, dtype=np.float64)
        amap = facets_arm_maps[arm_id]
        for i, sid in enumerate(met_sids):
            v = amap.get(sid)
            if v == "Gain":
                arr[i] = 1.0
            elif v == "Loss":
                arr[i] = -1.0
            elif v == "Unchanged":
                arr[i] = 0.0
        return arr

    f5p = map_facets_arm_to_met("5p_status")
    f5q = map_facets_arm_to_met("5q_status")
    f8p = map_facets_arm_to_met("8p_status")
    f8q = map_facets_arm_to_met("8q_status")
    f3p = map_facets_arm_to_met("3p_status")
    f3q = map_facets_arm_to_met("3q_status")
    f17p = map_facets_arm_to_met("17p_status")
    f17q = map_facets_arm_to_met("17q_status")
    f9p = map_facets_arm_to_met("9p_status")
    f6p = map_facets_arm_to_met("6p_status")

    facets_asymmetry_met = {
        "n_msk_met_2021_with_facets_chr5_both_arms": int(np.sum(np.isfinite(f5p) & np.isfinite(f5q))),
        "n_msk_met_2021_with_facets_chr8_both_arms": int(np.sum(np.isfinite(f8p) & np.isfinite(f8q))),
        "chr5_facets_arm_5pGain_5qLoss_vs_5pLoss_5qGain": exact_binomial_asymmetry(
            int(np.sum((f5p > 0) & (f5q < 0))),
            int(np.sum((f5p < 0) & (f5q > 0))),
        ),
        "chr8_facets_arm_8pLoss_8qGain_vs_8pGain_8qLoss": exact_binomial_asymmetry(
            int(np.sum((f8p < 0) & (f8q > 0))),
            int(np.sum((f8p > 0) & (f8q < 0))),
        ),
        "chr3_facets_arm_3pLoss_3qGain_vs_3pGain_3qLoss": exact_binomial_asymmetry(
            int(np.sum((f3p < 0) & (f3q > 0))),
            int(np.sum((f3p > 0) & (f3q < 0))),
        ),
        "chr17_facets_arm_17pLoss_17qGain_vs_17pGain_17qLoss": exact_binomial_asymmetry(
            int(np.sum((f17p < 0) & (f17q > 0))),
            int(np.sum((f17p > 0) & (f17q < 0))),
        ),
    }

    # Novel Metastatic Selection Test (`SAMPLE_TYPE == 'Metastasis'` vs `'Primary'`) controlling for `CANCER_TYPE`
    def test_metastatic_enrichment_and_os(state_indicator: np.ndarray, label: str):
        cmh = cmh_stratified_test(state_indicator, met_is_metastasis, met_cancer)
        # Logistic FE model 1: adjusting for CANCER_TYPE fixed effects only
        logit_fe = fit_cancer_fe_logistic(
            state_indicator[:, None], [label], met_is_metastasis, met_cancer
        )
        # Logistic FE model 2: adjusting for CANCER_TYPE + Age + Sex + Purity + log1p(TMB)
        logit_multivar = fit_cancer_fe_logistic(
            np.column_stack([state_indicator, met_age_z, met_sex_z, met_pur_z, met_logtmb_z]),
            [label, "Age_z", "Sex_Male_z", "Purity_z", "log1p_TMB_z"],
            met_is_metastasis,
            met_cancer,
        )
        # Logistic FE model 3: also controlling for FGA (testing selection above global aneuploidy)
        logit_fga_adj = fit_cancer_fe_logistic(
            np.column_stack([state_indicator, met_fga_z, met_age_z, met_sex_z, met_pur_z, met_logtmb_z]),
            [label, "FGA_z", "Age_z", "Sex_Male_z", "Purity_z", "log1p_TMB_z"],
            met_is_metastasis,
            met_cancer,
        )
        # Stratified Cox OS in msk_met_2021
        cox_os = run_cox_suite(
            np.column_stack([state_indicator, met_age_z, met_sex_z, met_pur_z, met_logtmb_z]),
            [label, "Age_z", "Sex_Male_z", "Purity_z", "log1p_TMB_z"],
            met_os_months,
            met_os_event,
            met_cancer,
        )
        return {
            "cmh_cancer_stratified": cmh,
            "logistic_cancer_fe_only": logit_fe["terms"][label] if logit_fe else None,
            "logistic_cancer_fe_plus_clinical": logit_multivar["terms"][label] if logit_multivar else None,
            "logistic_cancer_fe_plus_clinical_and_FGA": logit_fga_adj["terms"][label] if logit_fga_adj else None,
            "stratified_cox_os_adjusted": cox_os["terms"][label] if cox_os else None,
            "stratified_cox_os_n": cox_os["n"] if cox_os else None,
            "stratified_cox_os_events": cox_os["events"] if cox_os else None,
        }

    # Indicators on full N=25,775 discrete CNA
    ind_disc_5p5q = (g5p_gain & g5q_loss).astype(np.float64)
    ind_disc_8p8q = (g8p_dist_loss & g8q_gain).astype(np.float64)
    ind_disc_5p_gain = g5p_gain.astype(np.float64)
    ind_disc_8p_loss = g8p_dist_loss.astype(np.float64)
    ind_disc_8q_gain = g8q_gain.astype(np.float64)
    ind_disc_9p21_homdel = (cna_mat["CDKN2A"] == -2).astype(np.float64)

    # Indicators on exact sample-matched FACETS arm-level CNA
    both_f5 = np.isfinite(f5p) & np.isfinite(f5q)
    both_f8 = np.isfinite(f8p) & np.isfinite(f8q)
    ind_facets_5p5q = np.where(both_f5, ((f5p > 0) & (f5q < 0)).astype(np.float64), np.nan)
    ind_facets_8p8q = np.where(both_f8, ((f8p < 0) & (f8q > 0)).astype(np.float64), np.nan)
    ind_facets_9p_loss = np.where(np.isfinite(f9p), (f9p < 0).astype(np.float64), np.nan)

    metastatic_selection_results = {
        "sample_type_counts": {
            "Primary": int(np.sum(met_sample_type == "Primary")),
            "Metastasis": int(np.sum(met_sample_type == "Metastasis")),
        },
        "discrete_cna_25775": {
            "chr5_5pGain_5qLoss_high_level": test_metastatic_enrichment_and_os(ind_disc_5p5q, "disc_5pGain_5qLoss"),
            "chr8_distal8pLoss_8qGain_high_level": test_metastatic_enrichment_and_os(ind_disc_8p8q, "disc_8pLoss_8qGain"),
            "chr5p_Gain_any5gene": test_metastatic_enrichment_and_os(ind_disc_5p_gain, "disc_5pGain"),
            "chr8p_distal_Loss_NKX3_1_DUSP4": test_metastatic_enrichment_and_os(ind_disc_8p_loss, "disc_8pLoss"),
            "chr8q_Gain_MYC_RAD21_NBN": test_metastatic_enrichment_and_os(ind_disc_8q_gain, "disc_8qGain"),
            "chr9p21_CDKN2A_deep_deletion": test_metastatic_enrichment_and_os(ind_disc_9p21_homdel, "CDKN2A_homdel"),
        },
        "facets_armlevel_matched_on_msk_met_2021": {
            "chr5_facets_5pGain_5qLoss": test_metastatic_enrichment_and_os(ind_facets_5p5q, "facets_5pGain_5qLoss"),
            "chr8_facets_8pLoss_8qGain": test_metastatic_enrichment_and_os(ind_facets_8p8q, "facets_8pLoss_8qGain"),
            "chr9p_facets_Loss": test_metastatic_enrichment_and_os(ind_facets_9p_loss, "facets_9pLoss"),
        },
    }

    # =========================================================================
    # STEP 2: Discovery #2 — Checkpoint-Inhibitor Survival Erasure in `tmb_mskcc_2018`
    # =========================================================================
    print("[Step 2] Auditing Discovery #2: Aneuploid Immune / ICI Survival Erasure in tmb_mskcc_2018 (N=1,661)...")

    n_ici = len(tmb_samples_raw)
    ici_sid_to_idx = {s["sampleId"]: i for i, s in enumerate(tmb_samples_raw)}
    ici_pid_to_idx = {s["patientId"]: i for i, s in enumerate(tmb_samples_raw)}

    ici_cancer = np.array([""] * n_ici, dtype=object)
    ici_drug = np.array([""] * n_ici, dtype=object)
    ici_sample_type = np.array([""] * n_ici, dtype=object)
    ici_tmb = np.full(n_ici, np.nan, dtype=np.float64)
    ici_purity = np.full(n_ici, np.nan, dtype=np.float64)
    ici_age = np.full(n_ici, np.nan, dtype=np.float64)
    ici_sex_male = np.full(n_ici, np.nan, dtype=np.float64)
    ici_os_months = np.full(n_ici, np.nan, dtype=np.float64)
    ici_os_event = np.full(n_ici, np.nan, dtype=np.float64)

    for r in tmb_clin_s:
        idx = ici_sid_to_idx.get(r["sampleId"])
        if idx is None:
            continue
        aid = r["clinicalAttributeId"]
        val = r["value"]
        if aid == "CANCER_TYPE":
            ici_cancer[idx] = str(val)
        elif aid == "SAMPLE_TYPE":
            ici_sample_type[idx] = str(val)
        elif aid == "TMB_NONSYNONYMOUS":
            try:
                ici_tmb[idx] = float(val)
            except ValueError:
                pass
        elif aid == "TUMOR_PURITY":
            try:
                ici_purity[idx] = float(val)
            except ValueError:
                pass
        elif aid == "AGE_AT_SEQ_REPORT":
            try:
                ici_age[idx] = float(val)
            except ValueError:
                pass

    for r in tmb_clin_p:
        idx = ici_pid_to_idx.get(r["patientId"])
        if idx is None:
            continue
        aid = r["clinicalAttributeId"]
        val = r["value"]
        if aid == "OS_MONTHS":
            try:
                ici_os_months[idx] = float(val)
            except ValueError:
                pass
        elif aid == "OS_STATUS":
            if str(val).startswith("1"):
                ici_os_event[idx] = 1.0
            elif str(val).startswith("0"):
                ici_os_event[idx] = 0.0
        elif aid == "DRUG_TYPE":
            ici_drug[idx] = str(val)
        elif aid == "SEX":
            if str(val) == "Male":
                ici_sex_male[idx] = 1.0
            elif str(val) == "Female":
                ici_sex_male[idx] = 0.0

    # Fetch FGA, Purity fallback, and 9p21/6p CNA from msk_impact_2017 & msk_impact_50k_2026 & msk_chord_2024
    imp17_fga_rows = api_fetch_cached(
        "msk_impact_2017_fga",
        "GET",
        "/studies/msk_impact_2017/clinical-data?clinicalDataType=SAMPLE&attributeId=FRACTION_GENOME_ALTERED&projection=SUMMARY",
        refresh=refresh,
    )
    imp17_pur_rows = api_fetch_cached(
        "msk_impact_2017_purity",
        "GET",
        "/studies/msk_impact_2017/clinical-data?clinicalDataType=SAMPLE&attributeId=TUMOR_PURITY&projection=SUMMARY",
        refresh=refresh,
    )
    imp50_fga_rows = api_fetch_cached(
        "msk_impact_50k_2026_fga",
        "GET",
        "/studies/msk_impact_50k_2026/clinical-data?clinicalDataType=SAMPLE&attributeId=FRACTION_GENOME_ALTERED&projection=SUMMARY",
        refresh=refresh,
    )
    imp50_pur_rows = api_fetch_cached(
        "msk_impact_50k_2026_purity",
        "GET",
        "/studies/msk_impact_50k_2026/clinical-data?clinicalDataType=SAMPLE&attributeId=TUMOR_PURITY&projection=SUMMARY",
        refresh=refresh,
    )
    chord_fga_rows = api_fetch_cached(
        "msk_chord_2024_fga",
        "GET",
        "/studies/msk_chord_2024/clinical-data?clinicalDataType=SAMPLE&attributeId=FRACTION_GENOME_ALTERED&projection=SUMMARY",
        refresh=refresh,
    )

    def build_sample_and_patient_num_maps(rows):
        s_m, p_m = {}, defaultdict(list)
        for r in rows:
            try:
                v = float(r["value"])
                if np.isfinite(v):
                    s_m[r["sampleId"]] = v
                    p_m[r["patientId"]].append(v)
            except ValueError:
                pass
        p_med = {k: float(np.median(vs)) for k, vs in p_m.items()}
        return s_m, p_med

    met_fga_s = {met_sids[i]: float(met_fga[i]) for i in range(n_met) if np.isfinite(met_fga[i])}
    met_fga_p = {met_pids[i]: float(met_fga[i]) for i in range(n_met) if np.isfinite(met_fga[i])}
    met_pur_s = {met_sids[i]: float(met_purity[i]) for i in range(n_met) if np.isfinite(met_purity[i])}

    imp17_fga_s, imp17_fga_p = build_sample_and_patient_num_maps(imp17_fga_rows)
    imp17_pur_s, _ = build_sample_and_patient_num_maps(imp17_pur_rows)
    imp50_fga_s, imp50_fga_p = build_sample_and_patient_num_maps(imp50_fga_rows)
    imp50_pur_s, _ = build_sample_and_patient_num_maps(imp50_pur_rows)
    chord_fga_s, chord_fga_p = build_sample_and_patient_num_maps(chord_fga_rows)

    # Backfill missing numeric TUMOR_PURITY in tmb_mskcc_2018 from exact same MSK-IMPACT sampleId
    ici_purity_linked = ici_purity.copy()
    for i, sid in enumerate(tmb_sids):
        if not np.isfinite(ici_purity_linked[i]):
            for pmap in (met_pur_s, imp17_pur_s, imp50_pur_s):
                if sid in pmap:
                    ici_purity_linked[i] = pmap[sid]
                    break

    # Tier A FGA: STRICT prompt cohorts (`msk_met_2021` + `msk_impact_2017`)
    ici_fga_tierA_exact_sample = np.full(n_ici, np.nan, dtype=np.float64)
    ici_fga_tierA_sample_or_patient = np.full(n_ici, np.nan, dtype=np.float64)
    # Tier B FGA: Expanded MSK-IMPACT exact linkage (`+ msk_impact_50k_2026 + msk_chord_2024`, r=0.99995)
    ici_fga_tierB_exact_sample = np.full(n_ici, np.nan, dtype=np.float64)
    ici_fga_tierB_all = np.full(n_ici, np.nan, dtype=np.float64)

    for i, (sid, pid) in enumerate(zip(tmb_sids, tmb_pids)):
        # Tier A exact sample
        if sid in met_fga_s:
            ici_fga_tierA_exact_sample[i] = met_fga_s[sid]
        elif sid in imp17_fga_s:
            ici_fga_tierA_exact_sample[i] = imp17_fga_s[sid]

        # Tier A sample or patient
        if np.isfinite(ici_fga_tierA_exact_sample[i]):
            ici_fga_tierA_sample_or_patient[i] = ici_fga_tierA_exact_sample[i]
        elif pid in met_fga_p:
            ici_fga_tierA_sample_or_patient[i] = met_fga_p[pid]
        elif pid in imp17_fga_p:
            ici_fga_tierA_sample_or_patient[i] = imp17_fga_p[pid]

        # Tier B exact sample
        if np.isfinite(ici_fga_tierA_exact_sample[i]):
            ici_fga_tierB_exact_sample[i] = ici_fga_tierA_exact_sample[i]
        elif sid in imp50_fga_s:
            ici_fga_tierB_exact_sample[i] = imp50_fga_s[sid]
        elif sid in chord_fga_s:
            ici_fga_tierB_exact_sample[i] = chord_fga_s[sid]

        # Tier B sample or patient
        if np.isfinite(ici_fga_tierB_exact_sample[i]):
            ici_fga_tierB_all[i] = ici_fga_tierB_exact_sample[i]
        elif np.isfinite(ici_fga_tierA_sample_or_patient[i]):
            ici_fga_tierB_all[i] = ici_fga_tierA_sample_or_patient[i]
        elif pid in imp50_fga_p:
            ici_fga_tierB_all[i] = imp50_fga_p[pid]
        elif pid in chord_fga_p:
            ici_fga_tierB_all[i] = chord_fga_p[pid]

    # Link discrete 9p21 (CDKN2A/CDKN2B) & 6p (HLA-A/HLA-B) CNA from msk_met_2021_cna + msk_impact_2017_cna + msk_impact_50k_2026_gistic
    ici_cna_genes = [1029, 1030, 4507, 3105, 3106, 3107]
    imp17_cna_sids = set(
        api_fetch_cached("msk_impact_2017_cna_sids", "GET", "/sample-lists/msk_impact_2017_cna/sample-ids", refresh=refresh)
    )
    imp17_cna_rows = api_fetch_cached(
        "msk_impact_2017_cna_9p6p",
        "POST",
        "/molecular-profiles/msk_impact_2017_cna/molecular-data/fetch?projection=SUMMARY",
        payload={"sampleListId": "msk_impact_2017_cna", "entrezGeneIds": ici_cna_genes},
        refresh=refresh,
    )
    imp50_cna_sids = set(
        api_fetch_cached("msk_impact_50k_2026_cna_sids", "GET", "/sample-lists/msk_impact_50k_2026_cna/sample-ids", refresh=refresh)
    )
    tmb_in_50k = [s for s in tmb_sids if s in imp50_cna_sids]
    imp50_cna_rows = api_fetch_cached(
        "msk_impact_50k_2026_gistic_tmb_9p6p",
        "POST",
        "/molecular-profiles/msk_impact_50k_2026_gistic/molecular-data/fetch?projection=SUMMARY",
        payload={"sampleIds": tmb_in_50k, "entrezGeneIds": ici_cna_genes},
        refresh=refresh,
    )

    imp17_gene_map = defaultdict(dict)
    for r in imp17_cna_rows:
        imp17_gene_map[r["entrezGeneId"]][r["sampleId"]] = int(r["value"])
    imp50_gene_map = defaultdict(dict)
    for r in imp50_cna_rows:
        imp50_gene_map[r["entrezGeneId"]][r["sampleId"]] = int(r["value"])

    ici_cdkn2a = np.full(n_ici, np.nan, dtype=np.float64)
    ici_cdkn2b = np.full(n_ici, np.nan, dtype=np.float64)
    ici_hla_ab_del = np.full(n_ici, np.nan, dtype=np.float64)
    ici_facets_9p_loss = np.full(n_ici, np.nan, dtype=np.float64)
    ici_facets_6p_loss = np.full(n_ici, np.nan, dtype=np.float64)

    for i, sid in enumerate(tmb_sids):
        if sid in met_sid_to_idx:
            mi = met_sid_to_idx[sid]
            ici_cdkn2a[i] = float(cna_mat["CDKN2A"][mi])
            ici_cdkn2b[i] = float(cna_mat["CDKN2B"][mi])
            ici_hla_ab_del[i] = 1.0 if (cna_mat["HLA-A"][mi] < 0 or cna_mat["HLA-B"][mi] < 0) else 0.0
        elif sid in imp17_cna_sids:
            ici_cdkn2a[i] = float(imp17_gene_map[1029].get(sid, 0))
            ici_cdkn2b[i] = float(imp17_gene_map[1030].get(sid, 0))
            ici_hla_ab_del[i] = 1.0 if (imp17_gene_map[3105].get(sid, 0) < 0 or imp17_gene_map[3106].get(sid, 0) < 0) else 0.0
        elif sid in imp50_cna_sids:
            ici_cdkn2a[i] = float(imp50_gene_map[1029].get(sid, 0))
            ici_cdkn2b[i] = float(imp50_gene_map[1030].get(sid, 0))
            ici_hla_ab_del[i] = 1.0 if (imp50_gene_map[3105].get(sid, 0) < 0 or imp50_gene_map[3106].get(sid, 0) < 0) else 0.0

        v9 = facets_arm_maps["9p_status"].get(sid)
        if v9 in ("Loss", "Gain", "Unchanged"):
            ici_facets_9p_loss[i] = 1.0 if v9 == "Loss" else 0.0
        v6 = facets_arm_maps["6p_status"].get(sid)
        if v6 in ("Loss", "Gain", "Unchanged"):
            ici_facets_6p_loss[i] = 1.0 if v6 == "Loss" else 0.0

    # Also fetch allele-specific HLA LOH (`msk_impact_50k_2026_loh_hla`) for matched tmb_mskcc_2018 samples
    hla_meta = api_fetch_cached(
        "msk_50k_loh_hla_meta", "GET", "/generic-assay-meta/msk_impact_50k_2026_loh_hla", refresh=refresh
    )
    hla_ids = [x["stableId"] for x in hla_meta]
    hla_rows = api_fetch_cached(
        "msk_50k_loh_hla_tmb_mskcc_2018",
        "POST",
        "/generic_assay_data/msk_impact_50k_2026_loh_hla/fetch?projection=SUMMARY",
        payload={"genericAssayStableIds": hla_ids, "sampleIds": tmb_in_50k},
        refresh=refresh,
    )
    hla_by_sid = defaultdict(list)
    for r in hla_rows:
        hla_by_sid[r["sampleId"]].append(r["value"])
    ici_hla_loh = np.full(n_ici, np.nan, dtype=np.float64)
    for i, sid in enumerate(tmb_sids):
        if sid in hla_by_sid:
            ici_hla_loh[i] = 1.0 if ("Loss" in hla_by_sid[sid]) else 0.0

    # Drug-type indicators (Reference = PD-1/PDL-1, N=1307)
    ici_drug_combo = (ici_drug == "Combo").astype(np.float64)
    ici_drug_ctla4 = (ici_drug == "CTLA4").astype(np.float64)

    # Helper to run complete unstratified + CANCER_TYPE-stratified Cox battery on a subgroup mask
    def evaluate_ici_predictor(
        pred_vec: np.ndarray,
        pred_name: str,
        sub_mask: np.ndarray,
        os_time_vec: np.ndarray = None,
        include_logtmb: bool = True,
    ):
        t_vec = ici_os_months if os_time_vec is None else os_time_vec
        # Prepare covariates standardized within the analyzed subgroup
        logtmb_sub = zscore_valid(impute_within_cancer_median(np.log1p(np.maximum(0.0, ici_tmb)), ici_cancer), sub_mask)
        age_sub = zscore_valid(impute_within_cancer_median(ici_age, ici_cancer), sub_mask)
        sex_sub = ici_sex_male.copy()
        pur_imp_sub = zscore_valid(impute_within_cancer_median(ici_purity_linked, ici_cancer), sub_mask)
        pur_cc_sub = zscore_valid(ici_purity_linked, sub_mask)

        p_masked = np.where(sub_mask, pred_vec, np.nan)
        unstrat = np.zeros(n_ici, dtype=np.int32)

        # 1. Unstratified univariate
        u_uni = run_cox_suite(p_masked[:, None], [pred_name], t_vec, ici_os_event, unstrat)
        # 2. CANCER_TYPE-stratified univariate (swarm300_cox_validator exact)
        s_uni = run_cox_suite(p_masked[:, None], [pred_name], t_vec, ici_os_event, ici_cancer)

        cov_cols_imp = [age_sub, sex_sub, pur_imp_sub, ici_drug_combo, ici_drug_ctla4]
        cov_names = ["Age_z", "Sex_Male", "Purity_z", "Drug_Combo", "Drug_CTLA4"]
        if include_logtmb:
            cov_cols_imp = [logtmb_sub] + cov_cols_imp
            cov_names = ["log1p_TMB_z"] + cov_names

        X_mv_imp = np.column_stack([p_masked] + cov_cols_imp)
        names_mv = [pred_name] + cov_names

        # 3. Unstratified multivariable
        u_mv = run_cox_suite(X_mv_imp, names_mv, t_vec, ici_os_event, unstrat)
        # 4. CANCER_TYPE-stratified multivariable (exact swarm300_cox_validator: >=5 samples & >=2 events/stratum)
        s_mv_strict = run_cox_suite(X_mv_imp, names_mv, t_vec, ici_os_event, ici_cancer, min_stratum_events=2, min_stratum_n=5)
        # 5. CANCER_TYPE-stratified multivariable (all informative strata: >=2 samples & >=1 event/stratum)
        s_mv_all_strata = run_cox_suite(X_mv_imp, names_mv, t_vec, ici_os_event, ici_cancer, min_stratum_events=1, min_stratum_n=2)

        # 6. Strict complete-case purity (no median imputation on the ~2.5% missing purity)
        cov_cols_cc = [age_sub, sex_sub, pur_cc_sub, ici_drug_combo, ici_drug_ctla4]
        if include_logtmb:
            cov_cols_cc = [logtmb_sub] + cov_cols_cc
        X_mv_cc = np.column_stack([p_masked] + cov_cols_cc)
        s_mv_cc = run_cox_suite(X_mv_cc, names_mv, t_vec, ici_os_event, ici_cancer, min_stratum_events=2, min_stratum_n=5)

        def pick(res_obj):
            if res_obj is None:
                return None
            return {
                "n": res_obj["n"],
                "events": res_obj["events"],
                "n_strata": res_obj["n_strata"],
                "predictor": res_obj["terms"][pred_name],
                "all_covariates": res_obj["terms"],
            }

        return {
            "unstratified_univariate": pick(u_uni),
            "cancer_stratified_univariate": pick(s_uni),
            "unstratified_multivariable": pick(u_mv),
            "cancer_stratified_multivariable_swarm300": pick(s_mv_strict),
            "cancer_stratified_multivariable_all_informative_strata": pick(s_mv_all_strata),
            "cancer_stratified_multivariable_complete_case_purity": pick(s_mv_cc),
        }

    high_tmb_mask = np.isfinite(ici_tmb) & (ici_tmb >= 10.0)
    low_tmb_mask = np.isfinite(ici_tmb) & (ici_tmb < 10.0)
    all_ici_mask = np.isfinite(ici_tmb)

    # Evaluate on BOTH Tier A (`msk_met_2021 + msk_impact_2017`) and Tier B (`+ msk_impact_50k_2026 + msk_chord_2024`, 99.6% coverage)
    def run_fga_battery_for_linkage(fga_vec: np.ndarray, linkage_label: str):
        fga_ge15 = np.where(np.isfinite(fga_vec), (fga_vec >= 0.15).astype(np.float64), np.nan)
        fga_ge20 = np.where(np.isfinite(fga_vec), (fga_vec >= 0.20).astype(np.float64), np.nan)
        fga_ge30 = np.where(np.isfinite(fga_vec), (fga_vec >= 0.30).astype(np.float64), np.nan)
        fga_per_010 = fga_vec * 10.0  # HR per +0.10 (+10% genome altered)

        # Subgroup medians and event rates in High-TMB (TMB >= 10)
        m_hi_lo = high_tmb_mask & np.isfinite(fga_vec) & (fga_vec < 0.20)
        m_hi_hi = high_tmb_mask & np.isfinite(fga_vec) & (fga_vec >= 0.20)
        m_lo_lo = low_tmb_mask & np.isfinite(fga_vec) & (fga_vec < 0.20)
        m_lo_hi = low_tmb_mask & np.isfinite(fga_vec) & (fga_vec >= 0.20)

        quadrant_summary = {}
        for qname, qm in [
            ("HighTMB_ge10_LowFGA_lt020", m_hi_lo),
            ("HighTMB_ge10_HighFGA_ge020", m_hi_hi),
            ("LowTMB_lt10_LowFGA_lt020", m_lo_lo),
            ("LowTMB_lt10_HighFGA_ge020", m_lo_hi),
        ]:
            quadrant_summary[qname] = {
                "n": int(np.sum(qm)),
                "deaths": int(np.nansum(ici_os_event[qm])),
                "death_rate": round(float(np.nanmean(ici_os_event[qm])), 4) if np.sum(qm) > 0 else None,
                "km_median_os_months": km_median_os(ici_os_months[qm], ici_os_event[qm]),
            }

        # Sensitivity with OS_MONTHS == 0 set to 0.1 months (retaining 31 immediate-event/censored patients)
        os_with_zero_eps = np.where(ici_os_months == 0.0, 0.1, ici_os_months)

        return {
            "linkage_name": linkage_label,
            "n_total_fga_matched": int(np.sum(np.isfinite(fga_vec))),
            "n_high_tmb_ge10_fga_matched": int(np.sum(high_tmb_mask & np.isfinite(fga_vec))),
            "four_quadrant_clinical_summary": quadrant_summary,
            "high_tmb_ge10_FGA_ge020_vs_lt020": evaluate_ici_predictor(fga_ge20, "FGA_ge_0.20", high_tmb_mask),
            "high_tmb_ge10_FGA_ge020_sensitivity_OS0_included": evaluate_ici_predictor(
                fga_ge20, "FGA_ge_0.20", high_tmb_mask, os_time_vec=os_with_zero_eps
            ),
            "high_tmb_ge10_continuous_FGA_raw_0to1": evaluate_ici_predictor(fga_vec, "FGA_continuous_0to1", high_tmb_mask),
            "high_tmb_ge10_continuous_FGA_per_10pct": evaluate_ici_predictor(fga_per_010, "FGA_per_0.10", high_tmb_mask),
            "high_tmb_ge10_FGA_ge015_vs_lt015": evaluate_ici_predictor(fga_ge15, "FGA_ge_0.15", high_tmb_mask),
            "high_tmb_ge10_FGA_ge030_vs_lt030": evaluate_ici_predictor(fga_ge30, "FGA_ge_0.30", high_tmb_mask),
            "all_ici_patients_continuous_FGA_per_10pct": evaluate_ici_predictor(fga_per_010, "FGA_per_0.10", all_ici_mask),
            "all_ici_patients_FGA_ge020_vs_lt020": evaluate_ici_predictor(fga_ge20, "FGA_ge_0.20", all_ici_mask),
        }

    ici_cdkn2a_homdel = np.where(np.isfinite(ici_cdkn2a), (ici_cdkn2a == -2).astype(np.float64), np.nan)
    ici_9p21_any_homdel = np.where(
        np.isfinite(ici_cdkn2a), ((ici_cdkn2a == -2) | (ici_cdkn2b == -2)).astype(np.float64), np.nan
    )

    discovery2_ici_results = {
        "cohort": "tmb_mskcc_2018 (Samstein et al., Nat Genet 2019; 100% MSKCC non-TCGA ICI-treated)",
        "n_total_patients": n_ici,
        "n_deaths_total": int(np.nansum(ici_os_event)),
        "n_os_months_gt0": int(np.sum(ici_os_months > 0)),
        "n_os_months_eq0": int(np.sum(ici_os_months == 0)),
        "n_high_tmb_ge10": int(np.sum(high_tmb_mask)),
        "drug_type_counts": dict(Counter(ici_drug)),
        "fga_cross_study_concordance": {
            "shared_samples_met2021_vs_impact2017_n": int(
                sum((s in met_fga_s and s in imp17_fga_s) for s in tmb_sids)
            ),
            "shared_samples_met2021_vs_impact2017_pearson_r": round(
                float(
                    np.corrcoef(
                        [met_fga_s[s] for s in tmb_sids if s in met_fga_s and s in imp17_fga_s],
                        [imp17_fga_s[s] for s in tmb_sids if s in met_fga_s and s in imp17_fga_s],
                    )[0, 1]
                ),
                6,
            ),
            "shared_samples_met2021_vs_impact50k_n": int(
                sum((s in met_fga_s and s in imp50_fga_s) for s in tmb_sids)
            ),
            "shared_samples_met2021_vs_impact50k_pearson_r": round(
                float(
                    np.corrcoef(
                        [met_fga_s[s] for s in tmb_sids if s in met_fga_s and s in imp50_fga_s],
                        [imp50_fga_s[s] for s in tmb_sids if s in met_fga_s and s in imp50_fga_s],
                    )[0, 1]
                ),
                6,
            ),
        },
        "tierA_msk_met_2021_plus_msk_impact_2017_exact_sample": run_fga_battery_for_linkage(
            ici_fga_tierA_exact_sample, "msk_met_2021 + msk_impact_2017 (exact sampleId match)"
        ),
        "tierA_msk_met_2021_plus_msk_impact_2017_sample_or_patient": run_fga_battery_for_linkage(
            ici_fga_tierA_sample_or_patient, "msk_met_2021 + msk_impact_2017 (sampleId + patientId fallback)"
        ),
        "tierB_expanded_msk_impact_near_complete_exact_sample": run_fga_battery_for_linkage(
            ici_fga_tierB_exact_sample,
            "msk_met_2021 + msk_impact_2017 + msk_impact_50k_2026 + msk_chord_2024 (exact sampleId, 1650/1661 = 99.3%)",
        ),
        "chr9p21_and_chr6p_hla_alterations_in_ici": {
            "high_tmb_ge10_CDKN2A_homdel_minus2": evaluate_ici_predictor(ici_cdkn2a_homdel, "CDKN2A_homdel", high_tmb_mask),
            "all_ici_CDKN2A_homdel_minus2": evaluate_ici_predictor(ici_cdkn2a_homdel, "CDKN2A_homdel", all_ici_mask),
            "high_tmb_ge10_facets_9p_arm_loss": evaluate_ici_predictor(ici_facets_9p_loss, "facets_9p_Loss", high_tmb_mask),
            "all_ici_facets_9p_arm_loss": evaluate_ici_predictor(ici_facets_9p_loss, "facets_9p_Loss", all_ici_mask),
            "high_tmb_ge10_facets_6p_arm_loss": evaluate_ici_predictor(ici_facets_6p_loss, "facets_6p_Loss", high_tmb_mask),
            "all_ici_facets_6p_arm_loss": evaluate_ici_predictor(ici_facets_6p_loss, "facets_6p_Loss", all_ici_mask),
            "high_tmb_ge10_allele_specific_HLA_LOH": evaluate_ici_predictor(ici_hla_loh, "HLA_LOH", high_tmb_mask),
            "all_ici_allele_specific_HLA_LOH": evaluate_ici_predictor(ici_hla_loh, "HLA_LOH", all_ici_mask),
            "high_tmb_ge10_compound_FGA_ge020_OR_CDKN2A_homdel": evaluate_ici_predictor(
                np.where(
                    np.isfinite(ici_fga_tierB_exact_sample) & np.isfinite(ici_cdkn2a_homdel),
                    ((ici_fga_tierB_exact_sample >= 0.20) | (ici_cdkn2a_homdel == 1.0)).astype(np.float64),
                    np.nan,
                ),
                "FGA_ge020_or_CDKN2A_homdel",
                high_tmb_mask,
            ),
        },
    }

    # =========================================================================
    # STEP 3: Discovery #6 (Genomic Arm) — TP53 Truncating vs Missense vs WT in `msk_met_2021`
    # =========================================================================
    print("[Step 3] Auditing Discovery #6: TP53 Truncating vs Missense vs WT across N=25,775 in msk_met_2021...")

    tp53_rows = api_fetch_cached(
        "msk_met_2021_tp53_mutations",
        "POST",
        "/molecular-profiles/msk_met_2021_mutations/mutations/fetch?projection=SUMMARY",
        payload={"sampleListId": "msk_met_2021_sequenced", "entrezGeneIds": [7157]},
        refresh=refresh,
    )

    TRUNC_TYPES = {"Nonsense_Mutation", "Frame_Shift_Del", "Frame_Shift_Ins", "Splice_Site"}
    MISSENSE_INFRAME_TYPES = {"Missense_Mutation", "In_Frame_Del", "In_Frame_Ins"}

    muts_by_sample = defaultdict(set)
    raw_mut_type_counts = Counter()
    for m in tp53_rows:
        mtype = str(m.get("mutationType", ""))
        raw_mut_type_counts[mtype] += 1
        sid = m.get("sampleId")
        if sid in met_sid_to_idx:
            muts_by_sample[met_sid_to_idx[sid]].add(mtype)

    tp53_wt = np.zeros(n_met, dtype=bool)
    tp53_mis_only = np.zeros(n_met, dtype=bool)
    tp53_trunc_any = np.zeros(n_met, dtype=bool)
    tp53_trunc_pure = np.zeros(n_met, dtype=bool)
    tp53_other_excluded = np.zeros(n_met, dtype=bool)

    for i in range(n_met):
        mset = muts_by_sample.get(i, set())
        if len(mset) == 0:
            tp53_wt[i] = True
        else:
            has_trunc = len(mset & TRUNC_TYPES) > 0
            has_mis = len(mset & MISSENSE_INFRAME_TYPES) > 0
            if has_trunc:
                tp53_trunc_any[i] = True
                if not has_mis:
                    tp53_trunc_pure[i] = True
            elif has_mis and len(mset - MISSENSE_INFRAME_TYPES) == 0:
                tp53_mis_only[i] = True
            else:
                # e.g. Nonstop_Mutation (9) or Splice_Region (4) alone
                tp53_other_excluded[i] = True

    def fga_summary_stats(mask):
        v = met_fga[mask & np.isfinite(met_fga)]
        return {
            "n": int(len(v)),
            "mean": round(float(np.mean(v)), 5),
            "sd": round(float(np.std(v)), 5),
            "median": round(float(np.median(v)), 5),
            "iqr_25_75": [round(float(np.percentile(v, 25)), 5), round(float(np.percentile(v, 75)), 5)],
            "pct_fga_ge_020": round(float(np.mean(v >= 0.20)), 5),
        }

    def pairwise_fga_test(mask_a, mask_b, label_a_vs_b):
        va = met_fga[mask_a & np.isfinite(met_fga)]
        vb = met_fga[mask_b & np.isfinite(met_fga)]
        mwu = stats.mannwhitneyu(va, vb, alternative="two-sided")
        t_welch = stats.ttest_ind(va, vb, equal_var=False)
        sub = mask_a | mask_b
        ind_a = np.where(sub, mask_a.astype(np.float64), np.nan)
        fe_unadj = fit_cancer_fe_ols(ind_a[:, None], [label_a_vs_b], met_fga, met_cancer)
        fe_adj = fit_cancer_fe_ols(
            np.column_stack([ind_a, met_age_z, met_sex_z, met_pur_z, met_logtmb_z]),
            [label_a_vs_b, "Age_z", "Sex_Male_z", "Purity_z", "log1p_TMB_z"],
            met_fga,
            met_cancer,
        )
        return {
            "n_group_a": int(len(va)),
            "n_group_b": int(len(vb)),
            "raw_mean_diff": round(float(np.mean(va) - np.mean(vb)), 6),
            "raw_median_diff": round(float(np.median(va) - np.median(vb)), 6),
            "mannwhitney_p": float(mwu.pvalue),
            "welch_t": round(float(t_welch.statistic), 4),
            "welch_p": float(t_welch.pvalue),
            "within_cancer_fe_ols": fe_unadj["terms"][label_a_vs_b],
            "within_cancer_fe_ols_adjusted_clinical": fe_adj["terms"][label_a_vs_b],
        }

    def pairwise_metastasis_test(mask_a, mask_b, label_a_vs_b):
        sub = mask_a | mask_b
        ind_a = np.where(sub, mask_a.astype(np.float64), np.nan)
        cmh = cmh_stratified_test(ind_a, met_is_metastasis, met_cancer)
        logit_fe = fit_cancer_fe_logistic(ind_a[:, None], [label_a_vs_b], met_is_metastasis, met_cancer)
        logit_adj = fit_cancer_fe_logistic(
            np.column_stack([ind_a, met_age_z, met_sex_z, met_pur_z, met_logtmb_z]),
            [label_a_vs_b, "Age_z", "Sex_Male_z", "Purity_z", "log1p_TMB_z"],
            met_is_metastasis,
            met_cancer,
        )
        logit_adj_fga = fit_cancer_fe_logistic(
            np.column_stack([ind_a, met_fga_z, met_age_z, met_sex_z, met_pur_z, met_logtmb_z]),
            [label_a_vs_b, "FGA_z", "Age_z", "Sex_Male_z", "Purity_z", "log1p_TMB_z"],
            met_is_metastasis,
            met_cancer,
        )
        return {
            "cmh_cancer_stratified": cmh,
            "logistic_cancer_fe": logit_fe["terms"][label_a_vs_b] if logit_fe else None,
            "logistic_cancer_fe_adjusted_clinical": logit_adj["terms"][label_a_vs_b] if logit_adj else None,
            "logistic_cancer_fe_adjusted_clinical_and_FGA": logit_adj_fga["terms"][label_a_vs_b] if logit_adj_fga else None,
        }

    def pairwise_os_cox_test(mask_a, mask_b, label_a_vs_b):
        sub = mask_a | mask_b
        ind_a = np.where(sub, mask_a.astype(np.float64), np.nan)
        cox_uni = run_cox_suite(ind_a[:, None], [label_a_vs_b], met_os_months, met_os_event, met_cancer)
        cox_clin = run_cox_suite(
            np.column_stack([ind_a, met_age_z, met_sex_z, met_pur_z, met_logtmb_z, met_is_metastasis]),
            [label_a_vs_b, "Age_z", "Sex_Male_z", "Purity_z", "log1p_TMB_z", "Is_Metastasis"],
            met_os_months,
            met_os_event,
            met_cancer,
        )
        cox_clin_fga = run_cox_suite(
            np.column_stack([ind_a, met_fga_z, met_age_z, met_sex_z, met_pur_z, met_logtmb_z, met_is_metastasis]),
            [label_a_vs_b, "FGA_z", "Age_z", "Sex_Male_z", "Purity_z", "log1p_TMB_z", "Is_Metastasis"],
            met_os_months,
            met_os_event,
            met_cancer,
        )
        return {
            "km_median_os_months_group_a": km_median_os(met_os_months[mask_a], met_os_event[mask_a]),
            "km_median_os_months_group_b": km_median_os(met_os_months[mask_b], met_os_event[mask_b]),
            "cancer_stratified_univariate": {
                "n": cox_uni["n"],
                "events": cox_uni["events"],
                "n_strata": cox_uni["n_strata"],
                "result": cox_uni["terms"][label_a_vs_b],
            } if cox_uni else None,
            "cancer_stratified_multivariable_no_FGA": {
                "n": cox_clin["n"],
                "events": cox_clin["events"],
                "n_strata": cox_clin["n_strata"],
                "result": cox_clin["terms"][label_a_vs_b],
            } if cox_clin else None,
            "cancer_stratified_multivariable_with_FGA": {
                "n": cox_clin_fga["n"],
                "events": cox_clin_fga["events"],
                "n_strata": cox_clin_fga["n_strata"],
                "result": cox_clin_fga["terms"][label_a_vs_b],
            } if cox_clin_fga else None,
        }

    # Joint 3-class model vs TP53_WT reference across all classified msk_met_2021 tumors
    valid_3class = tp53_wt | tp53_mis_only | tp53_trunc_any
    d_mis = np.where(valid_3class, tp53_mis_only.astype(np.float64), np.nan)
    d_trn = np.where(valid_3class, tp53_trunc_any.astype(np.float64), np.nan)
    joint_3class_os = run_cox_suite(
        np.column_stack([d_mis, d_trn, met_age_z, met_sex_z, met_pur_z, met_logtmb_z, met_is_metastasis]),
        ["TP53_MISSENSE_vs_WT", "TP53_TRUNC_vs_WT", "Age_z", "Sex_Male_z", "Purity_z", "log1p_TMB_z", "Is_Metastasis"],
        met_os_months,
        met_os_event,
        met_cancer,
    )
    joint_3class_os_fga = run_cox_suite(
        np.column_stack([d_mis, d_trn, met_fga_z, met_age_z, met_sex_z, met_pur_z, met_logtmb_z, met_is_metastasis]),
        ["TP53_MISSENSE_vs_WT", "TP53_TRUNC_vs_WT", "FGA_z", "Age_z", "Sex_Male_z", "Purity_z", "log1p_TMB_z", "Is_Metastasis"],
        met_os_months,
        met_os_event,
        met_cancer,
    )

    discovery6_tp53_results = {
        "cohort": "msk_met_2021_mutations (N = 25,775 sequenced tumors)",
        "raw_tp53_mutation_type_counts": dict(raw_mut_type_counts),
        "sample_classification_counts": {
            "TP53_WT": int(np.sum(tp53_wt)),
            "TP53_MISSENSE_only": int(np.sum(tp53_mis_only)),
            "TP53_TRUNC_any": int(np.sum(tp53_trunc_any)),
            "TP53_TRUNC_pure_no_missense": int(np.sum(tp53_trunc_pure)),
            "TP53_compound_trunc_plus_missense": int(np.sum(tp53_trunc_any & (~tp53_trunc_pure))),
            "TP53_other_nonstop_spliceregion_excluded": int(np.sum(tp53_other_excluded)),
        },
        "fga_aneuploidy_by_class": {
            "TP53_WT": fga_summary_stats(tp53_wt),
            "TP53_MISSENSE": fga_summary_stats(tp53_mis_only),
            "TP53_TRUNC_any": fga_summary_stats(tp53_trunc_any),
            "TP53_TRUNC_pure": fga_summary_stats(tp53_trunc_pure),
            "comparisons": {
                "TP53_MISSENSE_vs_WT": pairwise_fga_test(tp53_mis_only, tp53_wt, "TP53_MISSENSE_vs_WT"),
                "TP53_TRUNC_vs_WT": pairwise_fga_test(tp53_trunc_any, tp53_wt, "TP53_TRUNC_vs_WT"),
                "TP53_TRUNC_vs_MISSENSE_head_to_head": pairwise_fga_test(
                    tp53_trunc_any, tp53_mis_only, "TP53_TRUNC_vs_MISSENSE"
                ),
                "TP53_TRUNC_pure_vs_MISSENSE_head_to_head": pairwise_fga_test(
                    tp53_trunc_pure, tp53_mis_only, "TP53_TRUNC_pure_vs_MISSENSE"
                ),
            },
        },
        "metastasis_rate_by_class": {
            "raw_metastasis_fraction": {
                "TP53_WT": round(float(np.nanmean(met_is_metastasis[tp53_wt])), 5),
                "TP53_MISSENSE": round(float(np.nanmean(met_is_metastasis[tp53_mis_only])), 5),
                "TP53_TRUNC_any": round(float(np.nanmean(met_is_metastasis[tp53_trunc_any])), 5),
                "TP53_TRUNC_pure": round(float(np.nanmean(met_is_metastasis[tp53_trunc_pure])), 5),
            },
            "comparisons": {
                "TP53_MISSENSE_vs_WT": pairwise_metastasis_test(tp53_mis_only, tp53_wt, "TP53_MISSENSE_vs_WT"),
                "TP53_TRUNC_vs_WT": pairwise_metastasis_test(tp53_trunc_any, tp53_wt, "TP53_TRUNC_vs_WT"),
                "TP53_TRUNC_vs_MISSENSE_head_to_head": pairwise_metastasis_test(
                    tp53_trunc_any, tp53_mis_only, "TP53_TRUNC_vs_MISSENSE"
                ),
                "TP53_TRUNC_pure_vs_MISSENSE_head_to_head": pairwise_metastasis_test(
                    tp53_trunc_pure, tp53_mis_only, "TP53_TRUNC_pure_vs_MISSENSE"
                ),
            },
        },
        "overall_survival_stratified_cox": {
            "joint_3class_stratified_multivariable_no_FGA": joint_3class_os,
            "joint_3class_stratified_multivariable_with_FGA": joint_3class_os_fga,
            "pairwise_comparisons": {
                "TP53_MISSENSE_vs_WT": pairwise_os_cox_test(tp53_mis_only, tp53_wt, "TP53_MISSENSE_vs_WT"),
                "TP53_TRUNC_vs_WT": pairwise_os_cox_test(tp53_trunc_any, tp53_wt, "TP53_TRUNC_vs_WT"),
                "TP53_TRUNC_vs_MISSENSE_head_to_head": pairwise_os_cox_test(
                    tp53_trunc_any, tp53_mis_only, "TP53_TRUNC_vs_MISSENSE"
                ),
                "TP53_TRUNC_pure_vs_MISSENSE_head_to_head": pairwise_os_cox_test(
                    tp53_trunc_pure, tp53_mis_only, "TP53_TRUNC_pure_vs_MISSENSE"
                ),
            },
        },
    }

    # =========================================================================
    # Save Full Audit JSON Payload
    # =========================================================================
    payload = {
        "audit_id": "Audit_6_External_Replication_1_MSK_MET_and_MSK_ICI",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.time() - t_start, 2),
        "data_source": "Public cBioPortal REST API (https://www.cbioportal.org/api)",
        "zero_tcga_overlap_verification": tcga_overlap_check,
        "Discovery_1_Centromeric_Polarity_and_Metastatic_Selection_MSK_MET_25775": {
            "gene_panel_coverage_audit": gene_coverage_summary,
            "discrete_cna_asymmetry_msk_met_2021_N25775": discrete_asymmetry,
            "facets_armlevel_cna_asymmetry_exact_sample_matched_msk_met_2021": facets_asymmetry_met,
            "metastatic_vs_primary_enrichment_and_os": metastatic_selection_results,
        },
        "Discovery_2_High_TMB_Aneuploid_ICI_Survival_Erasure_TMB_MSKCC_2018_N1661": discovery2_ici_results,
        "Discovery_6_TP53_Allelic_Classes_MSK_MET_25775": discovery6_tp53_results,
    }

    with open(OUT_JSON, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"\nSaved complete external replication audit to: {OUT_JSON}")
    print(f"Completed in {time.time() - t_start:.2f}s.")


if __name__ == "__main__":
    main()
