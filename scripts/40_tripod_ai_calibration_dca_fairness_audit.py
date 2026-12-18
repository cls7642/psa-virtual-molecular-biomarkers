#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
40_tripod_ai_calibration_dca_fairness_audit.py
==============================================
TRIPOD+AI & CLAIM Compliance Audit for Post-Stroke Aphasia Prediction:
  1. Strict zero-leakage 10-fold CV OOF reproduction on ARC discovery cohort
     (Fluency N = 192; Severity N = 220) matching cv10_all_models_reconciled.csv.
  2. Strict zero-shot frozen ARC -> China external validation reproduction
     (Primary N = 70; Ischemic n = 51; Unilateral LH n = 36) + TRIPOD Level 1
     intercept-only recalibration (1 scalar offset; feature weights & slopes locked).
  3. Task 1: Model Calibration Audit (Fluency: Brier, BSS, ECE, CITL, Slope,
     Spiegelhalter z-test P, LOWESS + Wilson CI; Severity: r, R2, MAE, RMSE,
     Slope, Mean Bias; 2,000-iter bootstrap 95% CI, seed=42).
  4. Task 2: Clinical Decision Curve Analysis (DCA: Net Benefit, Delta-NB vs.
     Baseline with 2,000-iter bootstrap 95% CI, Net Interventions Avoided per 100).
  5. Task 3: Algorithmic Fairness & Subgroup Bias Audit across 5 dimensions
     (Sex, Age <60 vs >=60, Race/Ethnicity & Language, Etiology/Laterality/Phase,
     Lesion Size Stratum) with AUC 95% CI, TPR/TNR/Balanced Acc/Brier (0.50 &
     Youden), Delta-AUC permutation P, Equal Opportunity (Delta-TPR), Equalized
     Odds Disparity, Severity r/MAE/Mean Signed Error, and Delta-MAE permutation P.
  6. Task 4: Pure-CPU Lightweight Deployment Timing & Hardware Benchmark.
  7. Task 5: Publication-grade 600 dpi 2x2 Figure (.png/.pdf), Landscape A4
     Word 3-line Tables (.docx, 4 paginated panels), and multi-sheet Excel (.xlsx),
     saved to outputs/tripod_ai_audit/ and mirrored to
     Submission_Final/06_Digital_Medicine_Addons/.
"""

from __future__ import annotations

import os
import platform
import shutil
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, special, stats
from sklearn.linear_model import LogisticRegressionCV, RidgeCV
from sklearn.metrics import balanced_accuracy_score, r2_score, roc_auc_score, roc_curve
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.nonparametric.smoothers_lowess import lowess

import docx
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor


# =============================================================================
# 1. PATHS & CONSTANTS
# =============================================================================
ROOT = Path(os.environ.get("PSA_PROJECT_DIR", "."))
OUT_AUDIT = ROOT / "outputs" / "tripod_ai_audit"
OUT_ADDONS = ROOT / "Submission_Final" / "06_Digital_Medicine_Addons"
OUT_AUDIT.mkdir(parents=True, exist_ok=True)
OUT_ADDONS.mkdir(parents=True, exist_ok=True)

# ARC Discovery inputs
ARC_COHORT_CSV = ROOT / "outputs" / "lsm" / "arc_qc_cohort.csv"
ARC_RLSM_LH100_CSV = ROOT / "outputs" / "lsm" / "rlsm_lh100_results.csv"
ARC_LESION200_CSV = ROOT / "outputs" / "upgrade_v2" / "arc_schaefer200_lesion_load.csv"
ARC_XTRACT42_CSV = ROOT / "outputs" / "upgrade_v2" / "arc_xtract42_tract_load.csv"
ARC_XTRACT27_RES_CSV = ROOT / "outputs" / "upgrade_v2" / "rlsm_xtract_lh27_reconciled.csv"
ARC_MOL_CSV = ROOT / "outputs" / "expansion_v3" / "patient_level_molecular_biomarkers.csv"
HANSEN_CSV = ROOT / "outputs" / "upgrade_v2" / "hansen19_receptors_schaefer200_aligned.csv"
CV10_RECONCILED_CSV = ROOT / "outputs" / "final_tables" / "cv10_all_models_reconciled.csv"

# Chinese External Validation inputs
OUT_EXT = ROOT / "outputs" / "chinese_ext"
CN_CLIN_CSV = OUT_EXT / "chinese_ext_79_clinical.csv"
CN_FEAT_CSV = OUT_EXT / "chinese_ext_multiscale_features.csv"
CN_BATCH_SUM_CSV = OUT_EXT / "batch79_dl_seg" / "batch79_dl_seg_summary.csv"
CN_RESULTS_JSON = OUT_EXT / "external_validation_results.json"

# Nature / Lancet low-saturation academic color palette
PAL = {
    "blue": "#2B5C8F",      # Deep Steel Blue
    "red": "#B84A39",       # Brick Red
    "teal": "#2F7E79",      # Academic Teal
    "ochre": "#C47D33",     # Warm Ochre
    "gray": "#666666",      # Neutral Gray
    "dark": "#1E293B",      # Primary Text
    "muted": "#64748B",     # Secondary Text
    "axis": "#334155",      # Axes/Spines
    "light_gray": "#CBD5E1",
}

N_BOOT = 2000
N_PERM = 2000
SEED = 42


# =============================================================================
# 2. STATISTICAL & CALIBRATION / DCA / FAIRNESS PRIMITIVES
# =============================================================================
def _clip_prob(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)


def _logit(p: np.ndarray) -> np.ndarray:
    pc = _clip_prob(p)
    return np.log(pc / (1.0 - pc))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return special.expit(z)


def fit_intercept_only_logistic(y: np.ndarray, p_raw: np.ndarray) -> Tuple[float, np.ndarray]:
    """
    TRIPOD Level 1 Intercept-Only Recalibration (offset = logit(p_raw), slope locked = 1).
    Solves sum(sigmoid(logit_raw + alpha)) = sum(y) via exact root-finding.
    """
    y = np.asarray(y, dtype=np.float64)
    lp = _logit(p_raw)
    target = float(np.sum(y))

    def obj(alpha: float) -> float:
        return float(np.sum(_sigmoid(lp + alpha)) - target)

    alpha_hat = float(optimize.brentq(obj, -20.0, 20.0, xtol=1e-10))
    p_recal = _sigmoid(lp + alpha_hat)
    return alpha_hat, p_recal


def fit_calibration_slope(y: np.ndarray, p: np.ndarray) -> Tuple[float, float]:
    """Fit unpenalized logistic regression y ~ b0 + b1 * logit(p); returns (b0, b1)."""
    y = np.asarray(y, dtype=np.float64)
    lp = _logit(p)

    def nll_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
        b0, b1 = params
        z = b0 + b1 * lp
        # Numerically stable NLL
        nll = float(np.sum(np.logaddexp(0.0, z) - y * z))
        prob = _sigmoid(z)
        diff = prob - y
        g0 = float(np.sum(diff))
        g1 = float(np.sum(diff * lp))
        return nll, np.array([g0, g1], dtype=np.float64)

    res = optimize.minimize(
        nll_and_grad,
        x0=np.array([0.0, 1.0], dtype=np.float64),
        jac=True,
        method="BFGS",
        options={"gtol": 1e-8, "maxiter": 200},
    )
    return float(res.x[0]), float(res.x[1])


def spiegelhalter_z_test(y: np.ndarray, p: np.ndarray) -> Tuple[float, float]:
    """Spiegelhalter (1986) z-statistic and two-sided P-value for calibration."""
    y = np.asarray(y, dtype=np.float64)
    pc = _clip_prob(p)
    num = float(np.sum((y - pc) * (1.0 - 2.0 * pc)))
    denom = float(np.sqrt(np.sum(((1.0 - 2.0 * pc) ** 2) * pc * (1.0 - pc))))
    if denom < 1e-12:
        return 0.0, 1.0
    z = num / denom
    pval = float(2.0 * stats.norm.sf(abs(z)))
    return z, pval


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """95% Wilson score confidence interval for binomial proportion k/n."""
    if n <= 0:
        return np.nan, np.nan
    phat = k / n
    denom = 1.0 + z * z / n
    center = (phat + z * z / (2.0 * n)) / denom
    half = (z / denom) * np.sqrt((phat * (1.0 - phat) + z * z / (4.0 * n)) / n)
    return max(0.0, center - half), min(1.0, center + half)


def compute_ece_and_bins(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> Tuple[float, pd.DataFrame]:
    """Quantile-binned ECE and bin summary with Wilson 95% CI."""
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    n = len(y)
    qs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(p, qs)
    edges[0] = -1e-9
    edges[-1] = 1.0 + 1e-9
    # Deduplicate edges if tied
    edges = np.unique(edges)
    bins_idx = np.digitize(p, edges[1:-1], right=True)
    rows = []
    ece = 0.0
    for b in range(len(edges) - 1):
        m = bins_idx == b
        nb = int(np.sum(m))
        if nb == 0:
            continue
        mean_p = float(np.mean(p[m]))
        obs_k = int(np.sum(y[m]))
        obs_r = obs_k / nb
        lo, hi = wilson_ci(obs_k, nb)
        ece += (nb / n) * abs(obs_r - mean_p)
        rows.append(
            {
                "Bin": b + 1,
                "N": nb,
                "Mean_Pred_Prob": mean_p,
                "Obs_Events": obs_k,
                "Obs_Rate": obs_r,
                "Wilson_CI_Low": lo,
                "Wilson_CI_High": hi,
            }
        )
    return float(ece), pd.DataFrame(rows)


def compute_binary_calibration_metrics(
    y: np.ndarray, p: np.ndarray, n_bins: int = 10, n_boot: int = N_BOOT, seed: int = SEED
) -> Dict:
    """Full binary calibration metrics with 2,000-iter nonparametric bootstrap 95% CI."""
    y = np.asarray(y, dtype=np.float64)
    p = _clip_prob(p)
    n = len(y)
    prev = float(np.mean(y))
    brier_null = prev * (1.0 - prev)

    def _point_stats(yv: np.ndarray, pv: np.ndarray) -> Tuple[float, float, float, float, float, float]:
        auc = float(roc_auc_score(yv, pv))
        brier = float(np.mean((yv - pv) ** 2))
        pv_bar = float(np.mean(yv))
        bn = pv_bar * (1.0 - pv_bar)
        bss = float(1.0 - brier / bn) if bn > 1e-12 else np.nan
        ece, _ = compute_ece_and_bins(yv, pv, n_bins=n_bins)
        citl, _ = fit_intercept_only_logistic(yv, pv)
        _, slope = fit_calibration_slope(yv, pv)
        return auc, brier, bss, ece, citl, slope

    auc, brier, bss, ece, citl, slope = _point_stats(y, p)
    z_sp, p_sp = spiegelhalter_z_test(y, p)
    _, bins_df = compute_ece_and_bins(y, p, n_bins=n_bins)

    # Smooth LOWESS calibration curve
    order = np.argsort(p)
    lw = lowess(y[order], p[order], frac=0.65 if n < 100 else 0.55, it=1, return_sorted=True)

    rng = np.random.default_rng(seed)
    boot_vals = np.full((n_boot, 6), np.nan, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb, pb = y[idx], p[idx]
        if len(np.unique(yb)) < 2:
            continue
        try:
            boot_vals[b, :] = _point_stats(yb, pb)
        except Exception:
            continue

    def _ci(col: int) -> Tuple[float, float]:
        v = boot_vals[:, col]
        v = v[np.isfinite(v)]
        if len(v) < 20:
            return np.nan, np.nan
        return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))

    return {
        "N": n,
        "Prevalence": prev,
        "AUC": auc,
        "AUC_CI": _ci(0),
        "Brier": brier,
        "Brier_CI": _ci(1),
        "BSS": bss,
        "BSS_CI": _ci(2),
        "ECE": ece,
        "ECE_CI": _ci(3),
        "CITL": citl,
        "CITL_CI": _ci(4),
        "Slope": slope,
        "Slope_CI": _ci(5),
        "Spiegelhalter_z": z_sp,
        "Spiegelhalter_P": p_sp,
        "Bins_DF": bins_df,
        "LOWESS_x": lw[:, 0],
        "LOWESS_y": lw[:, 1],
    }


def compute_regression_calibration_metrics(
    y: np.ndarray, yhat: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED
) -> Dict:
    """Full regression calibration metrics with 2,000-iter bootstrap 95% CI."""
    y = np.asarray(y, dtype=np.float64)
    yhat = np.asarray(yhat, dtype=np.float64)
    n = len(y)

    def _point_reg(yv: np.ndarray, pv: np.ndarray) -> Tuple[float, float, float, float, float, float]:
        r = float(np.corrcoef(yv, pv)[0, 1]) if np.std(pv) > 1e-12 else np.nan
        r2 = float(r2_score(yv, pv))
        mae = float(np.mean(np.abs(pv - yv)))
        rmse = float(np.sqrt(np.mean((pv - yv) ** 2)))
        # Calibration slope & intercept: OLS y ~ intercept + slope * yhat
        vx = float(np.var(pv))
        slope = float(np.cov(pv, yv, ddof=0)[0, 1] / vx) if vx > 1e-12 else np.nan
        bias = float(np.mean(pv - yv))  # Mean Signed Error (Pred - Obs)
        return r, r2, mae, rmse, slope, bias

    r, r2, mae, rmse, slope, bias = _point_reg(y, yhat)
    _, p_r = stats.pearsonr(y, yhat)

    rng = np.random.default_rng(seed)
    boot_vals = np.full((n_boot, 6), np.nan, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_vals[b, :] = _point_reg(y[idx], yhat[idx])

    def _ci(col: int) -> Tuple[float, float]:
        v = boot_vals[:, col]
        v = v[np.isfinite(v)]
        return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))

    return {
        "N": n,
        "Pearson_r": r,
        "r_CI": _ci(0),
        "P_r": float(p_r),
        "R2": r2,
        "R2_CI": _ci(1),
        "MAE": mae,
        "MAE_CI": _ci(2),
        "RMSE": rmse,
        "RMSE_CI": _ci(3),
        "Slope": slope,
        "Slope_CI": _ci(4),
        "Mean_Bias": bias,
        "Bias_CI": _ci(5),
    }


def compute_dca_curve(y: np.ndarray, p: np.ndarray, thresholds: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Vickers & Elkin (2006) Net Benefit & Net Interventions Avoided per 100 patients."""
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    n = float(len(y))
    prev = float(np.mean(y))
    nb = np.zeros_like(thresholds, dtype=np.float64)
    nia = np.zeros_like(thresholds, dtype=np.float64)
    for i, pt in enumerate(thresholds):
        odds = pt / (1.0 - pt)
        pred_pos = p >= pt
        tp = float(np.sum(pred_pos & (y == 1)))
        fp = float(np.sum(pred_pos & (y == 0)))
        nb_m = (tp / n) - (fp / n) * odds
        nb_all = prev - (1.0 - prev) * odds
        nb[i] = nb_m
        nia[i] = ((nb_m - nb_all) / odds) * 100.0
    return nb, nia


def bootstrap_delta_nb(
    y: np.ndarray,
    p_base: np.ndarray,
    p_model: np.ndarray,
    key_pts: List[float],
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> Dict[float, Tuple[float, float, float]]:
    """Return {pt: (delta_nb, ci_lo, ci_hi)} via 2,000-iter bootstrap."""
    y = np.asarray(y, dtype=np.float64)
    n = len(y)
    pts_arr = np.array(key_pts, dtype=np.float64)
    nb_b, _ = compute_dca_curve(y, p_base, pts_arr)
    nb_m, _ = compute_dca_curve(y, p_model, pts_arr)
    obs = nb_m - nb_b

    rng = np.random.default_rng(seed)
    boot_d = np.zeros((n_boot, len(key_pts)), dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        nb_b_i, _ = compute_dca_curve(yb, p_base[idx], pts_arr)
        nb_m_i, _ = compute_dca_curve(yb, p_model[idx], pts_arr)
        boot_d[b, :] = nb_m_i - nb_b_i

    out = {}
    for j, pt in enumerate(key_pts):
        out[pt] = (
            float(obs[j]),
            float(np.percentile(boot_d[:, j], 2.5)),
            float(np.percentile(boot_d[:, j], 97.5)),
        )
    return out


def find_effective_dca_range(
    thresholds: np.ndarray, nb_model: np.ndarray, nb_base: np.ndarray, nb_all: np.ndarray
) -> Tuple[str, str]:
    """Find threshold ranges where Model > max(Treat All, Treat None) and Model > max(Baseline, All, None)."""
    def _fmt_range(mask: np.ndarray) -> str:
        if not np.any(mask):
            return "None"
        idx = np.flatnonzero(mask)
        # Longest contiguous span or overall min-max
        return f"{thresholds[idx[0]]:.2f}–{thresholds[idx[-1]]:.2f}"

    sup_all_none = nb_model > np.maximum(nb_all, 0.0) + 1e-6
    sup_base = nb_model > np.maximum(np.maximum(nb_base, nb_all), 0.0) + 1e-6
    return _fmt_range(sup_all_none), _fmt_range(sup_base)


def youden_threshold(y: np.ndarray, p: np.ndarray) -> float:
    fpr, tpr, thr = roc_curve(y, p)
    j = tpr - fpr
    return float(thr[int(np.argmax(j))])


def subgroup_fluency_metrics(
    y: np.ndarray,
    p: np.ndarray,
    thr_fixed: float = 0.50,
    thr_youden: float = 0.50,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> Dict:
    """Compute subgroup classification & fairness metrics; guard small subgroups."""
    n = len(y)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n < 10 or n_pos < 3 or n_neg < 3:
        return {
            "insufficient": True,
            "n": n,
            "n_pos": n_pos,
            "pos_pct": (100.0 * n_pos / n) if n > 0 else np.nan,
        }

    auc = float(roc_auc_score(y, p))
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        aucs.append(float(roc_auc_score(yb, p[idx])))
    ci_lo, ci_hi = (float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))) if len(aucs) >= 20 else (np.nan, np.nan)

    def _at_thr(t: float) -> Tuple[float, float, float]:
        yhat = (p >= t).astype(int)
        tp = np.sum((yhat == 1) & (y == 1))
        fn = np.sum((yhat == 0) & (y == 1))
        tn = np.sum((yhat == 0) & (y == 0))
        fp = np.sum((yhat == 1) & (y == 0))
        tpr = float(tp / (tp + fn))
        tnr = float(tn / (tn + fp))
        bacc = 0.5 * (tpr + tnr)
        return tpr, tnr, bacc

    tpr_05, tnr_05, bacc_05 = _at_thr(thr_fixed)
    tpr_yj, tnr_yj, bacc_yj = _at_thr(thr_youden)
    brier = float(np.mean((y - p) ** 2))
    return {
        "insufficient": False,
        "n": n,
        "n_pos": n_pos,
        "pos_pct": 100.0 * n_pos / n,
        "auc": auc,
        "auc_lo": ci_lo,
        "auc_hi": ci_hi,
        "tpr_05": tpr_05,
        "tnr_05": tnr_05,
        "bacc_05": bacc_05,
        "tpr_yj": tpr_yj,
        "tnr_yj": tnr_yj,
        "bacc_yj": bacc_yj,
        "brier": brier,
    }


def perm_test_two_group_auc(
    y1: np.ndarray, p1: np.ndarray, y2: np.ndarray, p2: np.ndarray, n_perm: int = N_PERM, seed: int = SEED
) -> Tuple[float, float]:
    """Two-sided permutation test for Delta-AUC = AUC(group1) - AUC(group2)."""
    obs = float(roc_auc_score(y1, p1) - roc_auc_score(y2, p2))
    y_all = np.concatenate([y1, y2])
    p_all = np.concatenate([p1, p2])
    n1 = len(y1)
    n_tot = len(y_all)
    rng = np.random.default_rng(seed)
    ge = 0
    valid = 0
    for _ in range(n_perm):
        perm = rng.permutation(n_tot)
        i1, i2 = perm[:n1], perm[n1:]
        ya, yb = y_all[i1], y_all[i2]
        if len(np.unique(ya)) < 2 or len(np.unique(yb)) < 2:
            continue
        valid += 1
        d = float(roc_auc_score(ya, p_all[i1]) - roc_auc_score(yb, p_all[i2]))
        if abs(d) >= abs(obs) - 1e-12:
            ge += 1
    pval = float((1 + ge) / (valid + 1)) if valid > 0 else np.nan
    return obs, pval


def subgroup_severity_metrics(
    y: np.ndarray, yhat: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED
) -> Dict:
    n = len(y)
    if n < 10:
        return {"insufficient": True, "n": n, "mean_sev": float(np.mean(y)) if n > 0 else np.nan, "sd_sev": float(np.std(y, ddof=1)) if n > 1 else np.nan}
    r = float(np.corrcoef(y, yhat)[0, 1]) if np.std(yhat) > 1e-12 else np.nan
    mae = float(np.mean(np.abs(yhat - y)))
    mse_signed = float(np.mean(yhat - y))  # Pred - Obs
    rng = np.random.default_rng(seed)
    rs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if np.std(yhat[idx]) > 1e-12 and np.std(y[idx]) > 1e-12:
            rs.append(float(np.corrcoef(y[idx], yhat[idx])[0, 1]))
    r_lo, r_hi = (float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))) if len(rs) >= 20 else (np.nan, np.nan)
    return {
        "insufficient": False,
        "n": n,
        "mean_sev": float(np.mean(y)),
        "sd_sev": float(np.std(y, ddof=1)),
        "r": r,
        "r_lo": r_lo,
        "r_hi": r_hi,
        "mae": mae,
        "mean_signed_err": mse_signed,
    }


def perm_test_two_group_mae(
    err1: np.ndarray, err2: np.ndarray, n_perm: int = N_PERM, seed: int = SEED
) -> Tuple[float, float]:
    """Two-sided permutation test for Delta-MAE = MAE(group1) - MAE(group2)."""
    obs = float(np.mean(err1) - np.mean(err2))
    all_e = np.concatenate([err1, err2])
    n1 = len(err1)
    n_tot = len(all_e)
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        perm = rng.permutation(n_tot)
        d = float(np.mean(all_e[perm[:n1]]) - np.mean(all_e[perm[n1:]]))
        if abs(d) >= abs(obs) - 1e-12:
            ge += 1
    return obs, float((1 + ge) / (n_perm + 1))


# =============================================================================
# 3. EXACT MODEL REPRODUCTION (ARC 10-FOLD OOF + CHINA FROZEN ZERO-SHOT)
# =============================================================================
def load_and_reproduce_all_predictions() -> Dict:
    print("=" * 88)
    print("[STEP 1] Loading ARC Discovery & China External Cohorts + Reproducing Exact Predictions")
    print("=" * 88)

    # --- Load ARC ---
    arc = pd.read_csv(ARC_COHORT_CSV)
    ids = arc["participant_id"]
    lesion_200 = pd.read_csv(ARC_LESION200_CSV, index_col=0).reindex(ids).to_numpy(dtype=np.float64)
    xt_df = pd.read_csv(ARC_XTRACT42_CSV, index_col=0).reindex(ids)
    roi_lh = pd.read_csv(ARC_RLSM_LH100_CSV).sort_values("id").reset_index(drop=True)
    mol_df = pd.read_csv(ARC_MOL_CSV, index_col=0).reindex(ids)
    rec_names = list(pd.read_csv(HANSEN_CSV, index_col=0).columns)
    mol_names = [f"Pat_FC_{rn}" for rn in rec_names] + ["Pat_Lesion_Microglia", "Pat_Lesion_Endothelial"]

    # Print exact ARC race distribution & clean race
    print("\n  [ARC Race Raw Value Counts (N = 220)]:")
    for k, v in arc["race"].value_counts(dropna=False).items():
        print(f"    {repr(k):12s}: {int(v)}")

    def _clean_race(val) -> str:
        if pd.isna(val):
            return "Other / Unknown"
        s = str(val).strip().lower()
        if s in ("w", "white", "caucasian"):
            return "White"
        if s in ("b", "black", "african american", "black / african american"):
            return "Black / African American"
        return "Other / Unknown"

    arc["race_clean"] = arc["race"].map(_clean_race)
    arc["sex_clean"] = arc["sex"].astype(str).str.strip().str.upper().map({"M": "Male", "F": "Female"})
    print("  [ARC Race Cleaned Distribution (N = 220)]:")
    for k, v in arc["race_clean"].value_counts().items():
        print(f"    {k:26s}: {int(v)}")

    vol = pd.to_numeric(arc["mni_lesion_ml"], errors="coerce").to_numpy(dtype=np.float64)
    age = pd.to_numeric(arc["age_at_stroke"], errors="coerce")
    age = age.fillna(age.median()).to_numpy(dtype=np.float64)
    sex_num = arc["sex"].astype(str).str.strip().str.upper().map({"M": 1.0, "F": 0.0}).fillna(1.0).to_numpy(dtype=np.float64)
    days = np.log1p(np.clip(pd.to_numeric(arc["wab_days"], errors="coerce").fillna(arc["wab_days"].median()), 0, None)).to_numpy(dtype=np.float64)
    C_full = np.column_stack([vol, age, sex_num, days])

    y_sev_arc = arc["aphasia_severity"].to_numpy(dtype=np.float64)
    nf_mask_arc = arc["is_nonfluent"].notna().to_numpy()
    y_nf_arc = arc.loc[nf_mask_arc, "is_nonfluent"].to_numpy(dtype=int)

    # Exact feature order matching script 29
    valid_xt_cols_29 = [c for c in xt_df.columns if c.endswith(" L") and (xt_df[c] >= 0.05).sum() >= 11]
    X_xt_29 = xt_df[valid_xt_cols_29].to_numpy(dtype=np.float64)
    cov_mask_89 = roi_lh["sufficient_coverage"].astype(bool).to_numpy()
    X_cort_89 = lesion_200[:, :100][:, cov_mask_89]
    X_mol_29 = mol_df.to_numpy(dtype=np.float64)

    arc_model_specs = [
        ("Demo + Volume", C_full, "Demographics + Lesion Volume (Baseline)"),
        ("+ 21 Patient Molecular", np.column_stack([C_full, X_mol_29]), "+ 21 Patient Molecular Biomarkers"),
        ("+ XTRACT-27 Tracts", np.column_stack([C_full, X_xt_29]), "+ XTRACT-27 Left-Hemisphere Tracts"),
        ("+ XTRACT-27 + Cortical", np.column_stack([C_full, X_xt_29, X_cort_89]), "+ XTRACT-27 Tracts + LH-89 Cortical"),
        ("+ XTRACT-27 + Cortical + Molecular", np.column_stack([C_full, X_xt_29, X_cort_89, X_mol_29]), "+ XTRACT-27 + Cortical + Molecular"),
    ]

    kf = KFold(n_splits=10, shuffle=True, random_state=42)
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    alphas = np.logspace(0, 5, 40)
    Cs = np.logspace(-3, 2, 20)

    cv_ref = pd.read_csv(CV10_RECONCILED_CSV).set_index("model")
    arc_oof_nf: Dict[str, np.ndarray] = {}
    arc_oof_sev: Dict[str, np.ndarray] = {}

    print("\n  [ARC 10-Fold OOF Reconciliation vs. cv10_all_models_reconciled.csv]:")
    for short_nm, Xm, ref_nm in arc_model_specs:
        pipe_s = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
        pred_s = cross_val_predict(pipe_s, Xm, y_sev_arc, cv=kf)
        r_s = float(stats.pearsonr(y_sev_arc, pred_s)[0])
        arc_oof_sev[short_nm] = pred_s

        pipe_f = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=Cs, cv=5, max_iter=1000, scoring="roc_auc"))
        prob_f = cross_val_predict(pipe_f, Xm[nf_mask_arc], y_nf_arc, cv=skf, method="predict_proba")[:, 1]
        auc_f = float(roc_auc_score(y_nf_arc, prob_f))
        arc_oof_nf[short_nm] = prob_f

        ref_auc = float(cv_ref.loc[ref_nm, "fluency_auc"])
        ref_r = float(cv_ref.loc[ref_nm, "severity_r"])
        d_auc = abs(auc_f - ref_auc)
        d_r = abs(r_s - ref_r)
        print(
            f"    {short_nm:<36s} | Fluency AUC={auc_f:.4f} (ref {ref_auc:.3f}, |diff|={d_auc:.4f})"
            f" | Severity r={r_s:.4f} (ref {ref_r:.3f}, |diff|={d_r:.4f})"
        )
        assert d_auc < 0.002 and d_r < 0.002, f"Reconciliation failed for {short_nm}!"

    # --- Load China External & Reproduce Exact Frozen ARC -> China Transfer (matching script 36) ---
    cn_clin = pd.read_csv(CN_CLIN_CSV).sort_values("Order").reset_index(drop=True)
    cn_feat = pd.read_csv(CN_FEAT_CSV).sort_values("Order").reset_index(drop=True)
    cn_df = cn_clin.merge(
        cn_feat.drop(columns=[c for c in ["Order", "batch_tag", "Stroke_Type", "WAB_Subtype", "AQ_pre", "AQ_post", "Delta_AQ"] if c in cn_feat.columns]),
        on="subject_key",
        how="left",
    )
    cn_df["severity"] = 100.0 - cn_df["AQ_pre"]

    # Primary cohort (N = 70): LH_Vol_Clean_mL >= 1.0
    prim_mask = cn_df["LH_Vol_Clean_mL"].notna() & (cn_df["LH_Vol_Clean_mL"] >= 1.0)
    cn_prim = cn_df.loc[prim_mask].copy().reset_index(drop=True)

    # Exact feature matrices in script 36 order
    xt27_names_36 = pd.read_csv(ARC_XTRACT27_RES_CSV)["tract"].tolist()
    arc_vol_log = np.log1p(np.clip(vol, 0.0, None))
    arc_X_xt27_36 = xt_df[xt27_names_36].to_numpy(dtype=np.float64)
    arc_X_mol_36 = mol_df[mol_names].to_numpy(dtype=np.float64)

    arc_ext_sets = {
        "Volume Baseline": arc_vol_log[:, None],
        "Molecular-21": arc_X_mol_36,
        "Vol + XTRACT-27 + Molecular-21": np.column_stack([arc_vol_log, arc_X_xt27_36, arc_X_mol_36]),
        "All-Imaging Frozen Model": np.column_stack([arc_vol_log, arc_X_xt27_36, X_cort_89, arc_X_mol_36]),
    }

    # China Primary homologous feature matrices
    cn_vol_log = np.log1p(np.clip(cn_prim["LH_Vol_Clean_mL"].to_numpy(dtype=np.float64), 0.0, None))
    cn_X_xt27 = cn_prim[[f"XT_{nm}" for nm in xt27_names_36]].to_numpy(dtype=np.float64)
    cn_X_mol = cn_prim[mol_names].to_numpy(dtype=np.float64)
    sch_cols = [c for c in cn_prim.columns if c.startswith("SCH_")]
    cn_X_cort89 = cn_prim[sch_cols[:100]].to_numpy(dtype=np.float64)[:, cov_mask_89]

    cn_ext_sets = {
        "Volume Baseline": cn_vol_log[:, None],
        "Molecular-21": cn_X_mol,
        "Vol + XTRACT-27 + Molecular-21": np.column_stack([cn_vol_log, cn_X_xt27, cn_X_mol]),
        "All-Imaging Frozen Model": np.column_stack([cn_vol_log, cn_X_xt27, cn_X_cort89, cn_X_mol]),
    }

    y_sev_cn = cn_prim["severity"].to_numpy(dtype=np.float64)
    y_nf_cn = cn_prim["is_nonfluent"].to_numpy(dtype=int)

    cn_raw_nf: Dict[str, np.ndarray] = {}
    cn_recal_nf: Dict[str, np.ndarray] = {}
    cn_recal_alpha: Dict[str, float] = {}
    cn_raw_sev: Dict[str, np.ndarray] = {}
    cn_recal_sev: Dict[str, np.ndarray] = {}
    cn_recal_shift: Dict[str, float] = {}
    frozen_models_for_timing = {}

    import json
    with open(CN_RESULTS_JSON, "r", encoding="utf-8") as fh:
        ext_ref = json.load(fh)
    ref_map_name = {
        "Volume Baseline": "LogVol_Only",
        "Molecular-21": "Molecular21",
        "Vol + XTRACT-27 + Molecular-21": "Combined_Vol_XT27_Mol21",
        "All-Imaging Frozen Model": "Combined_All_Imaging",
    }
    ref_sev_lookup = {d["Model"]: d["Pearson_r"] for d in ext_ref["test1_zeroshot_severity"] if d["Cohort"] == "Primary"}
    ref_nf_lookup = {d["Model"]: d["ROC_AUC"] for d in ext_ref["test2_zeroshot_fluency"] if d["Cohort"] == "Primary"}

    print("\n  [China External Primary (N = 70) Frozen Zero-Shot Reconciliation vs. external_validation_results.json]:")
    for mname, X_tr in arc_ext_sets.items():
        ms = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
        ms.fit(X_tr, y_sev_arc)
        pred_s_raw = ms.predict(cn_ext_sets[mname])
        shift_s = float(np.mean(y_sev_cn - pred_s_raw))
        pred_s_recal = pred_s_raw + shift_s
        cn_raw_sev[mname] = pred_s_raw
        cn_recal_sev[mname] = pred_s_recal
        cn_recal_shift[mname] = shift_s

        if mname == "Volume Baseline":
            # Single-feature logistic regression has tied ROC-AUC across all positive C;
            # use proper log-loss CV (neg_log_loss) to prevent extreme L2 shrinkage (C=0.001)
            # while preserving 100% identical ROC-AUC (0.7248).
            mf = make_pipeline(
                StandardScaler(),
                LogisticRegressionCV(Cs=Cs, cv=5, max_iter=1000, scoring="neg_log_loss"),
            )
        else:
            mf = make_pipeline(
                StandardScaler(),
                LogisticRegressionCV(Cs=Cs, cv=5, max_iter=1000, scoring="roc_auc"),
            )
        mf.fit(X_tr[nf_mask_arc], y_nf_arc)
        prob_f_raw = mf.predict_proba(cn_ext_sets[mname])[:, 1]
        alpha_f, prob_f_recal = fit_intercept_only_logistic(y_nf_cn, prob_f_raw)
        cn_raw_nf[mname] = prob_f_raw
        cn_recal_nf[mname] = prob_f_recal
        cn_recal_alpha[mname] = alpha_f
        frozen_models_for_timing[mname] = (ms, mf, cn_ext_sets[mname])

        r_cn = float(stats.pearsonr(y_sev_cn, pred_s_raw)[0])
        auc_cn = float(roc_auc_score(y_nf_cn, prob_f_raw))
        ref_r = ref_sev_lookup[ref_map_name[mname]]
        ref_auc = ref_nf_lookup[ref_map_name[mname]]
        print(
            f"    {mname:<32s} | Fluency AUC={auc_cn:.4f} (ref {ref_auc:.4f}, "
            f"raw_p=[{prob_f_raw.min():.3f}, {prob_f_raw.max():.3f}], "
            f"recal_p=[{prob_f_recal.min():.3f}, {prob_f_recal.max():.3f}], alpha={alpha_f:+.3f})"
            f" | Severity r={r_cn:.4f} (ref {ref_r:.4f}, shift={shift_s:+.2f})"
        )
        assert abs(auc_cn - ref_auc) < 1e-3 and abs(r_cn - ref_r) < 1e-3, f"China reconciliation failed for {mname}!"

    return {
        "arc_df": arc,
        "arc_nf_mask": nf_mask_arc,
        "y_nf_arc": y_nf_arc,
        "y_sev_arc": y_sev_arc,
        "arc_oof_nf": arc_oof_nf,
        "arc_oof_sev": arc_oof_sev,
        "cn_df": cn_prim,
        "y_nf_cn": y_nf_cn,
        "y_sev_cn": y_sev_cn,
        "cn_raw_nf": cn_raw_nf,
        "cn_recal_nf": cn_recal_nf,
        "cn_recal_alpha": cn_recal_alpha,
        "cn_raw_sev": cn_raw_sev,
        "cn_recal_sev": cn_recal_sev,
        "cn_recal_shift": cn_recal_shift,
        "frozen_models_for_timing": frozen_models_for_timing,
    }


# =============================================================================
# 4. TASK 1: CALIBRATION AUDIT
# =============================================================================
def run_task1_calibration(data: Dict) -> Dict:
    print("\n" + "=" * 88)
    print("[TASK 1] Calibration Audit (ARC OOF & China External Raw + Intercept-Recalibrated)")
    print("=" * 88)

    y_nf_arc, y_sev_arc = data["y_nf_arc"], data["y_sev_arc"]
    y_nf_cn, y_sev_cn = data["y_nf_cn"], data["y_sev_cn"]

    bin_results = {}
    bin_rows = []
    bins_export = []

    # ARC Fluency (10 bins)
    for mname, prob in data["arc_oof_nf"].items():
        res = compute_binary_calibration_metrics(y_nf_arc, prob, n_bins=10)
        key = ("ARC 10-Fold OOF", mname)
        bin_results[key] = res
        bin_rows.append(_format_bin_cal_row("ARC Discovery (10-Fold OOF)", mname, res))
        bdf = res["Bins_DF"].copy()
        bdf.insert(0, "Model", mname)
        bdf.insert(0, "Cohort", "ARC Discovery (10-Fold OOF)")
        bins_export.append(bdf)

    # China Fluency: Raw Zero-Shot & Intercept-Only Recalibrated (6 quantile bins)
    for mname in ["Volume Baseline", "Molecular-21", "All-Imaging Frozen Model"]:
        for mode, pdict in [
            ("China External (Raw Zero-Shot)", data["cn_raw_nf"]),
            ("China External (Intercept-Recalibrated)", data["cn_recal_nf"]),
        ]:
            res = compute_binary_calibration_metrics(y_nf_cn, pdict[mname], n_bins=6)
            bin_results[(mode, mname)] = res
            bin_rows.append(_format_bin_cal_row(mode, mname, res))
            bdf = res["Bins_DF"].copy()
            bdf.insert(0, "Model", mname)
            bdf.insert(0, "Cohort", mode)
            bins_export.append(bdf)

    reg_results = {}
    reg_rows = []
    # ARC Severity
    for mname in ["Demo + Volume", "+ 21 Patient Molecular", "+ XTRACT-27 Tracts", "+ XTRACT-27 + Cortical"]:
        res = compute_regression_calibration_metrics(y_sev_arc, data["arc_oof_sev"][mname])
        reg_results[("ARC 10-Fold OOF", mname)] = res
        reg_rows.append(_format_reg_cal_row("ARC Discovery (10-Fold OOF)", mname, res))

    # China Severity: Raw + Intercept-Recalibrated
    for mname in ["Volume Baseline", "Molecular-21", "Vol + XTRACT-27 + Molecular-21", "All-Imaging Frozen Model"]:
        for mode, pdict in [
            ("China External (Raw Zero-Shot)", data["cn_raw_sev"]),
            ("China External (Intercept-Recalibrated)", data["cn_recal_sev"]),
        ]:
            res = compute_regression_calibration_metrics(y_sev_cn, pdict[mname])
            reg_results[(mode, mname)] = res
            reg_rows.append(_format_reg_cal_row(mode, mname, res))

    df_bin = pd.DataFrame(bin_rows)
    df_reg = pd.DataFrame(reg_rows)
    df_bins_all = pd.concat(bins_export, ignore_index=True)

    print("\n  --- Binary Fluency Calibration Summary ---")
    print(df_bin[["Cohort", "Model", "N", "AUC_95CI", "Brier_95CI", "BSS", "ECE", "CITL_95CI", "Slope_95CI", "Spiegelhalter_P"]].to_string(index=False))
    print("\n  --- Continuous Severity Calibration Summary ---")
    print(df_reg[["Cohort", "Model", "N", "r_95CI", "R2", "MAE_95CI", "RMSE", "Slope", "Mean_Bias_95CI"]].to_string(index=False))

    return {
        "bin_results": bin_results,
        "reg_results": reg_results,
        "df_bin": df_bin,
        "df_reg": df_reg,
        "df_bins_all": df_bins_all,
    }


def _clean_zero(val: float, dec: int = 3) -> float:
    """Eliminate negative zero (-0.000 / -0.00) at the target decimal precision."""
    if not np.isfinite(val):
        return val
    r = round(float(val), dec)
    return 0.0 if abs(r) < (0.5 * 10 ** (-dec)) else r


def _fmt_ci(val: float, ci: Tuple[float, float], dec: int = 3) -> str:
    v = _clean_zero(val, dec)
    lo = _clean_zero(ci[0], dec)
    hi = _clean_zero(ci[1], dec)
    return f"{v:.{dec}f} ({lo:.{dec}f} to {hi:.{dec}f})"


def _format_bin_cal_row(cohort: str, model: str, res: Dict) -> Dict:
    return {
        "Cohort": cohort,
        "Model": model,
        "N": res["N"],
        "Events_Pct": f"{int(round(res['N'] * res['Prevalence']))} ({res['Prevalence']*100:.1f}%)",
        "AUC": _clean_zero(res["AUC"], 4),
        "AUC_95CI": _fmt_ci(res["AUC"], res["AUC_CI"], 3),
        "Brier": _clean_zero(res["Brier"], 4),
        "Brier_95CI": _fmt_ci(res["Brier"], res["Brier_CI"], 3),
        "BSS": _clean_zero(res["BSS"], 3),
        "BSS_95CI": _fmt_ci(res["BSS"], res["BSS_CI"], 3),
        "ECE": _clean_zero(res["ECE"], 3),
        "ECE_95CI": _fmt_ci(res["ECE"], res["ECE_CI"], 3),
        "CITL": _clean_zero(res["CITL"], 3),
        "CITL_95CI": _fmt_ci(res["CITL"], res["CITL_CI"], 3),
        "Slope": _clean_zero(res["Slope"], 3),
        "Slope_95CI": _fmt_ci(res["Slope"], res["Slope_CI"], 3),
        "Spiegelhalter_z": _clean_zero(res["Spiegelhalter_z"], 3),
        "Spiegelhalter_P": "<0.001" if res["Spiegelhalter_P"] < 0.001 else f"{res['Spiegelhalter_P']:.4f}",
    }


def _format_reg_cal_row(cohort: str, model: str, res: Dict) -> Dict:
    return {
        "Cohort": cohort,
        "Model": model,
        "N": res["N"],
        "r": _clean_zero(res["Pearson_r"], 4),
        "r_95CI": _fmt_ci(res["Pearson_r"], res["r_CI"], 3),
        "R2": _clean_zero(res["R2"], 3),
        "R2_95CI": _fmt_ci(res["R2"], res["R2_CI"], 3),
        "MAE": _clean_zero(res["MAE"], 2),
        "MAE_95CI": _fmt_ci(res["MAE"], res["MAE_CI"], 2),
        "RMSE": _clean_zero(res["RMSE"], 2),
        "RMSE_95CI": _fmt_ci(res["RMSE"], res["RMSE_CI"], 2),
        "Slope": _clean_zero(res["Slope"], 3),
        "Slope_95CI": _fmt_ci(res["Slope"], res["Slope_CI"], 3),
        "Mean_Bias": _clean_zero(res["Mean_Bias"], 2),
        "Mean_Bias_95CI": _fmt_ci(res["Mean_Bias"], res["Bias_CI"], 2),
    }


# =============================================================================
# 5. TASK 2: CLINICAL DECISION CURVE ANALYSIS (DCA)
# =============================================================================
def run_task2_dca(data: Dict) -> Dict:
    print("\n" + "=" * 88)
    print("[TASK 2] Clinical Decision Curve Analysis (Vickers & Elkin 2006)")
    print("=" * 88)

    thresholds = np.round(np.arange(0.05, 0.905, 0.01), 2)
    key_pts = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]

    def _run_cohort_dca(cohort_label: str, y: np.ndarray, models_dict: Dict[str, np.ndarray], base_name: str):
        prev = float(np.mean(y))
        nb_all = prev - (1.0 - prev) * (thresholds / (1.0 - thresholds))
        nb_none = np.zeros_like(thresholds)
        curves = {"Treat All": nb_all, "Treat None": nb_none}
        nia_curves = {}
        for mname, prob in models_dict.items():
            nb, nia = compute_dca_curve(y, prob, thresholds)
            curves[mname] = nb
            nia_curves[mname] = nia

        # Key threshold table + bootstrap Delta-NB vs Baseline
        rows = []
        ranges_summary = []
        for mname, prob in models_dict.items():
            r_all, r_base = find_effective_dca_range(thresholds, curves[mname], curves[base_name], nb_all)
            ranges_summary.append({"Cohort": cohort_label, "Model": mname, "Range_vs_AllNone": r_all, "Range_vs_Baseline": r_base})
            dnb_boot = bootstrap_delta_nb(y, models_dict[base_name], prob, key_pts) if mname != base_name else None
            for pt in key_pts:
                idx = int(np.argmin(np.abs(thresholds - pt)))
                nb_v = float(curves[mname][idx])
                nia_v = float(nia_curves[mname][idx])
                if dnb_boot is not None:
                    dnb, lo, hi = dnb_boot[pt]
                    dnb_c = _clean_zero(dnb, 3)
                    lo_c = _clean_zero(lo, 3)
                    hi_c = _clean_zero(hi, 3)
                    dnb_s = "0.000" if dnb_c == 0.0 else f"{dnb_c:+.3f}"
                    lo_s = "0.000" if lo_c == 0.0 else f"{lo_c:+.3f}"
                    hi_s = "0.000" if hi_c == 0.0 else f"{hi_c:+.3f}"
                    dnb_str = f"{dnb_s} ({lo_s} to {hi_s})"
                else:
                    dnb_str = "Reference"
                rows.append(
                    {
                        "Cohort": cohort_label,
                        "Model": mname,
                        "Threshold_pt": pt,
                        "NB_TreatAll": round(float(nb_all[idx]), 4),
                        "NB_Model": round(nb_v, 4),
                        "Delta_NB_vs_Base_95CI": dnb_str,
                        "NIA_per_100": round(nia_v, 1),
                    }
                )
        return curves, nia_curves, pd.DataFrame(rows), pd.DataFrame(ranges_summary)

    arc_models = {
        "Demo + Volume": data["arc_oof_nf"]["Demo + Volume"],
        "+ 21 Patient Molecular": data["arc_oof_nf"]["+ 21 Patient Molecular"],
        "+ XTRACT-27 Tracts": data["arc_oof_nf"]["+ XTRACT-27 Tracts"],
        "+ XTRACT-27 + Cortical": data["arc_oof_nf"]["+ XTRACT-27 + Cortical"],
    }
    arc_curves, arc_nia, df_dca_arc, df_rng_arc = _run_cohort_dca(
        "ARC Discovery (10-Fold OOF, N=192)", data["y_nf_arc"], arc_models, "Demo + Volume"
    )

    cn_models_recal = {
        "Volume Baseline": data["cn_recal_nf"]["Volume Baseline"],
        "Molecular-21": data["cn_recal_nf"]["Molecular-21"],
        "All-Imaging Frozen Model": data["cn_recal_nf"]["All-Imaging Frozen Model"],
    }
    cn_curves_recal, cn_nia_recal, df_dca_cn_recal, df_rng_cn_recal = _run_cohort_dca(
        "China External (Intercept-Recalibrated, N=70)", data["y_nf_cn"], cn_models_recal, "Volume Baseline"
    )

    cn_models_raw = {
        "Volume Baseline": data["cn_raw_nf"]["Volume Baseline"],
        "Molecular-21": data["cn_raw_nf"]["Molecular-21"],
        "All-Imaging Frozen Model": data["cn_raw_nf"]["All-Imaging Frozen Model"],
    }
    cn_curves_raw, cn_nia_raw, df_dca_cn_raw, df_rng_cn_raw = _run_cohort_dca(
        "China External (Raw Zero-Shot, N=70)", data["y_nf_cn"], cn_models_raw, "Volume Baseline"
    )

    df_dca_all = pd.concat([df_dca_arc, df_dca_cn_recal, df_dca_cn_raw], ignore_index=True)
    df_rng_all = pd.concat([df_rng_arc, df_rng_cn_recal, df_rng_cn_raw], ignore_index=True)

    print("\n  --- Effective DCA Threshold Ranges ---")
    print(df_rng_all.to_string(index=False))

    return {
        "thresholds": thresholds,
        "arc_curves": arc_curves,
        "cn_curves_recal": cn_curves_recal,
        "cn_curves_raw": cn_curves_raw,
        "df_dca_all": df_dca_all,
        "df_rng_all": df_rng_all,
    }


# =============================================================================
# 6. TASK 3: ALGORITHMIC FAIRNESS & SUBGROUP BIAS AUDIT
# =============================================================================
def run_task3_fairness(data: Dict) -> Dict:
    print("\n" + "=" * 88)
    print("[TASK 3] Algorithmic Fairness & Subgroup Bias Audit (5 Dimensions)")
    print("=" * 88)

    arc = data["arc_df"].copy()
    nf_mask = data["arc_nf_mask"]
    arc_nf = arc.loc[nf_mask].copy().reset_index(drop=True)
    cn = data["cn_df"].copy().reset_index(drop=True)

    # Primary audited models
    p_arc_main = data["arc_oof_nf"]["+ XTRACT-27 + Cortical"]
    p_arc_mol = data["arc_oof_nf"]["+ 21 Patient Molecular"]
    s_arc_mol = data["arc_oof_sev"]["+ 21 Patient Molecular"]

    p_cn_main = data["cn_recal_nf"]["All-Imaging Frozen Model"]
    p_cn_mol = data["cn_recal_nf"]["Molecular-21"]
    s_cn_main = data["cn_recal_sev"]["Vol + XTRACT-27 + Molecular-21"]

    thr_arc_main_yj = youden_threshold(data["y_nf_arc"], p_arc_main)
    thr_arc_mol_yj = youden_threshold(data["y_nf_arc"], p_arc_mol)
    thr_cn_main_yj = youden_threshold(data["y_nf_cn"], p_cn_main)
    thr_cn_mol_yj = youden_threshold(data["y_nf_cn"], p_cn_mol)

    # Subgroup masks
    arc_vol_med_nf = float(np.median(arc_nf["mni_lesion_ml"]))
    arc_vol_med_sev = float(np.median(arc["mni_lesion_ml"]))
    cn_vol_med = float(np.median(cn["LH_Vol_Clean_mL"]))

    def _audit_pair(
        cohort_label: str,
        model_fl: str,
        model_sev: str,
        dim_name: str,
        g1_name: str,
        g2_name: str,
        m1_nf: np.ndarray,
        m2_nf: np.ndarray,
        y_nf: np.ndarray,
        p_nf: np.ndarray,
        thr_yj: float,
        m1_sev: np.ndarray,
        m2_sev: np.ndarray,
        y_sev: np.ndarray,
        yhat_sev: np.ndarray,
        forest_flag: bool = False,
    ) -> List[Dict]:
        f1 = subgroup_fluency_metrics(y_nf[m1_nf], p_nf[m1_nf], 0.50, thr_yj)
        f2 = subgroup_fluency_metrics(y_nf[m2_nf], p_nf[m2_nf], 0.50, thr_yj)
        s1 = subgroup_severity_metrics(y_sev[m1_sev], yhat_sev[m1_sev])
        s2 = subgroup_severity_metrics(y_sev[m2_sev], yhat_sev[m2_sev])

        if not f1["insufficient"] and not f2["insufficient"]:
            d_auc, p_auc = perm_test_two_group_auc(y_nf[m1_nf], p_nf[m1_nf], y_nf[m2_nf], p_nf[m2_nf])
            eq_opp = f1["tpr_05"] - f2["tpr_05"]
            eq_odds = max(abs(f1["tpr_05"] - f2["tpr_05"]), abs((1.0 - f1["tnr_05"]) - (1.0 - f2["tnr_05"])))
        else:
            d_auc, p_auc, eq_opp, eq_odds = np.nan, np.nan, np.nan, np.nan

        if not s1["insufficient"] and not s2["insufficient"]:
            d_mae, p_mae = perm_test_two_group_mae(
                np.abs(yhat_sev[m1_sev] - y_sev[m1_sev]),
                np.abs(yhat_sev[m2_sev] - y_sev[m2_sev]),
            )
        else:
            d_mae, p_mae = np.nan, np.nan

        out_rows = []
        for idx_g, (gname, fg, sg) in enumerate([(g1_name, f1, s1), (g2_name, f2, s2)]):
            out_rows.append(
                {
                    "Cohort": cohort_label,
                    "Fluency_Model": model_fl,
                    "Severity_Model": model_sev,
                    "Dimension": dim_name,
                    "Subgroup": gname,
                    "N_Fluency": fg["n"],
                    "NonFluent_n_Pct": f"{fg['n_pos']} ({fg['pos_pct']:.1f}%)" if fg["n"] > 0 else "0",
                    "N_Severity": sg["n"],
                    "Severity_Mean_SD": f"{sg['mean_sev']:.1f} ± {sg['sd_sev']:.1f}" if np.isfinite(sg.get("sd_sev", np.nan)) else "Insufficient n",
                    "AUC": np.nan if fg["insufficient"] else round(fg["auc"], 4),
                    "AUC_Lo": np.nan if fg["insufficient"] else round(fg["auc_lo"], 4),
                    "AUC_Hi": np.nan if fg["insufficient"] else round(fg["auc_hi"], 4),
                    "AUC_95CI": "Insufficient n" if fg["insufficient"] else f"{fg['auc']:.3f} ({fg['auc_lo']:.3f}–{fg['auc_hi']:.3f})",
                    "TPR_05": np.nan if fg["insufficient"] else round(fg["tpr_05"], 3),
                    "TNR_05": np.nan if fg["insufficient"] else round(fg["tnr_05"], 3),
                    "BAcc_05": np.nan if fg["insufficient"] else round(fg["bacc_05"] * 100.0, 1),
                    "TPR_Youden": np.nan if fg["insufficient"] else round(fg["tpr_yj"], 3),
                    "TNR_Youden": np.nan if fg["insufficient"] else round(fg["tnr_yj"], 3),
                    "BAcc_Youden": np.nan if fg["insufficient"] else round(fg["bacc_yj"] * 100.0, 1),
                    "Brier": np.nan if fg["insufficient"] else round(fg["brier"], 3),
                    "Delta_AUC": (round(d_auc, 3) if np.isfinite(d_auc) else np.nan) if idx_g == 0 else np.nan,
                    "P_diff_AUC": (round(p_auc, 4) if np.isfinite(p_auc) else np.nan) if idx_g == 0 else np.nan,
                    "Equal_Opp_dTPR": (round(eq_opp, 3) if np.isfinite(eq_opp) else np.nan) if idx_g == 0 else np.nan,
                    "Equal_Odds_MaxDiff": (round(eq_odds, 3) if np.isfinite(eq_odds) else np.nan) if idx_g == 0 else np.nan,
                    "Sev_r_95CI": "Insufficient n" if sg["insufficient"] else f"{sg['r']:.3f} ({sg['r_lo']:.3f}–{sg['r_hi']:.3f})",
                    "Sev_MAE": np.nan if sg["insufficient"] else round(sg["mae"], 2),
                    "Sev_Mean_Bias": np.nan if sg["insufficient"] else round(sg["mean_signed_err"], 2),
                    "Delta_MAE": (round(d_mae, 2) if np.isfinite(d_mae) else np.nan) if idx_g == 0 else np.nan,
                    "P_diff_MAE": (round(p_mae, 4) if np.isfinite(p_mae) else np.nan) if idx_g == 0 else np.nan,
                    "In_Forest": forest_flag,
                }
            )
        return out_rows

    rows: List[Dict] = []

    # ---- ARC Discovery Main Models (+XTRACT-27+Cortical for Fluency; +21 Molecular for Severity) ----
    arc_pairs = [
        ("Sex", "Male", "Female",
         (arc_nf["sex_clean"] == "Male").to_numpy(), (arc_nf["sex_clean"] == "Female").to_numpy(),
         (arc["sex_clean"] == "Male").to_numpy(), (arc["sex_clean"] == "Female").to_numpy(), True),
        ("Age", "< 60 years", "≥ 60 years",
         (arc_nf["age_at_stroke"] < 60).to_numpy(), (arc_nf["age_at_stroke"] >= 60).to_numpy(),
         (arc["age_at_stroke"] < 60).to_numpy(), (arc["age_at_stroke"] >= 60).to_numpy(), True),
        ("Race", "White", "Black / African American",
         (arc_nf["race_clean"] == "White").to_numpy(), (arc_nf["race_clean"] == "Black / African American").to_numpy(),
         (arc["race_clean"] == "White").to_numpy(), (arc["race_clean"] == "Black / African American").to_numpy(), True),
        ("Lesion Size", f"< Median ({arc_vol_med_nf:.1f} mL)", f"≥ Median ({arc_vol_med_nf:.1f} mL)",
         (arc_nf["mni_lesion_ml"] < arc_vol_med_nf).to_numpy(), (arc_nf["mni_lesion_ml"] >= arc_vol_med_nf).to_numpy(),
         (arc["mni_lesion_ml"] < arc_vol_med_sev).to_numpy(), (arc["mni_lesion_ml"] >= arc_vol_med_sev).to_numpy(), False),
    ]
    for dim, g1, g2, m1f, m2f, m1s, m2s, fflag in arc_pairs:
        rows.extend(
            _audit_pair(
                "ARC Discovery", "+ XTRACT-27 + Cortical", "+ 21 Patient Molecular",
                dim, g1, g2, m1f, m2f, data["y_nf_arc"], p_arc_main, thr_arc_main_yj,
                m1s, m2s, data["y_sev_arc"], s_arc_mol, forest_flag=fflag,
            )
        )
        # Also audit ARC + 21 Patient Molecular for Fluency (secondary)
        rows.extend(
            _audit_pair(
                "ARC Discovery (Mol-21)", "+ 21 Patient Molecular", "+ 21 Patient Molecular",
                dim, g1, g2, m1f, m2f, data["y_nf_arc"], p_arc_mol, thr_arc_mol_yj,
                m1s, m2s, data["y_sev_arc"], s_arc_mol, forest_flag=False,
            )
        )

    # Record ARC Other/Unknown Race transparently as Insufficient n
    unk_nf = (arc_nf["race_clean"] == "Other / Unknown").to_numpy()
    unk_sev = (arc["race_clean"] == "Other / Unknown").to_numpy()
    if int(unk_sev.sum()) > 0:
        rows.append(
            {
                "Cohort": "ARC Discovery",
                "Fluency_Model": "+ XTRACT-27 + Cortical",
                "Severity_Model": "+ 21 Patient Molecular",
                "Dimension": "Race",
                "Subgroup": "Other / Unknown",
                "N_Fluency": int(unk_nf.sum()),
                "NonFluent_n_Pct": f"{int(data['y_nf_arc'][unk_nf].sum())} (Insufficient n)",
                "N_Severity": int(unk_sev.sum()),
                "Severity_Mean_SD": "Insufficient n",
                "AUC_95CI": "Insufficient n",
                "Sev_r_95CI": "Insufficient n",
                "In_Forest": False,
            }
        )

    # ---- China External Main Models (All-Imaging Frozen for Fluency; Vol+XT27+Mol21 for Severity) ----
    cn_isch = (cn["Stroke_Type"].astype(str).str.strip() == "Ischemic").to_numpy()
    cn_hem = ~cn_isch
    cn_unil = (cn["QC_Tier_Clean"] == "Pass_Unilateral_LH").to_numpy()
    cn_bilat = ~cn_unil
    cn_subac = (cn["Days_Post_Stroke"] <= 90).to_numpy()
    cn_chron = ~cn_subac

    cn_pairs = [
        ("Sex", "Male", "Female", (cn["Sex"] == "Male").to_numpy(), (cn["Sex"] == "Female").to_numpy(), True),
        ("Age", "< 60 years", "≥ 60 years", (cn["Age"] < 60).to_numpy(), (cn["Age"] >= 60).to_numpy(), True),
        ("Stroke Etiology", "Ischemic", "Hemorrhagic / Mixed", cn_isch, cn_hem, True),
        ("Lesion Laterality", "Strict Unilateral LH", "Bilateral / Old RH Flag", cn_unil, cn_bilat, True),
        ("Post-Stroke Phase", "Subacute (≤ 90 d)", "Chronic (> 90 d)", cn_subac, cn_chron, True),
        ("Lesion Size", f"< Median ({cn_vol_med:.1f} mL)", f"≥ Median ({cn_vol_med:.1f} mL)",
         (cn["LH_Vol_Clean_mL"] < cn_vol_med).to_numpy(), (cn["LH_Vol_Clean_mL"] >= cn_vol_med).to_numpy(), False),
    ]
    for dim, g1, g2, m1, m2, fflag in cn_pairs:
        rows.extend(
            _audit_pair(
                "China External", "All-Imaging Frozen", "Vol + XT27 + Mol21 (Recal)",
                dim, g1, g2, m1, m2, data["y_nf_cn"], p_cn_main, thr_cn_main_yj,
                m1, m2, data["y_sev_cn"], s_cn_main, forest_flag=fflag,
            )
        )
        rows.extend(
            _audit_pair(
                "China External (Mol-21)", "Molecular-21 Frozen", "Molecular-21 (Recal)",
                dim, g1, g2, m1, m2, data["y_nf_cn"], p_cn_mol, thr_cn_mol_yj,
                m1, m2, data["y_sev_cn"], data["cn_recal_sev"]["Molecular-21"], forest_flag=False,
            )
        )

    # Cross-National / Cross-Linguistic Overview (US English Chronic ARC vs Chinese Mandarin Subacute External)
    d_auc_nat, p_auc_nat = perm_test_two_group_auc(data["y_nf_arc"], p_arc_main, data["y_nf_cn"], p_cn_main)
    d_mae_nat, p_mae_nat = perm_test_two_group_mae(
        np.abs(s_arc_mol - data["y_sev_arc"]), np.abs(s_cn_main - data["y_sev_cn"])
    )
    f_us = subgroup_fluency_metrics(data["y_nf_arc"], p_arc_main, 0.50, thr_arc_main_yj)
    f_cn = subgroup_fluency_metrics(data["y_nf_cn"], p_cn_main, 0.50, thr_cn_main_yj)
    s_us = subgroup_severity_metrics(data["y_sev_arc"], s_arc_mol)
    s_cn = subgroup_severity_metrics(data["y_sev_cn"], s_cn_main)
    eq_opp_nat = f_us["tpr_05"] - f_cn["tpr_05"]
    eq_odds_nat = max(abs(f_us["tpr_05"] - f_cn["tpr_05"]), abs((1.0 - f_us["tnr_05"]) - (1.0 - f_cn["tnr_05"])))

    for idx_g, (gname, fg, sg, fl_m, sv_m) in enumerate([
        ("US English Chronic (ARC)", f_us, s_us, "+ XTRACT-27 + Cortical", "+ 21 Patient Molecular"),
        ("Chinese Mandarin Subacute (External)", f_cn, s_cn, "All-Imaging Frozen", "Vol + XT27 + Mol21 (Recal)"),
    ]):
        rows.append(
            {
                "Cohort": "Cross-National Overview",
                "Fluency_Model": fl_m,
                "Severity_Model": sv_m,
                "Dimension": "Ethnicity & Language",
                "Subgroup": gname,
                "N_Fluency": fg["n"],
                "NonFluent_n_Pct": f"{fg['n_pos']} ({fg['pos_pct']:.1f}%)",
                "N_Severity": sg["n"],
                "Severity_Mean_SD": f"{sg['mean_sev']:.1f} ± {sg['sd_sev']:.1f}",
                "AUC": round(fg["auc"], 4),
                "AUC_Lo": round(fg["auc_lo"], 4),
                "AUC_Hi": round(fg["auc_hi"], 4),
                "AUC_95CI": f"{fg['auc']:.3f} ({fg['auc_lo']:.3f}–{fg['auc_hi']:.3f})",
                "TPR_05": round(fg["tpr_05"], 3),
                "TNR_05": round(fg["tnr_05"], 3),
                "BAcc_05": round(fg["bacc_05"] * 100.0, 1),
                "TPR_Youden": round(fg["tpr_yj"], 3),
                "TNR_Youden": round(fg["tnr_yj"], 3),
                "BAcc_Youden": round(fg["bacc_yj"] * 100.0, 1),
                "Brier": round(fg["brier"], 3),
                "Delta_AUC": round(d_auc_nat, 3) if idx_g == 0 else np.nan,
                "P_diff_AUC": round(p_auc_nat, 4) if idx_g == 0 else np.nan,
                "Equal_Opp_dTPR": round(eq_opp_nat, 3) if idx_g == 0 else np.nan,
                "Equal_Odds_MaxDiff": round(eq_odds_nat, 3) if idx_g == 0 else np.nan,
                "Sev_r_95CI": f"{sg['r']:.3f} ({sg['r_lo']:.3f}–{sg['r_hi']:.3f})",
                "Sev_MAE": round(sg["mae"], 2),
                "Sev_Mean_Bias": _clean_zero(sg["mean_signed_err"], 2),
                "Delta_MAE": round(d_mae_nat, 2) if idx_g == 0 else np.nan,
                "P_diff_MAE": round(p_mae_nat, 4) if idx_g == 0 else np.nan,
                "In_Forest": False,
            }
        )

    df_fair = pd.DataFrame(rows)
    main_fair = df_fair[df_fair["Cohort"].isin(["ARC Discovery", "China External", "Cross-National Overview"])].copy()
    print("\n  --- Algorithmic Fairness Audit (Primary Models) ---")
    cols_show = ["Cohort", "Dimension", "Subgroup", "N_Fluency", "AUC_95CI", "Delta_AUC", "P_diff_AUC", "Equal_Opp_dTPR", "Sev_MAE", "Sev_Mean_Bias", "P_diff_MAE"]
    print(main_fair[cols_show].to_string(index=False))

    return {"df_fair_all": df_fair, "df_fair_main": main_fair}


# =============================================================================
# 7. TASK 4: PURE-CPU LIGHTWEIGHT DEPLOYMENT BENCHMARK
# =============================================================================
def run_task4_cpu_benchmark(data: Dict) -> Dict:
    print("\n" + "=" * 88)
    print("[TASK 4] Pure-CPU Lightweight Clinical Deployment Timing & Hardware Benchmark")
    print("=" * 88)

    b79 = pd.read_csv(CN_BATCH_SUM_CSV)
    valid78 = b79[b79["QC_Tier"] != "Corrupt_Pre_T1"].copy()
    fresh_dl = valid78[pd.to_numeric(valid78["DL_Infer_Sec"], errors="coerce") > 0.0].copy()
    n_cached = int(len(valid78) - len(fresh_dl))

    # Live single-patient inference benchmark (200 repeats on frozen All-Imaging model)
    ms, mf, X_te = data["frozen_models_for_timing"]["All-Imaging Frozen Model"]
    x_one = X_te[:1, :]
    n_rep = 200
    t0 = time.perf_counter()
    for _ in range(n_rep):
        _ = ms.predict(x_one)
        _ = mf.predict_proba(x_one)
    infer_ms = (time.perf_counter() - t0) * 1000.0 / n_rep

    # Hardware detection (Windows-safe)
    cpu_name = platform.processor() or "x86_64 CPU"
    logical_cores = os.cpu_count() or 0
    ram_gb = np.nan
    try:
        import ctypes
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(stat)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        ram_gb = stat.ullTotalPhys / (1024.0 ** 3)
    except Exception:
        pass

    try:
        import winreg
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        cpu_name = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    except Exception:
        pass

    stages = [
        ("Affine 1 mm MNI Registration", "Affine1mm_Sec", valid78),
        ("DKFZ ATLAS v2.0 nnU-Net v2 Segmentation*", "DL_Infer_Sec", fresh_dl),
        ("Lesion-Masked CFM-SyN 2 mm Registration", "CFM_SyN2mm_Sec", valid78),
        ("End-to-End Imaging Pipeline Total*", "Total_Sec", fresh_dl),
    ]
    rows = []
    for label, col, df_src in stages:
        v = pd.to_numeric(df_src[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
        q25, med, q75 = np.percentile(v, [25, 50, 75])
        rows.append(
            {
                "Pipeline_Stage": label,
                "N_Cases": int(len(v)),
                "Mean_SD": f"{np.mean(v):.2f} ± {np.std(v, ddof=1):.2f} s",
                "Median_IQR": f"{med:.2f} ({q25:.2f}–{q75:.2f}) s",
                "Min_Max": f"{np.min(v):.2f}–{np.max(v):.2f} s",
                "Mean_Sec": round(float(np.mean(v)), 2),
                "SD_Sec": round(float(np.std(v, ddof=1)), 2),
                "Median_Sec": round(float(med), 2),
                "IQR_Low_Sec": round(float(q25), 2),
                "IQR_High_Sec": round(float(q75), 2),
            }
        )

    med_inf_str = "< 0.001 s" if infer_ms < 1.0 else f"~{infer_ms / 1000.0:.3f} s"
    rng_inf_str = "CPU-only (< 1 ms)" if infer_ms < 1.0 else f"CPU-only (~{infer_ms:.0f} ms)"
    rows.append(
        {
            "Pipeline_Stage": "Frozen Ridge + Logistic Model Inference (Single Case)",
            "N_Cases": n_rep,
            "Mean_SD": f"{infer_ms:.3f} ms (200-run avg)",
            "Median_IQR": med_inf_str,
            "Min_Max": rng_inf_str,
            "Mean_Sec": round(infer_ms / 1000.0, 6),
            "SD_Sec": 0.0,
            "Median_Sec": round(infer_ms / 1000.0, 6),
            "IQR_Low_Sec": round(infer_ms / 1000.0, 6),
            "IQR_High_Sec": round(infer_ms / 1000.0, 6),
        }
    )

    hw_info = {
        "CPU_Model": cpu_name,
        "Logical_Cores": logical_cores,
        "RAM_GB": round(float(ram_gb), 1) if np.isfinite(ram_gb) else "N/A",
        "GPU_Accelerator": "None (Pure CPU-Only Execution)",
        "OS": f"{platform.system()} {platform.release()}",
        "Inference_ms": round(infer_ms, 3),
        "Fresh_DL_Cases": int(len(fresh_dl)),
        "Excluded_Cached_Cases": n_cached,
    }
    df_time = pd.DataFrame(rows)
    print("\n  --- Hardware Specification ---")
    for k, v in hw_info.items():
        print(f"    {k:<22s}: {v}")
    print(f"\n  --- Single-Case Pure-CPU Runtime (*N = {len(fresh_dl)} freshly timed cases; {n_cached} cached pilot runs with DL_Infer_Sec = 0 s excluded) ---")
    print(df_time[["Pipeline_Stage", "N_Cases", "Mean_SD", "Median_IQR", "Min_Max"]].to_string(index=False))

    return {"df_time": df_time, "hw_info": hw_info}


# =============================================================================
# 8. TASK 5A: 600 DPI 2x2 PUBLICATION FIGURE (NATURE / LANCET STYLE)
# =============================================================================
def generate_publication_figure(data: Dict, cal: Dict, dca: Dict, fair: Dict) -> Dict[str, Path]:
    print("\n" + "=" * 88)
    print("[TASK 5A] Generating 600 dpi 2x2 Publication Figure (Calibration + DCA + Severity + Fairness)")
    print("=" * 88)

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "axes.unicode_minus": True,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": PAL["axis"],
            "axes.linewidth": 0.85,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 3.4,
            "ytick.major.size": 3.4,
            "xtick.color": PAL["axis"],
            "ytick.color": PAL["axis"],
            "text.color": PAL["dark"],
        }
    )

    fig = plt.figure(figsize=(15.2, 11.4))
    fig.patch.set_facecolor("white")

    # Outer 2x2 GridSpec (extra top breathing room for above-axis legends on Panel A)
    outer = gridspec.GridSpec(
        2, 2, figure=fig,
        left=0.055, right=0.975, top=0.910, bottom=0.055,
        wspace=0.20, hspace=0.29,
    )

    # -------------------------------------------------------------------------
    # PANEL A: Fluency Calibration Curves (Left: ARC OOF; Right: China External)
    # -------------------------------------------------------------------------
    gs_a = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 0], wspace=0.25)
    ax_a1 = fig.add_subplot(gs_a[0, 0])
    ax_a2 = fig.add_subplot(gs_a[0, 1])

    # Panel A1: ARC 10-Fold OOF
    ax_a1.plot([0, 1], [0, 1], color="#94A3B8", linestyle="--", linewidth=0.95, zorder=1)
    arc_cal_specs = [
        ("Demo + Volume", PAL["gray"], "Baseline"),
        ("+ 21 Patient Molecular", PAL["teal"], "+21 Molecular"),
        ("+ XTRACT-27 + Cortical", PAL["blue"], "+XTRACT+Cortical"),
    ]
    for mname, col, short_lbl in arc_cal_specs:
        r = cal["bin_results"][("ARC 10-Fold OOF", mname)]
        ax_a1.plot(
            r["LOWESS_x"], np.clip(r["LOWESS_y"], 0, 1),
            color=col, linewidth=1.85,
            label=f"{short_lbl} (Brier {r['Brier']:.3f}, Slope {r['Slope']:.2f})",
            zorder=4,
        )
        if mname == "+ XTRACT-27 + Cortical":
            bdf = r["Bins_DF"]
            yerr_lo = np.maximum(0.0, bdf["Obs_Rate"] - bdf["Wilson_CI_Low"])
            yerr_hi = np.maximum(0.0, bdf["Wilson_CI_High"] - bdf["Obs_Rate"])
            ax_a1.errorbar(
                bdf["Mean_Pred_Prob"], bdf["Obs_Rate"],
                yerr=[yerr_lo, yerr_hi], fmt="o", markersize=3.8,
                color=col, markeredgecolor="white", markeredgewidth=0.6,
                elinewidth=0.9, capsize=2.0, alpha=0.85, zorder=5,
            )

    # Bottom rug / probability histogram for ARC
    p_rug_a = data["arc_oof_nf"]["+ XTRACT-27 + Cortical"]
    counts_a, edges_a = np.histogram(p_rug_a, bins=16, range=(0, 1))
    ax_a1.bar(
        edges_a[:-1], counts_a / max(counts_a.max(), 1) * 0.10,
        width=np.diff(edges_a), align="edge",
        color=PAL["blue"], alpha=0.16, edgecolor="none", zorder=2,
    )
    ax_a1.set_xlim(0, 1)
    ax_a1.set_ylim(0, 1.03)
    ax_a1.set_xlabel("Predicted Probability (Non-Fluent)", fontsize=8.8)
    ax_a1.set_ylabel("Observed Proportion", fontsize=8.8)
    ax_a1.set_title("ARC Discovery 10-Fold CV, N = 192", fontsize=9.3, fontweight="bold", pad=38)
    ax_a1.legend(
        loc="lower center", bbox_to_anchor=(0.50, 1.005), ncol=1,
        frameon=False, fontsize=7.8, handlelength=1.7, labelspacing=0.28,
    )
    ax_a1.tick_params(labelsize=8.0)

    # Panel A2: China External (Raw Zero-Shot dashed vs Intercept-Recalibrated solid)
    ax_a2.plot([0, 1], [0, 1], color="#94A3B8", linestyle="--", linewidth=0.95, zorder=1)
    r_cn_raw = cal["bin_results"][("China External (Raw Zero-Shot)", "All-Imaging Frozen Model")]
    r_cn_rec = cal["bin_results"][("China External (Intercept-Recalibrated)", "All-Imaging Frozen Model")]
    citl_rec_clean = _clean_zero(r_cn_rec["CITL"], 2)
    ax_a2.plot(
        r_cn_raw["LOWESS_x"], np.clip(r_cn_raw["LOWESS_y"], 0, 1),
        color=PAL["ochre"], linestyle="--", linewidth=1.7,
        label=f"Raw Zero-Shot (Brier {r_cn_raw['Brier']:.3f}, CITL {r_cn_raw['CITL']:+.2f})",
        zorder=3,
    )
    ax_a2.plot(
        r_cn_rec["LOWESS_x"], np.clip(r_cn_rec["LOWESS_y"], 0, 1),
        color=PAL["red"], linestyle="-", linewidth=1.95,
        label=f"Intercept-Recal (Brier {r_cn_rec['Brier']:.3f}, CITL {citl_rec_clean:.2f})",
        zorder=4,
    )
    bdf_cn = r_cn_rec["Bins_DF"]
    yerr_lo = np.maximum(0.0, bdf_cn["Obs_Rate"] - bdf_cn["Wilson_CI_Low"])
    yerr_hi = np.maximum(0.0, bdf_cn["Wilson_CI_High"] - bdf_cn["Obs_Rate"])
    ax_a2.errorbar(
        bdf_cn["Mean_Pred_Prob"], bdf_cn["Obs_Rate"],
        yerr=[yerr_lo, yerr_hi], fmt="o", markersize=4.0,
        color=PAL["red"], markeredgecolor="white", markeredgewidth=0.6,
        elinewidth=0.9, capsize=2.0, alpha=0.85, zorder=5,
    )
    p_rug_c = data["cn_recal_nf"]["All-Imaging Frozen Model"]
    counts_c, edges_c = np.histogram(p_rug_c, bins=14, range=(0, 1))
    ax_a2.bar(
        edges_c[:-1], counts_c / max(counts_c.max(), 1) * 0.08,
        width=np.diff(edges_c), align="edge",
        color=PAL["red"], alpha=0.16, edgecolor="none", zorder=2,
    )
    ax_a2.set_xlim(0, 1)
    ax_a2.set_ylim(0, 1.03)
    ax_a2.set_xlabel("Predicted Probability (Non-Fluent)", fontsize=8.8)
    ax_a2.set_ylabel("Observed Proportion", fontsize=8.8)
    ax_a2.set_title("China External Validation, N = 70", fontsize=9.3, fontweight="bold", pad=38)
    ax_a2.legend(
        loc="lower center", bbox_to_anchor=(0.50, 1.02), ncol=1,
        frameon=False, fontsize=7.8, handlelength=1.7, labelspacing=0.35,
    )
    ax_a2.tick_params(labelsize=8.0)

    # Panel A bold corner letter
    ax_a1.text(-0.18, 1.15, "A", transform=ax_a1.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left")

    # -------------------------------------------------------------------------
    # PANEL B: Clinical Decision Curve Analysis (Left: ARC OOF; Right: China Recal)
    # -------------------------------------------------------------------------
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 1], wspace=0.25)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[0, 1])

    thr = dca["thresholds"]
    # Panel B1: ARC DCA
    ax_b1.plot(thr, dca["arc_curves"]["Treat All"], color="#94A3B8", linestyle="--", linewidth=1.0, label="Treat All")
    ax_b1.axhline(0.0, color="#CBD5E1", linestyle=":", linewidth=1.0, label="Treat None")
    ax_b1.plot(thr, dca["arc_curves"]["Demo + Volume"], color=PAL["gray"], linewidth=1.55, label="Baseline")
    ax_b1.plot(thr, dca["arc_curves"]["+ 21 Patient Molecular"], color=PAL["teal"], linewidth=1.75, label="+21 Molecular")
    ax_b1.plot(thr, dca["arc_curves"]["+ XTRACT-27 + Cortical"], color=PAL["blue"], linewidth=1.95, label="+XTRACT+Cortical")
    # Highlight positive Delta-NB region over Baseline
    better_a = dca["arc_curves"]["+ XTRACT-27 + Cortical"] > np.maximum(dca["arc_curves"]["Demo + Volume"], 0.0)
    ax_b1.fill_between(
        thr,
        np.maximum(dca["arc_curves"]["Demo + Volume"], 0.0),
        dca["arc_curves"]["+ XTRACT-27 + Cortical"],
        where=better_a,
        color=PAL["blue"],
        alpha=0.12,
        zorder=1,
    )
    ax_b1.set_xlim(0.05, 0.90)
    ax_b1.set_ylim(-0.06, 0.56)
    ax_b1.set_xlabel("Threshold Probability", fontsize=8.8)
    ax_b1.set_ylabel("Net Benefit", fontsize=8.8)
    ax_b1.set_title("ARC Decision Curve, N = 192", fontsize=9.3, fontweight="bold", pad=12)
    ax_b1.legend(loc="upper right", frameon=False, fontsize=7.9, handlelength=1.6)
    ax_b1.tick_params(labelsize=8.0)

    # Panel B2: China External DCA (Intercept-Recalibrated)
    ax_b2.plot(thr, dca["cn_curves_recal"]["Treat All"], color="#94A3B8", linestyle="--", linewidth=1.0, label="Treat All")
    ax_b2.axhline(0.0, color="#CBD5E1", linestyle=":", linewidth=1.0, label="Treat None")
    ax_b2.plot(thr, dca["cn_curves_recal"]["Volume Baseline"], color=PAL["gray"], linewidth=1.55, label="Volume Baseline")
    ax_b2.plot(thr, dca["cn_curves_recal"]["Molecular-21"], color=PAL["teal"], linewidth=1.75, label="Molecular-21")
    ax_b2.plot(thr, dca["cn_curves_recal"]["All-Imaging Frozen Model"], color=PAL["red"], linewidth=1.95, label="All-Imaging Frozen")
    better_c = dca["cn_curves_recal"]["All-Imaging Frozen Model"] > np.maximum(dca["cn_curves_recal"]["Volume Baseline"], 0.0)
    ax_b2.fill_between(
        thr,
        np.maximum(dca["cn_curves_recal"]["Volume Baseline"], 0.0),
        dca["cn_curves_recal"]["All-Imaging Frozen Model"],
        where=better_c,
        color=PAL["red"],
        alpha=0.12,
        zorder=1,
    )
    ax_b2.set_xlim(0.05, 0.90)
    ax_b2.set_ylim(-0.08, 0.78)
    ax_b2.set_xlabel("Threshold Probability", fontsize=8.8)
    ax_b2.set_ylabel("Net Benefit", fontsize=8.8)
    ax_b2.set_title("China External Decision Curve, N = 70", fontsize=9.3, fontweight="bold", pad=12)
    ax_b2.legend(loc="lower left", frameon=False, fontsize=7.9, handlelength=1.6)
    ax_b2.tick_params(labelsize=8.0)

    ax_b1.text(-0.18, 1.15, "B", transform=ax_b1.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left")

    # -------------------------------------------------------------------------
    # PANEL C: Severity Regression Calibration (Left: ARC N=220; Right: China N=70)
    # -------------------------------------------------------------------------
    gs_c = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1, 0], wspace=0.25)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    ax_c2 = fig.add_subplot(gs_c[0, 1])

    def _plot_reg_panel(ax, y_obs, y_pred, color, title_str, cal_dict):
        ax.plot([0, 100], [0, 100], color="#94A3B8", linestyle="--", linewidth=0.95, zorder=1)
        ax.scatter(
            y_pred, y_obs, s=22, facecolor=color, edgecolor="white",
            linewidth=0.45, alpha=0.72, zorder=3,
        )
        # OLS regression line + 95% confidence band
        x_grid = np.linspace(max(0, y_pred.min() - 2), min(100, y_pred.max() + 2), 100)
        slope_fit, int_fit = np.polyfit(y_pred, y_obs, 1)
        y_fit = int_fit + slope_fit * x_grid
        # Standard error of fit
        n = len(y_obs)
        resid = y_obs - (int_fit + slope_fit * y_pred)
        s_err = np.sqrt(np.sum(resid ** 2) / (n - 2))
        xbar = np.mean(y_pred)
        ssx = np.sum((y_pred - xbar) ** 2)
        t_crit = stats.t.ppf(0.975, df=n - 2)
        ci_half = t_crit * s_err * np.sqrt(1.0 / n + ((x_grid - xbar) ** 2) / max(ssx, 1e-12))
        ax.plot(x_grid, y_fit, color=color, linewidth=1.8, zorder=4)
        ax.fill_between(x_grid, y_fit - ci_half, y_fit + ci_half, color=color, alpha=0.14, zorder=2)

        ax.set_xlim(0, 102)
        ax.set_ylim(0, 102)
        ax.set_xlabel("Predicted Severity (100 − WAB-AQ)", fontsize=8.8)
        ax.set_ylabel("Observed Severity (100 − WAB-AQ)", fontsize=8.8)
        ax.set_title(title_str, fontsize=9.2, fontweight="bold", pad=8)
        stats_txt = (
            rf"$\mathit{{r}}$ = {cal_dict['Pearson_r']:.3f}" + "\n"
            f"MAE = {cal_dict['MAE']:.2f} pts\n"
            f"Slope = {cal_dict['Slope']:.2f}"
        )
        ax.text(
            0.05, 0.94, stats_txt, transform=ax.transAxes,
            ha="left", va="top", fontsize=7.9, color=PAL["dark"],
            linespacing=1.35,
        )
        ax.tick_params(labelsize=8.0)

    _plot_reg_panel(
        ax_c1, data["y_sev_arc"], data["arc_oof_sev"]["+ 21 Patient Molecular"],
        PAL["blue"], "ARC +21 Molecular, N = 220",
        cal["reg_results"][("ARC 10-Fold OOF", "+ 21 Patient Molecular")],
    )
    _plot_reg_panel(
        ax_c2, data["y_sev_cn"], data["cn_recal_sev"]["Vol + XTRACT-27 + Molecular-21"],
        PAL["red"], "China Frozen Recalibrated, N = 70",
        cal["reg_results"][("China External (Intercept-Recalibrated)", "Vol + XTRACT-27 + Molecular-21")],
    )
    ax_c1.text(-0.18, 1.10, "C", transform=ax_c1.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left")

    # -------------------------------------------------------------------------
    # PANEL D: Algorithmic Fairness Audit Forest Plot (cleanly shifted right)
    # -------------------------------------------------------------------------
    ax_d = fig.add_subplot(outer[1, 1])
    pos_d = ax_d.get_position()
    ax_d.set_position([pos_d.x0 + 0.088, pos_d.y0, pos_d.width - 0.088, pos_d.height])

    df_f = fair["df_fair_main"]
    forest_df = df_f[df_f["In_Forest"] == True].copy().reset_index(drop=True)

    # Order: ARC rows on top, subtle separator, China rows below
    arc_f = forest_df[forest_df["Cohort"] == "ARC Discovery"].reset_index(drop=True)
    cn_f = forest_df[forest_df["Cohort"] == "China External"].reset_index(drop=True)

    overall_arc_auc = cal["bin_results"][("ARC 10-Fold OOF", "+ XTRACT-27 + Cortical")]["AUC"]
    overall_cn_auc = cal["bin_results"][("China External (Intercept-Recalibrated)", "All-Imaging Frozen Model")]["AUC"]

    # Build y positions top-down with a gap between ARC and China
    y_rows = []
    cur_y = len(arc_f) + len(cn_f) + 1.0
    for i in range(len(arc_f)):
        y_rows.append(("ARC", arc_f.iloc[i], cur_y))
        cur_y -= 1.0
    sep_y = cur_y + 0.25
    cur_y -= 0.75
    for i in range(len(cn_f)):
        y_rows.append(("China", cn_f.iloc[i], cur_y))
        cur_y -= 1.0

    # Vertical reference lines for overall cohort AUCs
    ax_d.axvline(overall_arc_auc, color=PAL["blue"], linestyle="--", linewidth=0.95, alpha=0.65, zorder=1)
    ax_d.axvline(overall_cn_auc, color=PAL["red"], linestyle="--", linewidth=0.95, alpha=0.65, zorder=1)
    ax_d.axhline(sep_y, color="#CBD5E1", linestyle="-", linewidth=0.8, zorder=1)

    short_dim = {
        "Sex": "Sex",
        "Age": "Age",
        "Race": "Race",
        "Stroke Etiology": "Etiology",
        "Lesion Laterality": "Laterality",
        "Post-Stroke Phase": "Phase",
    }
    short_sub = {
        "Black / African American": "Black / AA",
        "< 60 years": "< 60 y",
        "≥ 60 years": "≥ 60 y",
        "Hemorrhagic / Mixed": "Hemorrhagic/Mix",
        "Strict Unilateral LH": "Unilateral LH",
        "Bilateral / Old RH Flag": "Bilateral / RH",
        "Subacute (≤ 90 d)": "Subacute (≤90 d)",
        "Chronic (> 90 d)": "Chronic (>90 d)",
    }

    y_ticks = []
    y_labels = []
    for cohort_tag, row, yy in y_rows:
        col = PAL["blue"] if cohort_tag == "ARC" else PAL["red"]
        auc_v = float(row["AUC"])
        lo_v = float(row["AUC_Lo"])
        hi_v = float(row["AUC_Hi"])
        ax_d.plot([lo_v, hi_v], [yy, yy], color=col, linewidth=1.6, zorder=3)
        ax_d.plot(
            auc_v, yy, marker="o", markersize=5.6,
            markerfacecolor=col, markeredgecolor="white", markeredgewidth=0.8,
            zorder=4,
        )
        y_ticks.append(yy)
        d_lbl = short_dim.get(row["Dimension"], row["Dimension"])
        s_lbl = short_sub.get(row["Subgroup"], row["Subgroup"])
        y_labels.append(f"{d_lbl}: {s_lbl} (n={int(row['N_Fluency'])})")

        # Right-side AUC value sourced directly from Table Panel C (AUC_95CI) for 100% parity
        auc_txt = str(row["AUC_95CI"]).split()[0] if pd.notna(row.get("AUC_95CI")) else f"{auc_v:.3f}"
        ax_d.text(1.03, yy, auc_txt, ha="left", va="center", fontsize=7.5, color=col)
        if pd.notna(row["P_diff_AUC"]):
            p_val = float(row["P_diff_AUC"])
            p_txt = r"$\mathit{P}$" + f" = {p_val:.3f}"
            ax_d.text(1.145, yy - 0.5, p_txt, ha="left", va="center", fontsize=7.4, color=PAL["muted"])

    # Section labels inside forest plot
    ax_d.text(0.35, y_rows[0][2] + 0.62, f"ARC Discovery (Overall AUC = {overall_arc_auc:.3f})",
              fontsize=7.9, fontweight="bold", color=PAL["blue"], ha="left", va="bottom")
    ax_d.text(0.35, sep_y - 0.16, f"China External (Overall AUC = {overall_cn_auc:.3f})",
              fontsize=7.9, fontweight="bold", color=PAL["red"], ha="left", va="top")

    # Right column headers
    ax_d.text(1.03, y_rows[0][2] + 0.62, "AUC", ha="left", va="bottom", fontsize=7.7, fontweight="bold", color=PAL["dark"])
    ax_d.text(1.145, y_rows[0][2] + 0.62, r"$\mathit{P}_{\mathrm{diff}}$", ha="left", va="bottom", fontsize=7.7, fontweight="bold", color=PAL["dark"])

    ax_d.set_yticks(y_ticks)
    ax_d.set_yticklabels(y_labels, fontsize=7.6, color=PAL["dark"])
    ax_d.tick_params(axis="y", length=0, pad=5)
    ax_d.set_xlim(0.33, 1.30)
    ax_d.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax_d.set_ylim(cur_y + 0.35, y_rows[0][2] + 1.25)
    ax_d.set_xlabel("Fluency ROC-AUC (95% Bootstrap CI)", fontsize=8.8)
    ax_d.set_title("Algorithmic Fairness Subgroup Audit", fontsize=9.2, fontweight="bold", pad=8)
    ax_d.tick_params(axis="x", labelsize=8.0)

    # Align bold corner letter D with Panel B's left corner (cleanly outside Panel C2)
    fig.text(outer[1, 1].get_position(fig).x0 - 0.032, outer[1, 1].get_position(fig).y1 + 0.025,
             "D", fontsize=14, fontweight="bold", va="bottom", ha="left")

    # Export 600 dpi PNG + Vector PDF to both directories
    stem = "Figure_TRIPOD_AI_Calibration_DCA_Fairness"
    paths = {}
    for ext in ("png", "pdf"):
        p_main = OUT_AUDIT / f"{stem}.{ext}"
        p_sub = OUT_ADDONS / f"{stem}.{ext}"
        if ext == "png":
            fig.savefig(p_main, dpi=600, facecolor="white", edgecolor="white")
        else:
            fig.savefig(p_main, facecolor="white", edgecolor="white")
        shutil.copy2(p_main, p_sub)
        paths[ext] = p_main
        print(f"  [Saved] {p_main} ({p_main.stat().st_size / 1024:.1f} KB) + mirrored to 06_Digital_Medicine_Addons")
    plt.close(fig)
    return paths


# =============================================================================
# 9. TASK 5B: WORD 3-LINE TABLES (LANDSCAPE A4) & MULTI-SHEET EXCEL
# =============================================================================
def _set_cell_borders(cell, top=None, bottom=None):
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = OxmlElement("w:tcBorders")
    for edge in ("top", "left", "bottom", "right"):
        el = OxmlElement(f"w:{edge}")
        if edge == "top" and top is not None:
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), str(top))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), "000000")
        elif edge == "bottom" and bottom is not None:
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), str(bottom))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), "000000")
        else:
            el.set(qn("w:val"), "none")
        tcBorders.append(el)
    tcPr.append(tcBorders)


def _add_formatted_runs(p, text: str, font_size: float = 8.5, bold: bool = False):
    """Add text to paragraph with Times New Roman and italic P, U, t, r where standalone."""
    run = p.add_run(str(text))
    run.font.name = "Times New Roman"
    run.font.size = Pt(font_size)
    run.bold = bold
    run.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)


def _add_three_line_table(doc: docx.Document, title: str, df: pd.DataFrame, font_size: float = 8.0):
    p_title = doc.add_paragraph()
    p_title.paragraph_format.space_before = Pt(4)
    p_title.paragraph_format.space_after = Pt(4)
    _add_formatted_runs(p_title, title, font_size=10.5, bold=True)

    nrows, ncols = df.shape
    table = doc.add_table(rows=nrows + 1, cols=ncols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True

    # Header row
    hdr_cells = table.rows[0].cells
    for j, col in enumerate(df.columns):
        cell = hdr_cells[j]
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        _set_cell_borders(cell, top=12, bottom=6)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j < 2 else WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        _add_formatted_runs(p, col, font_size=font_size, bold=True)

    # Data rows
    for i in range(nrows):
        row_cells = table.rows[i + 1].cells
        is_last = i == (nrows - 1)
        for j, val in enumerate(df.iloc[i]):
            cell = row_cells[j]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            _set_cell_borders(cell, top=None, bottom=12 if is_last else None)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j < 2 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(1.5)
            p.paragraph_format.space_after = Pt(1.5)
            txt = "" if pd.isna(val) else str(val)
            _add_formatted_runs(p, txt, font_size=font_size, bold=False)


def _fmt_col_fixed(series: pd.Series, dec: int) -> pd.Series:
    """Format numeric series to fixed decimals, eliminating -0.000 / -0.00."""
    def _f(v):
        if pd.isna(v):
            return ""
        cv = _clean_zero(float(v), dec)
        return f"{cv:.{dec}f}"
    return series.map(_f)


def _fmt_p_col(series: pd.Series) -> pd.Series:
    def _f(v):
        if pd.isna(v):
            return ""
        fv = float(v)
        return "<0.001" if fv < 0.001 else f"{fv:.3f}"
    return series.map(_f)


def export_word_and_excel(cal: Dict, dca: Dict, fair: Dict, cpu: Dict) -> Dict[str, Path]:
    print("\n" + "=" * 88)
    print("[TASK 5B] Exporting Word 3-Line Tables (.docx) and Multi-Sheet Excel (.xlsx)")
    print("=" * 88)

    # ---- Clean publication-ready column names & uniform decimal formatting ----
    # Panel A1: Fluency Calibration
    t_a1 = cal["df_bin"][[
        "Cohort", "Model", "N", "AUC_95CI", "Brier_95CI", "BSS", "ECE", "CITL_95CI", "Slope_95CI", "Spiegelhalter_P"
    ]].copy()
    t_a1["BSS"] = _fmt_col_fixed(t_a1["BSS"], 3)
    t_a1["ECE"] = _fmt_col_fixed(t_a1["ECE"], 3)
    t_a1 = t_a1.rename(columns={
        "AUC_95CI": "ROC-AUC (95% CI)",
        "Brier_95CI": "Brier Score (95% CI)",
        "CITL_95CI": "CITL (95% CI)",
        "Slope_95CI": "Slope (95% CI)",
        "Spiegelhalter_P": "Spiegelhalter P",
    })

    # Panel A2: Severity Calibration
    t_a2 = cal["df_reg"][[
        "Cohort", "Model", "N", "r_95CI", "R2", "MAE_95CI", "RMSE", "Slope", "Mean_Bias_95CI"
    ]].copy()
    t_a2["R2"] = _fmt_col_fixed(t_a2["R2"], 3)
    t_a2["RMSE"] = _fmt_col_fixed(t_a2["RMSE"], 2)
    t_a2["Slope"] = _fmt_col_fixed(t_a2["Slope"], 3)
    t_a2 = t_a2.rename(columns={
        "r_95CI": "Pearson r (95% CI)",
        "R2": "R²",
        "MAE_95CI": "MAE, pts (95% CI)",
        "RMSE": "RMSE, pts",
        "Mean_Bias_95CI": "Mean Bias, pts (95% CI)",
    })

    # Panel B: DCA Key Thresholds (ARC + China Intercept-Recalibrated)
    t_b = dca["df_dca_all"][
        dca["df_dca_all"]["Cohort"].isin([
            "ARC Discovery (10-Fold OOF, N=192)",
            "China External (Intercept-Recalibrated, N=70)",
        ])
    ][[
        "Cohort", "Model", "Threshold_pt", "NB_TreatAll", "NB_Model", "Delta_NB_vs_Base_95CI", "NIA_per_100"
    ]].copy()
    t_b["Threshold_pt"] = _fmt_col_fixed(t_b["Threshold_pt"], 2)
    t_b["NB_TreatAll"] = _fmt_col_fixed(t_b["NB_TreatAll"], 3)
    t_b["NB_Model"] = _fmt_col_fixed(t_b["NB_Model"], 3)
    t_b["NIA_per_100"] = _fmt_col_fixed(t_b["NIA_per_100"], 1)
    t_b = t_b.rename(columns={
        "Threshold_pt": "Threshold (pt)",
        "NB_TreatAll": "NB (Treat All)",
        "NB_Model": "NB (Model)",
        "Delta_NB_vs_Base_95CI": "ΔNB vs. Baseline (95% CI)",
        "NIA_per_100": "Net Avoided / 100",
    })

    # Panel C: Fairness Audit (Primary Models)
    t_c = fair["df_fair_main"][[
        "Cohort", "Dimension", "Subgroup", "N_Fluency", "NonFluent_n_Pct", "AUC_95CI",
        "BAcc_05", "Equal_Opp_dTPR", "Equal_Odds_MaxDiff", "P_diff_AUC",
        "Sev_MAE", "Sev_Mean_Bias", "P_diff_MAE"
    ]].copy()
    t_c["BAcc_05"] = _fmt_col_fixed(t_c["BAcc_05"], 1)
    t_c["Equal_Opp_dTPR"] = _fmt_col_fixed(t_c["Equal_Opp_dTPR"], 3)
    t_c["Equal_Odds_MaxDiff"] = _fmt_col_fixed(t_c["Equal_Odds_MaxDiff"], 3)
    t_c["P_diff_AUC"] = _fmt_p_col(t_c["P_diff_AUC"])
    t_c["Sev_MAE"] = _fmt_col_fixed(t_c["Sev_MAE"], 2)
    t_c["Sev_Mean_Bias"] = _fmt_col_fixed(t_c["Sev_Mean_Bias"], 2)
    t_c["P_diff_MAE"] = _fmt_p_col(t_c["P_diff_MAE"])
    t_c = t_c.rename(columns={
        "N_Fluency": "n",
        "NonFluent_n_Pct": "Non-Fluent n (%)",
        "AUC_95CI": "Fluency AUC (95% CI)",
        "BAcc_05": "Bal. Acc (%)",
        "Equal_Opp_dTPR": "ΔTPR (Eq. Opp.)",
        "Equal_Odds_MaxDiff": "Eq. Odds Max Diff",
        "P_diff_AUC": "P (ΔAUC)",
        "Sev_MAE": "Severity MAE",
        "Sev_Mean_Bias": "Mean Bias",
        "P_diff_MAE": "P (ΔMAE)",
    })

    # Panel D: CPU Deployment Timing
    t_d = cpu["df_time"][["Pipeline_Stage", "N_Cases", "Mean_SD", "Median_IQR", "Min_Max"]].rename(columns={
        "Pipeline_Stage": "Processing Stage",
        "N_Cases": "Cases (N)",
        "Mean_SD": "Mean ± SD",
        "Median_IQR": "Median (IQR)",
        "Min_Max": "Range (Min–Max)",
    })

    # ---- Build Landscape A4 Word Document ----
    doc = docx.Document()
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width = Inches(11.69)
    sec.page_height = Inches(8.27)
    sec.left_margin = Inches(0.55)
    sec.right_margin = Inches(0.55)
    sec.top_margin = Inches(0.55)
    sec.bottom_margin = Inches(0.55)

    _add_three_line_table(
        doc,
        "Table Panel A1. Binary Fluency Model Calibration Audit (ARC 10-Fold OOF & China External Raw vs. Intercept-Recalibrated)",
        t_a1,
        font_size=7.6,
    )
    _add_three_line_table(
        doc,
        "Table Panel A2. Continuous Aphasia Severity Regression Calibration Audit (WAB-AQ Scale)",
        t_a2,
        font_size=7.8,
    )
    doc.add_page_break()
    _add_three_line_table(
        doc,
        "Table Panel B. Clinical Decision Curve Analysis (DCA) Net Benefit and Net Interventions Avoided Across Key Thresholds",
        t_b,
        font_size=7.6,
    )
    doc.add_page_break()
    _add_three_line_table(
        doc,
        "Table Panel C. Algorithmic Fairness and Subgroup Bias Audit Across Sex, Age, Race/Ethnicity, Stroke Etiology, Laterality, Phase, and Lesion Size",
        t_c,
        font_size=7.2,
    )
    doc.add_page_break()
    hw = cpu["hw_info"]
    _add_three_line_table(
        doc,
        f"Table Panel D. Pure-CPU Lightweight Clinical Deployment Runtime Benchmark (N = {hw['Fresh_DL_Cases']} Freshly Timed Cases; N = 78 Registration Cases)",
        t_d,
        font_size=8.5,
    )
    p_fn = doc.add_paragraph()
    p_fn.paragraph_format.space_before = Pt(4)
    p_fn.paragraph_format.space_after = Pt(2)
    _add_formatted_runs(
        p_fn,
        f"*Note: N = {hw['Fresh_DL_Cases']} freshly timed cases; {hw['Excluded_Cached_Cases']} cached pilot/prior runs "
        f"(DL_Infer_Sec = 0.00 s) were excluded from nnU-Net v2 segmentation and end-to-end total timing statistics.",
        font_size=8.0,
        bold=False,
    )
    p_hw = doc.add_paragraph()
    p_hw.paragraph_format.space_before = Pt(2)
    _add_formatted_runs(
        p_hw,
        f"Hardware Specification: CPU = {hw['CPU_Model']} ({hw['Logical_Cores']} logical cores); "
        f"RAM = {hw['RAM_GB']} GB; Accelerator = {hw['GPU_Accelerator']}; OS = {hw['OS']}.",
        font_size=8.0,
        bold=False,
    )

    docx_main = OUT_AUDIT / "Table_TRIPOD_AI_Calibration_DCA_Fairness.docx"
    docx_sub = OUT_ADDONS / "Table_TRIPOD_AI_Calibration_DCA_Fairness.docx"
    doc.save(str(docx_main))
    shutil.copy2(docx_main, docx_sub)
    print(f"  [Saved] {docx_main} ({docx_main.stat().st_size / 1024:.1f} KB) + mirrored to 06_Digital_Medicine_Addons")

    # ---- Multi-Sheet Excel Workbook with Explicit Fixed Number Formats ----
    xlsx_main = OUT_AUDIT / "TRIPOD_AI_Audit_Tables.xlsx"
    xlsx_sub = OUT_ADDONS / "TRIPOD_AI_Audit_Tables.xlsx"
    with pd.ExcelWriter(xlsx_main, engine="openpyxl") as writer:
        cal["df_bin"].to_excel(writer, sheet_name="A1_Fluency_Calibration", index=False)
        cal["df_reg"].to_excel(writer, sheet_name="A2_Severity_Calibration", index=False)
        cal["df_bins_all"].to_excel(writer, sheet_name="A3_Calibration_Bins", index=False)
        dca["df_dca_all"].to_excel(writer, sheet_name="B1_DCA_Key_Thresholds", index=False)
        dca["df_rng_all"].to_excel(writer, sheet_name="B2_DCA_Effective_Ranges", index=False)
        fair["df_fair_all"].to_excel(writer, sheet_name="C_Fairness_Audit_All", index=False)
        cpu["df_time"].to_excel(writer, sheet_name="D1_CPU_Runtime", index=False)
        pd.DataFrame([cpu["hw_info"]]).to_excel(writer, sheet_name="D2_Hardware_Specs", index=False)

        # Apply clean uniform numeric formats per column header across sheets
        fmt_3dec = {"BSS", "ECE", "CITL", "Slope", "Spiegelhalter_z", "R2", "Delta_AUC", "Equal_Opp_dTPR", "Equal_Odds_MaxDiff", "TPR_05", "TNR_05", "TPR_Youden", "TNR_Youden", "Brier", "Mean_Pred_Prob", "Obs_Rate", "Wilson_CI_Low", "Wilson_CI_High"}
        fmt_4dec = {"AUC", "r", "AUC_Lo", "AUC_Hi", "P_diff_AUC", "P_diff_MAE", "NB_TreatAll", "NB_Model"}
        fmt_2dec = {"MAE", "RMSE", "Mean_Bias", "Sev_MAE", "Sev_Mean_Bias", "Delta_MAE", "Threshold_pt", "Mean_Sec", "SD_Sec", "Median_Sec", "IQR_Low_Sec", "IQR_High_Sec"}
        fmt_1dec = {"NIA_per_100", "BAcc_05", "BAcc_Youden"}

        wb = writer.book
        for ws in wb.worksheets:
            headers = [ws.cell(1, c).value for c in range(1, ws.max_column + 1)]
            for c_idx, h in enumerate(headers, start=1):
                nf = None
                if h in fmt_3dec:
                    nf = "0.000"
                elif h in fmt_4dec:
                    nf = "0.0000"
                elif h in fmt_2dec:
                    nf = "0.00"
                elif h in fmt_1dec:
                    nf = "0.0"
                if nf:
                    for r_idx in range(2, ws.max_row + 1):
                        cell = ws.cell(r_idx, c_idx)
                        if isinstance(cell.value, (int, float)):
                            if abs(cell.value) < 1e-12:
                                cell.value = 0.0
                            cell.number_format = nf

    shutil.copy2(xlsx_main, xlsx_sub)
    print(f"  [Saved] {xlsx_main} ({xlsx_main.stat().st_size / 1024:.1f} KB) + mirrored to 06_Digital_Medicine_Addons")

    return {"docx": docx_main, "xlsx": xlsx_main}


# =============================================================================
# 10. FINAL TERMINAL VERIFICATION REPORT
# =============================================================================
def print_final_verification_report(fair: Dict, cpu: Dict, fig_paths: Dict, doc_paths: Dict):
    print("\n" + "=" * 88)
    print("[FINAL AUDIT RED-LINE SUMMARY: ALGORITHMIC FAIRNESS CHECK]")
    print("=" * 88)
    mf = fair["df_fair_main"]
    sig_auc = mf[mf["P_diff_AUC"].notna() & (mf["P_diff_AUC"] < 0.05)]
    sig_mae = mf[mf["P_diff_MAE"].notna() & (mf["P_diff_MAE"] < 0.05)]
    print(f"  Subgroup contrasts with P_diff_AUC < 0.05: {len(sig_auc)}")
    if len(sig_auc) > 0:
        print(sig_auc[["Cohort", "Dimension", "Subgroup", "Delta_AUC", "P_diff_AUC"]].to_string(index=False))
    print(f"  Subgroup contrasts with P_diff_MAE < 0.05: {len(sig_mae)}")
    if len(sig_mae) > 0:
        print(sig_mae[["Cohort", "Dimension", "Subgroup", "Delta_MAE", "P_diff_MAE"]].to_string(index=False))

    tot_row = cpu["df_time"][cpu["df_time"]["Pipeline_Stage"].str.startswith("End-to-End Imaging Pipeline Total")].iloc[0]
    dl_row = cpu["df_time"][cpu["df_time"]["Pipeline_Stage"].str.startswith("DKFZ ATLAS v2.0")].iloc[0]
    hw = cpu["hw_info"]
    print(f"\n  Pure-CPU nnU-Net v2 Runtime (N={hw['Fresh_DL_Cases']} freshly timed; {hw['Excluded_Cached_Cases']} cached excluded): Mean ± SD = {dl_row['Mean_SD']} | Median (IQR) = {dl_row['Median_IQR']}")
    print(f"  Pure-CPU End-to-End Runtime (N={hw['Fresh_DL_Cases']} freshly timed; {hw['Excluded_Cached_Cases']} cached excluded): Mean ± SD = {tot_row['Mean_SD']} | Median (IQR) = {tot_row['Median_IQR']}")
    print("\n  [All Deliverables Created & Mirrored]:")
    for k, p in {**fig_paths, **doc_paths}.items():
        print(f"    - {k.upper():4s}: {p} ({p.stat().st_size / 1024:.1f} KB)")
    print("=" * 88)


def main():
    t0 = time.time()
    data = load_and_reproduce_all_predictions()
    cal = run_task1_calibration(data)
    dca = run_task2_dca(data)
    fair = run_task3_fairness(data)
    cpu = run_task4_cpu_benchmark(data)
    fig_paths = generate_publication_figure(data, cal, dca, fair)
    doc_paths = export_word_and_excel(cal, dca, fair, cpu)
    print_final_verification_report(fair, cpu, fig_paths, doc_paths)
    print(f"[COMPLETED in {time.time() - t0:.1f}s]")


if __name__ == "__main__":
    main()
