"""
36_clean_and_run_chinese_external_validation.py
-----------------------------------------------
Task 1: Intracranial brain-parenchyma mask cleaning on ARC (91,109,91) MNI152 2mm grid
        (strictly removes orbital/sinus extracranial noise & <0.16 mL isolated specks; no nnU-Net rerun).
Task 2: Extract 100% ARC-homologous multiscale features (XTRACT-27, 21 Patient Molecular
        Biomarkers, 6 Pharmacotherapy Axes, Schaefer-200 cortical load, Margulies G1 load).
Task 3: Zero-shot external transfer & 6-dimensional replication across 4 cohorts
        (Primary, Sens1_PureIschemic, Sens2_UnilateralOnly, Sens3_WithPostRescued):
          1) Zero-shot Severity prediction (frozen ARC RidgeCV)
          2) Zero-shot Fluency classification (frozen ARC LogisticRegressionCV)
          3) Cross-cohort effect-map consistency (XTRACT-27 & 21 Molecular)
          4) Anterior Non-Fluent vs. Posterior Fluent Pharmacotherapy Double Dissociation (Fig 6)
          5) Volume-calibrated in-vivo rs-fMRI DMN Hub Validation (Fig 3C)
          6) Longitudinal rehabilitation prognosis (Delta_AQ & Proportional Recovery Ratio)
"""

from __future__ import annotations
import os

import json
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from nilearn import datasets, image
from scipy import ndimage
from scipy.stats import pearsonr, spearmanr, t as student_t
from sklearn.linear_model import LogisticRegressionCV, RidgeCV
from sklearn.metrics import balanced_accuracy_score, r2_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(os.environ.get("PSA_PROJECT_DIR", "."))
OUT_EXT = ROOT / "outputs" / "chinese_ext"
BATCH_DIR = OUT_EXT / "batch79_dl_seg"
CLEAN_MASK_DIR = OUT_EXT / "masks_mni2mm_clean"

SCHAEFER_2MM_PATH = ROOT / "ref_data" / "atlas" / "schaefer_2018" / "Schaefer2018_200Parcels_7Networks_order_FSLMNI152_2mm.nii.gz"
SCHAEFER_INFO_CSV = ROOT / "ref_data" / "atlas" / "schaefer200_info.csv"
XTRACT_2MM_PATH = ROOT / "ref_data" / "tracts_xtract" / "xtract_prob_2mm_schaefergrid.nii.gz"
XTRACT_LABELS_CSV = ROOT / "ref_data" / "tracts_xtract" / "xtract_labels.csv"
ENIGMA_FC_PATH = ROOT / "ref_data" / "connectome" / "enigma_hcp_fc_schaefer200.npy"
HANSEN_CSV = ROOT / "outputs" / "upgrade_v2" / "hansen19_receptors_schaefer200_aligned.csv"
AHBA_LH_CSV = ROOT / "outputs" / "ahba_schaefer200_LH100.csv"
CELLTYPE_CSV = ROOT / "ref_data" / "gene_sets" / "celltypes_7class_AHBA15633.csv"

ARC_COHORT_CSV = ROOT / "outputs" / "lsm" / "arc_qc_cohort.csv"
ARC_XTRACT42_CSV = ROOT / "outputs" / "upgrade_v2" / "arc_xtract42_tract_load.csv"
ARC_XTRACT27_RES_CSV = ROOT / "outputs" / "upgrade_v2" / "rlsm_xtract_lh27_reconciled.csv"
ARC_LESION200_CSV = ROOT / "outputs" / "upgrade_v2" / "arc_schaefer200_lesion_load.csv"
ARC_RLSM_LH100_CSV = ROOT / "outputs" / "lsm" / "rlsm_lh100_results.csv"
ARC_MOL_CSV = ROOT / "outputs" / "expansion_v3" / "patient_level_molecular_biomarkers.csv"
ARC_MOL_ASSOC_CSV = ROOT / "outputs" / "expansion_v3" / "patient_level_molecular_associations.csv"
ARC_PHARMA_CSV = ROOT / "outputs" / "expansion_v3" / "patient_pharmacotherapy_target_scores.csv"
ARC_FC_HUBS_CSV = ROOT / "outputs" / "upgrade_v2" / "fc_lnm_nf_fulladj_200parcels.csv"

CN_CLIN_CSV = OUT_EXT / "chinese_ext_79_clinical.csv"
CN_BATCH_SUM_CSV = BATCH_DIR / "batch79_dl_seg_summary.csv"
CN_FC_NPZ = OUT_EXT / "schaefer200_fc_all.npz"

OUT_CLEAN_QC_CSV = OUT_EXT / "chinese_ext_79_clean_qc.csv"
OUT_FEATURES_CSV = OUT_EXT / "chinese_ext_multiscale_features.csv"
OUT_JSON = OUT_EXT / "external_validation_results.json"
OUT_XLSX = OUT_EXT / "external_validation_summary_tables.xlsx"

POST_RESCUED_KEYS = ["Sub_016_cn", "Sub_033_cn", "Sub_057_wy"]

DRUG_CLASSES = {
    "Cholinergic (Donepezil/Galantamine)": ["Pat_FC_VAChT", "Pat_FC_A4B2", "Pat_FC_M1"],
    "Serotonergic (Fluoxetine/Escitalopram)": ["Pat_FC_5HTT", "Pat_FC_5HT2a", "Pat_FC_5HT1b"],
    "Noradrenergic (Atomoxetine/Amphetamine)": ["Pat_FC_NET"],
    "Dopaminergic (Bromocriptine/Levodopa)": ["Pat_FC_D1", "Pat_FC_D2", "Pat_FC_DAT"],
    "Glutamatergic (Memantine)": ["Pat_FC_NMDA", "Pat_FC_mGluR5"],
    "Neuro-Immune/Vascular Axis": ["Pat_Lesion_Microglia", "Pat_Lesion_Endothelial"],
}

NONFLUENT_TYPES = {"Broca", "Global", "TCM", "MTCA"}
FLUENT_TYPES = {"Wernicke", "Conduction", "Anomic"}


# ---------------------------------------------------------------------------
# Math / Statistics Helpers
# ---------------------------------------------------------------------------
def zscore_1d(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    sd = np.std(a)
    if sd < 1e-12:
        return np.zeros_like(a)
    return (a - np.mean(a)) / sd


def zscore_cols(M: np.ndarray) -> np.ndarray:
    M = np.asarray(M, dtype=np.float64)
    mu = np.mean(M, axis=0, keepdims=True)
    sd = np.std(M, axis=0, keepdims=True)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (M - mu) / sd


def partial_ols_one(x: np.ndarray, y: np.ndarray, C: np.ndarray) -> tuple[float, float, float]:
    """Return (partial_r, t_stat, two_sided_p) for x vs y controlling for covariates C."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    valid = np.isfinite(x) & np.isfinite(y) & np.all(np.isfinite(C), axis=1)
    x, y, C = x[valid], y[valid], C[valid]
    n = len(x)
    X_cov = np.column_stack([np.ones(n), C])
    df = n - X_cov.shape[1] - 1
    if df <= 2 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return np.nan, np.nan, np.nan
    bx, _, _, _ = np.linalg.lstsq(X_cov, x, rcond=None)
    by, _, _, _ = np.linalg.lstsq(X_cov, y, rcond=None)
    xr = x - X_cov @ bx
    yr = y - X_cov @ by
    denom = np.sqrt(np.sum(xr ** 2) * np.sum(yr ** 2))
    if denom < 1e-12:
        return 0.0, 0.0, 1.0
    r = float(np.clip(np.sum(xr * yr) / denom, -0.999999, 0.999999))
    t_val = r * np.sqrt(df / max(1.0 - r ** 2, 1e-12))
    p_val = float(2.0 * student_t.sf(abs(t_val), df))
    return r, float(t_val), p_val


def group_adj_cohend(y_val: np.ndarray, grp_bin: np.ndarray, C: np.ndarray) -> tuple[float, float, float]:
    """Covariate-adjusted Cohen's d, t, p for binary group (1 vs 0) on continuous y_val."""
    r, t_val, p_val = partial_ols_one(grp_bin, y_val, C)
    if not np.isfinite(t_val):
        return np.nan, np.nan, np.nan
    valid = np.isfinite(y_val) & np.isfinite(grp_bin) & np.all(np.isfinite(C), axis=1)
    n1 = int((grp_bin[valid] == 1).sum())
    n0 = int((grp_bin[valid] == 0).sum())
    if n1 < 2 or n0 < 2:
        return np.nan, np.nan, np.nan
    d_adj = float(t_val * np.sqrt((n1 + n0) / (n1 * n0)))
    return d_adj, t_val, p_val


def perm_test_corr(y_true: np.ndarray, y_pred: np.ndarray, n_perm: int = 5000, seed: int = 42) -> tuple[float, float, float]:
    """Two-sided permutation test for Pearson r (returns r, rho, p_perm)."""
    r_obs, _ = pearsonr(y_true, y_pred)
    rho_obs, _ = spearmanr(y_true, y_pred)
    rng = np.random.default_rng(seed)
    yc = y_true - np.mean(y_true)
    pc = y_pred - np.mean(y_pred)
    denom = max(float(np.linalg.norm(yc) * np.linalg.norm(pc)), 1e-12)
    cnt = 0
    for _ in range(n_perm):
        yp = rng.permutation(yc)
        r_p = float(np.dot(yp, pc) / denom)
        if abs(r_p) >= abs(r_obs):
            cnt += 1
    p_perm = (cnt + 1.0) / (n_perm + 1.0)
    return float(r_obs), float(rho_obs), float(p_perm)


def perm_test_auc(y_true: np.ndarray, y_score: np.ndarray, n_perm: int = 5000, seed: int = 42) -> tuple[float, float]:
    """Two-sided permutation test around 0.5 for ROC-AUC."""
    auc_obs = float(roc_auc_score(y_true, y_score))
    rng = np.random.default_rng(seed)
    cnt = 0
    dev_obs = abs(auc_obs - 0.5)
    for _ in range(n_perm):
        yp = rng.permutation(y_true)
        auc_p = float(roc_auc_score(yp, y_score))
        if abs(auc_p - 0.5) >= dev_obs:
            cnt += 1
    p_perm = (cnt + 1.0) / (n_perm + 1.0)
    return auc_obs, float(p_perm)


# ---------------------------------------------------------------------------
# Task 1: Strict Intracranial Brain Mask Cleaning (ARC 91x109x91 2mm grid)
# ---------------------------------------------------------------------------
def build_strict_intracranial_mask(ref_img: nib.Nifti1Image) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build strict MNI152 2mm intracranial parenchyma mask excluding orbits/eyeballs/sinuses."""
    bm_mni = datasets.load_mni152_brain_mask(resolution=2)
    gm_mni = datasets.load_mni152_gm_template(resolution=2)
    wm_mni = datasets.load_mni152_wm_template(resolution=2)

    bm_res = image.resample_to_img(bm_mni, ref_img, interpolation="nearest").get_fdata() > 0.5
    gm_res = image.resample_to_img(gm_mni, ref_img, interpolation="continuous").get_fdata()
    wm_res = image.resample_to_img(wm_mni, ref_img, interpolation="continuous").get_fdata()

    aff = ref_img.affine
    sh = ref_img.shape
    ix, iy, iz = np.meshgrid(np.arange(sh[0]), np.arange(sh[1]), np.arange(sh[2]), indexing="ij")
    x_mm = aff[0, 0] * ix + aff[0, 3]
    y_mm = aff[1, 1] * iy + aff[1, 3]
    z_mm = aff[2, 2] * iz + aff[2, 3]

    # Strict exclusion of z <= 0 orbital/eyeball/ethmoid/maxillary sinus zone where GM+WM tissue prior is absent
    orbit_sinus = (z_mm <= 0.0) & (y_mm > 22.0) & ((gm_res + wm_res) < 0.15)
    # Also exclude low extracranial nasal/pharyngeal voxels below temporal pole
    low_face = (z_mm < -24.0) & (y_mm > 0.0) & ((gm_res + wm_res) < 0.20)
    icv_mask = bm_res & (~orbit_sinus) & (~low_face)
    return icv_mask, x_mm, y_mm, z_mm


def clean_binary_mask(raw_bin: np.ndarray, icv_mask: np.ndarray, min_vox: int = 20) -> np.ndarray:
    """Intersect with intracranial mask and drop isolated specks < min_vox (20 vox = 0.16 mL)."""
    m = (raw_bin > 0.5) & icv_mask
    if not m.any():
        return np.zeros_like(m, dtype=np.uint8)
    lbl, nc = ndimage.label(m, structure=ndimage.generate_binary_structure(3, 3))
    out = np.zeros_like(m, dtype=np.uint8)
    for c in range(1, nc + 1):
        comp = (lbl == c)
        if int(comp.sum()) >= min_vox:
            out[comp] = 1
    return out


def run_task1_clean_masks(ref_img: nib.Nifti1Image) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, np.ndarray]]:
    print("=" * 86)
    print("[TASK 1] Intracranial Brain Mask Cleaning (ARC 91x109x91 MNI152 2mm, min_cluster=20 vox / 0.16 mL)")
    print("=" * 86)
    t0 = time.time()
    CLEAN_MASK_DIR.mkdir(parents=True, exist_ok=True)

    icv_mask, x_mm, y_mm, z_mm = build_strict_intracranial_mask(ref_img)
    lh_bool = x_mm < 0.0
    rh_bool = x_mm > 0.0
    print(f"  Strict intracranial mask voxels: {int(icv_mask.sum())} (LH={int((icv_mask & lh_bool).sum())}, RH={int((icv_mask & rh_bool).sum())})")

    df_clin = pd.read_csv(CN_CLIN_CSV).sort_values("Order").reset_index(drop=True)
    df_raw = pd.read_csv(CN_BATCH_SUM_CSV).sort_values("Order").reset_index(drop=True)
    df_m = df_clin.merge(
        df_raw[["subject_key", "Full_Vol_MNI2mm_mL", "LH_Vol_MNI2mm_mL", "RH_Vol_MNI2mm_mL", "QC_Tier", "Post_LH_Vol_mL", "Fogging_Rescued"]],
        on="subject_key",
        how="left",
    )

    clean_rows = []
    clean_lh_masks: dict[str, np.ndarray] = {}
    clean_post_lh_masks: dict[str, np.ndarray] = {}

    for _, row in df_m.iterrows():
        order = int(row["Order"])
        order_str = f"{order:02d}"
        sk = str(row["subject_key"])
        stem = f"{order_str}_{sk}"
        raw_p = BATCH_DIR / "masks_mni2mm_syn" / f"{stem}_mask_MNI2mm_full.nii.gz"

        if not raw_p.exists() or str(row["QC_Tier"]) == "Corrupt_Pre_T1":
            clean_lh_masks[sk] = np.zeros(ref_img.shape, dtype=np.uint8)
            clean_rows.append({
                "Order": order,
                "subject_key": sk,
                "Stroke_Type": row["Stroke_Type"],
                "Days_Post_Stroke": int(row["Days_Post_Stroke"]),
                "WAB_Subtype": row["WAB_Subtype"],
                "AQ_pre": float(row["AQ_pre"]),
                "AQ_post": float(row["AQ_post"]),
                "Delta_AQ": float(row["Delta_AQ"]),
                "Raw_LH_Vol_mL": np.nan,
                "Raw_RH_Vol_mL": np.nan,
                "Raw_QC_Tier": row["QC_Tier"],
                "Full_Vol_Clean_mL": np.nan,
                "LH_Vol_Clean_mL": np.nan,
                "RH_Vol_Clean_mL": np.nan,
                "LH_Fraction_Clean": np.nan,
                "Centroid_X_Clean": np.nan,
                "Centroid_Y_Clean": np.nan,
                "Centroid_Z_Clean": np.nan,
                "QC_Tier_Clean": "Corrupt_Pre_T1",
                "Post_LH_Vol_Clean_mL": np.nan,
                "Post_Rescued_Clean": False,
            })
            continue

        raw_arr = nib.load(str(raw_p)).get_fdata()
        c_full = clean_binary_mask(raw_arr, icv_mask, min_vox=20)
        c_lh = (c_full & lh_bool.astype(np.uint8)).astype(np.uint8)
        c_rh = (c_full & rh_bool.astype(np.uint8)).astype(np.uint8)

        nib.save(nib.Nifti1Image(c_full, ref_img.affine, ref_img.header), str(CLEAN_MASK_DIR / f"{stem}_clean_full.nii.gz"))
        nib.save(nib.Nifti1Image(c_lh, ref_img.affine, ref_img.header), str(CLEAN_MASK_DIR / f"{stem}_clean_LH.nii.gz"))
        clean_lh_masks[sk] = c_lh

        full_ml = float(c_full.sum()) * 0.008
        lh_ml = float(c_lh.sum()) * 0.008
        rh_ml = float(c_rh.sum()) * 0.008
        lh_frac = (lh_ml / full_ml) if full_ml > 0 else 0.0

        cmask = c_lh > 0 if c_lh.any() else (c_full > 0)
        cx = float(x_mm[cmask].mean()) if cmask.any() else np.nan
        cy = float(y_mm[cmask].mean()) if cmask.any() else np.nan
        cz = float(z_mm[cmask].mean()) if cmask.any() else np.nan

        if lh_ml >= 1.0 and rh_ml < 1.0:
            tier_c = "Pass_Unilateral_LH"
        elif lh_ml >= 1.0 and rh_ml >= 1.0:
            tier_c = "Pass_Bilateral_Flag"
        else:
            tier_c = "Flag_Small_or_Fogging"

        # Clean the 3 _post fogging-rescued masks
        post_lh_clean = np.nan
        post_rescued_clean = False
        if sk in POST_RESCUED_KEYS:
            post_p = BATCH_DIR / "post_fogging_rescue" / f"{stem}_post_mask_MNI2mm_full.nii.gz"
            if post_p.exists():
                p_arr = nib.load(str(post_p)).get_fdata()
                pc_full = clean_binary_mask(p_arr, icv_mask, min_vox=20)
                pc_lh = (pc_full & lh_bool.astype(np.uint8)).astype(np.uint8)
                nib.save(nib.Nifti1Image(pc_full, ref_img.affine, ref_img.header), str(CLEAN_MASK_DIR / f"{stem}_post_clean_full.nii.gz"))
                nib.save(nib.Nifti1Image(pc_lh, ref_img.affine, ref_img.header), str(CLEAN_MASK_DIR / f"{stem}_post_clean_LH.nii.gz"))
                clean_post_lh_masks[sk] = pc_lh
                post_lh_clean = round(float(pc_lh.sum()) * 0.008, 2)
                post_rescued_clean = bool(post_lh_clean >= 1.0)

        clean_rows.append({
            "Order": order,
            "subject_key": sk,
            "Stroke_Type": row["Stroke_Type"],
            "Days_Post_Stroke": int(row["Days_Post_Stroke"]),
            "WAB_Subtype": row["WAB_Subtype"],
            "AQ_pre": float(row["AQ_pre"]),
            "AQ_post": float(row["AQ_post"]),
            "Delta_AQ": float(row["Delta_AQ"]),
            "Raw_LH_Vol_mL": round(float(row["LH_Vol_MNI2mm_mL"]), 2),
            "Raw_RH_Vol_mL": round(float(row["RH_Vol_MNI2mm_mL"]), 2),
            "Raw_QC_Tier": row["QC_Tier"],
            "Full_Vol_Clean_mL": round(full_ml, 2),
            "LH_Vol_Clean_mL": round(lh_ml, 2),
            "RH_Vol_Clean_mL": round(rh_ml, 2),
            "LH_Fraction_Clean": round(lh_frac, 4),
            "Centroid_X_Clean": round(cx, 1) if np.isfinite(cx) else np.nan,
            "Centroid_Y_Clean": round(cy, 1) if np.isfinite(cy) else np.nan,
            "Centroid_Z_Clean": round(cz, 1) if np.isfinite(cz) else np.nan,
            "QC_Tier_Clean": tier_c,
            "Post_LH_Vol_Clean_mL": post_lh_clean,
            "Post_Rescued_Clean": post_rescued_clean,
        })

    df_clean = pd.DataFrame(clean_rows)
    df_clean.to_csv(OUT_CLEAN_QC_CSV, index=False, encoding="utf-8-sig")

    print(f"  Cleaned 78 baseline + {len(clean_post_lh_masks)} post-rescued masks in {time.time() - t0:.2f}s")
    print(f"  Raw   QC_Tier counts : {df_clean['Raw_QC_Tier'].value_counts().to_dict()}")
    print(f"  Clean QC_Tier counts : {df_clean['QC_Tier_Clean'].value_counts().to_dict()}")
    print("  --- Spot-Check Orbital/Sinus Noise Removal (Orders 07, 11, 15, 28, 33, 61, 77, 79) ---")
    spot = df_clean[df_clean["Order"].isin([7, 11, 15, 28, 33, 61, 77, 79])][
        ["Order", "subject_key", "Raw_LH_Vol_mL", "LH_Vol_Clean_mL", "Raw_RH_Vol_mL", "RH_Vol_Clean_mL", "Raw_QC_Tier", "QC_Tier_Clean"]
    ]
    print(spot.to_string(index=False))
    print(f"  [SAVED] {OUT_CLEAN_QC_CSV}")
    return df_clean, clean_lh_masks, clean_post_lh_masks


# ---------------------------------------------------------------------------
# Task 2: 100% ARC-Homologous Multiscale Feature Extraction
# ---------------------------------------------------------------------------
def compute_margulies_g1_from_fc(fc_200: np.ndarray, info200: pd.DataFrame) -> np.ndarray:
    """Compute principal functional gradient G1 on 200 parcels (cosine similarity affinity, DMN-positive)."""
    W = np.maximum(fc_200.copy(), 0.0)
    # Row-wise top 10% thresholding (standard Margulies 2016)
    thr = np.percentile(W, 90, axis=1, keepdims=True)
    W_thr = np.where(W >= thr, W, 0.0)
    norms = np.maximum(np.linalg.norm(W_thr, axis=1, keepdims=True), 1e-12)
    A = (W_thr @ W_thr.T) / (norms @ norms.T)
    A = np.maximum(A, 0.0)
    d = np.maximum(A.sum(axis=1), 1e-12)
    # Normalized Laplacian / diffusion operator
    d_inv_sqrt = 1.0 / np.sqrt(d)
    L_sym = (A * d_inv_sqrt[:, None]) * d_inv_sqrt[None, :]
    evals, evecs = np.linalg.eigh(L_sym)
    g1 = evecs[:, -2] * d_inv_sqrt  # second largest eigenvector = principal gradient
    # Orient so Default Mode > SomMot
    labels = info200["label"].astype(str).tolist()
    dmn_idx = [i for i, l in enumerate(labels) if "_Default_" in l]
    sm_idx = [i for i, l in enumerate(labels) if "_SomMot_" in l]
    if np.mean(g1[dmn_idx]) < np.mean(g1[sm_idx]):
        g1 = -g1
    return zscore_1d(g1)


def extract_features_for_mask_dict(
    subject_keys: list[str],
    lh_mask_dict: dict[str, np.ndarray],
    sch_data: np.ndarray,
    info200: pd.DataFrame,
    xt_flat: np.ndarray,
    xt_denoms: np.ndarray,
    xt27_indices: list[int],
    xt27_names: list[str],
    fc_norm: np.ndarray,
    R_z200: np.ndarray,
    rec_names: list[str],
    micro_map_lh100: np.ndarray,
    endo_map_lh100: np.ndarray,
    g1_200: np.ndarray,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact ARC-homologous XTRACT-27, 21 Molecular, 6 Pharma, Schaefer-200, and G1 load."""
    n = len(subject_keys)
    ids_200 = info200["id"].to_numpy(dtype=np.int32)
    labels_200 = info200["label"].tolist()
    roi_vox_200 = [np.flatnonzero(sch_data.ravel() == rid) for rid in ids_200]
    roi_sz_200 = np.array([len(v) for v in roi_vox_200], dtype=np.float64)

    lesion_200 = np.zeros((n, 200), dtype=np.float64)
    xt27_mat = np.zeros((n, len(xt27_indices)), dtype=np.float64)
    xt_sub_flat = xt_flat[:, xt27_indices]
    xt_sub_den = xt_denoms[xt27_indices]

    for i, sk in enumerate(subject_keys):
        arr = (lh_mask_dict[sk] > 0).astype(np.float32).ravel()
        if arr.sum() == 0:
            continue
        for j, idx_v in enumerate(roi_vox_200):
            if roi_sz_200[j] > 0:
                lesion_200[i, j] = float(arr[idx_v].sum()) / roi_sz_200[j]
        xt27_mat[i, :] = (arr @ xt_sub_flat) / xt_sub_den

    # Normative FC-LNM (identical to script 13)
    disc_fc = lesion_200 @ fc_norm  # (n, 200)
    fc_pat_z = np.apply_along_axis(zscore_1d, 1, disc_fc)
    pat_rec_fc_align = (fc_pat_z @ R_z200) / 200.0  # (n, 19)

    lh_lesion_z = np.apply_along_axis(zscore_1d, 1, lesion_200[:, :100])
    pat_micro_align = (lh_lesion_z @ micro_map_lh100) / 100.0
    pat_endo_align = (lh_lesion_z @ endo_map_lh100) / 100.0

    mol_mat = np.column_stack([pat_rec_fc_align, pat_micro_align, pat_endo_align])
    mol_names = [f"Pat_FC_{rn}" for rn in rec_names] + ["Pat_Lesion_Microglia", "Pat_Lesion_Endothelial"]

    # G1-weighted lesion localization (mean G1 weighted by LH-100 lesion load)
    lh_sum = np.maximum(lesion_200[:, :100].sum(axis=1), 1e-8)
    g1_lesion_w = (lesion_200[:, :100] @ g1_200[:100]) / lh_sum
    g1_lesion_w = np.where(lesion_200[:, :100].sum(axis=1) > 0, g1_lesion_w, np.nan)

    # Assemble DataFrame
    df_feat = pd.DataFrame({"subject_key": subject_keys})
    for j, cname in enumerate(xt27_names):
        df_feat[f"XT_{cname}"] = xt27_mat[:, j]
    for j, mname in enumerate(mol_names):
        df_feat[mname] = mol_mat[:, j]
    df_feat["Lesion_G1_Weighted"] = g1_lesion_w
    for j, lname in enumerate(labels_200):
        df_feat[f"SCH_{lname}"] = lesion_200[:, j]

    return df_feat, xt27_mat, mol_mat, lesion_200


# ---------------------------------------------------------------------------
# Task 3: Full 6-Dimensional Zero-Shot & In-Vivo External Validation
# ---------------------------------------------------------------------------
def build_cn_covariates(df_sub: pd.DataFrame, include_aq_pre: bool = False) -> np.ndarray:
    """Build standardized Chinese cohort covariate matrix: log(LH_Vol_Clean), Age, Sex, log(Days), Stroke_Type(ICH), Batch."""
    vol = np.log1p(np.clip(df_sub["LH_Vol_Use_mL"].to_numpy(dtype=np.float64), 0.0, None))
    age = df_sub["Age"].to_numpy(dtype=np.float64)
    sex = (df_sub["Sex_Code"].to_numpy(dtype=np.float64) == 1).astype(np.float64)
    days = np.log1p(np.clip(df_sub["Days_Post_Stroke"].to_numpy(dtype=np.float64), 0.0, None))
    ich = df_sub["Stroke_Type"].astype(str).str.contains("Hemorrhagic").astype(np.float64).to_numpy()
    b_wy = (df_sub["batch_tag"] == "wy").astype(np.float64).to_numpy()
    b_ac = (df_sub["batch_tag"] == "ac").astype(np.float64).to_numpy()
    cols = [vol, age, sex, days, ich, b_wy, b_ac]
    if include_aq_pre:
        cols.insert(0, df_sub["AQ_pre"].to_numpy(dtype=np.float64))
    C = np.column_stack(cols)
    # Drop any constant column (e.g., ich in pure ischemic sensitivity subgroup)
    keep = [j for j in range(C.shape[1]) if np.std(C[:, j]) > 1e-12]
    return C[:, keep]


def main() -> None:
    t_start = time.time()

    # Load ARC reference atlas & priors
    sch_img = nib.load(str(SCHAEFER_2MM_PATH))
    sch_data = np.rint(sch_img.get_fdata()).astype(np.int32)
    info200 = pd.read_csv(SCHAEFER_INFO_CSV).sort_values("id").reset_index(drop=True)

    # ---- TASK 1: Intracranial Cleaning ----
    df_clean, clean_lh_masks, clean_post_lh_masks = run_task1_clean_masks(sch_img)

    # ---- TASK 2: ARC-Homologous Multiscale Feature Extraction ----
    print("\n" + "=" * 86)
    print("[TASK 2] Extracting 100% ARC-Homologous Multiscale Features (XTRACT-27, 21 Molecular, Schaefer-200, G1)")
    print("=" * 86)
    xt_4d = nib.load(str(XTRACT_2MM_PATH)).get_fdata().astype(np.float32)
    xt_labels_all = pd.read_csv(XTRACT_LABELS_CSV)["tract_name"].tolist()
    xt27_arc_res = pd.read_csv(ARC_XTRACT27_RES_CSV)
    xt27_names = xt27_arc_res["tract"].tolist()
    xt27_indices = [xt_labels_all.index(nm) for nm in xt27_names]
    xt_flat = xt_4d.reshape(-1, xt_4d.shape[3])
    xt_denoms = np.maximum(xt_flat.sum(axis=0).astype(np.float64), 1e-8)

    fc_pos = np.maximum(np.load(str(ENIGMA_FC_PATH)).astype(np.float64), 0.0)
    np.fill_diagonal(fc_pos, 0.0)
    fc_norm = fc_pos / np.maximum(fc_pos.sum(axis=0, keepdims=True), 1e-8)
    g1_200 = compute_margulies_g1_from_fc(fc_pos, info200)

    rec_df = pd.read_csv(HANSEN_CSV, index_col=0)
    rec_names = list(rec_df.columns)
    R_z200 = zscore_cols(rec_df.to_numpy(dtype=np.float64))

    ahba = pd.read_csv(AHBA_LH_CSV, index_col=0)
    ahba.index = ahba.index.astype(int)
    ahba = ahba.sort_index()
    X_ahba_z = zscore_cols(ahba.to_numpy(dtype=np.float64))
    g2i = {g: i for i, g in enumerate(ahba.columns)}
    ct_df = pd.read_csv(CELLTYPE_CSV)
    ct_df = ct_df[ct_df["in_ahba_15633"].astype(bool)]
    micro_set = set(ct_df.loc[ct_df["cell_type"] == "Micro", "gene_symbol"])
    endo_set = set(ct_df.loc[ct_df["cell_type"] == "Endo", "gene_symbol"])
    micro_idx = [g2i[g] for g in (micro_set - endo_set) if g in g2i]
    endo_idx = [g2i[g] for g in (endo_set - micro_set) if g in g2i]
    micro_map_lh100 = zscore_1d(np.mean(X_ahba_z[:, micro_idx], axis=1))
    endo_map_lh100 = zscore_1d(np.mean(X_ahba_z[:, endo_idx], axis=1))

    df_clin = pd.read_csv(CN_CLIN_CSV).sort_values("Order").reset_index(drop=True)
    df_cn = df_clin.merge(
        df_clean[["subject_key", "Full_Vol_Clean_mL", "LH_Vol_Clean_mL", "RH_Vol_Clean_mL", "LH_Fraction_Clean", "QC_Tier_Clean", "Post_LH_Vol_Clean_mL", "Post_Rescued_Clean"]],
        on="subject_key",
        how="left",
    )
    df_cn["is_nonfluent"] = df_cn["WAB_Subtype"].map(lambda s: 1 if s in NONFLUENT_TYPES else (0 if s in FLUENT_TYPES else np.nan))
    df_cn["severity"] = 100.0 - df_cn["AQ_pre"]
    df_cn["PRR"] = np.where(df_cn["severity"] > 1e-6, df_cn["Delta_AQ"] / df_cn["severity"], np.nan)

    sk_list = df_cn["subject_key"].tolist()

    # Baseline clean features
    df_feat_base, X_xt27_base, X_mol_base, X_les200_base = extract_features_for_mask_dict(
        sk_list, clean_lh_masks, sch_data, info200, xt_flat, xt_denoms, xt27_indices, xt27_names,
        fc_norm, R_z200, rec_names, micro_map_lh100, endo_map_lh100, g1_200,
    )

    # Sens3 features (swap the 3 rescued subjects with their _post_clean_LH masks)
    rescued_mask_dict = dict(clean_lh_masks)
    for sk_r, mk_r in clean_post_lh_masks.items():
        rescued_mask_dict[sk_r] = mk_r
    _, X_xt27_res, X_mol_res, X_les200_res = extract_features_for_mask_dict(
        sk_list, rescued_mask_dict, sch_data, info200, xt_flat, xt_denoms, xt27_indices, xt27_names,
        fc_norm, R_z200, rec_names, micro_map_lh100, endo_map_lh100, g1_200,
    )

    # Add 6 Pharmacotherapy Target Scores (standardized within valid Chinese primary cohort)
    mol_names = [f"Pat_FC_{rn}" for rn in rec_names] + ["Pat_Lesion_Microglia", "Pat_Lesion_Endothelial"]
    mol_idx_map = {m: i for i, m in enumerate(mol_names)}
    for dname, cols in DRUG_CLASSES.items():
        idxs = [mol_idx_map[c] for c in cols]
        Z = zscore_cols(X_mol_base[:, idxs])
        df_feat_base[f"PHARMA_{dname}"] = zscore_1d(np.mean(Z, axis=1))

    df_feat_export = pd.concat([df_cn[["Order", "subject_key", "batch_tag", "Stroke_Type", "WAB_Subtype", "is_nonfluent", "AQ_pre", "AQ_post", "Delta_AQ", "LH_Vol_Clean_mL", "RH_Vol_Clean_mL", "QC_Tier_Clean"]], df_feat_base.drop(columns=["subject_key"])], axis=1)
    df_feat_export.to_csv(OUT_FEATURES_CSV, index=False, encoding="utf-8-sig")
    print(f"  [SAVED] {OUT_FEATURES_CSV} (shape={df_feat_export.shape})")

    # ---- Load ARC 220 Training Matrices for Frozen Zero-Shot Models ----
    arc_coh = pd.read_csv(ARC_COHORT_CSV)
    arc_ids = arc_coh["participant_id"]
    arc_xt_df = pd.read_csv(ARC_XTRACT42_CSV, index_col=0).reindex(arc_ids)
    arc_les200 = pd.read_csv(ARC_LESION200_CSV, index_col=0).reindex(arc_ids).to_numpy(dtype=np.float64)
    arc_roi_lh = pd.read_csv(ARC_RLSM_LH100_CSV).sort_values("id").reset_index(drop=True)
    cov_mask_89 = arc_roi_lh["sufficient_coverage"].astype(bool).to_numpy()
    arc_mol_df = pd.read_csv(ARC_MOL_CSV, index_col=0).reindex(arc_ids)[mol_names]

    arc_vol_log = np.log1p(np.clip(pd.to_numeric(arc_coh["mni_lesion_ml"], errors="coerce").to_numpy(dtype=np.float64), 0.0, None))
    arc_X_xt27 = arc_xt_df[xt27_names].to_numpy(dtype=np.float64)
    arc_X_mol = arc_mol_df.to_numpy(dtype=np.float64)
    arc_X_cort89 = arc_les200[:, :100][:, cov_mask_89]
    arc_y_sev = arc_coh["aphasia_severity"].to_numpy(dtype=np.float64)
    arc_nf_mask = arc_coh["is_nonfluent"].notna().to_numpy()
    arc_y_nf = arc_coh.loc[arc_nf_mask, "is_nonfluent"].to_numpy(dtype=int)

    # Fit FROZEN ARC models ONCE (zero tuning, zero peeking at Chinese data!)
    alphas = np.logspace(0, 5, 40)
    Cs = np.logspace(-3, 2, 20)

    arc_feature_sets = {
        "LogVol_Only": (arc_vol_log[:, None],),
        "XTRACT27": (arc_X_xt27,),
        "Molecular21": (arc_X_mol,),
        "Combined_Vol_XT27_Mol21": (np.column_stack([arc_vol_log, arc_X_xt27, arc_X_mol]),),
        "Combined_XT27_Cort89": (np.column_stack([arc_X_xt27, arc_X_cort89]),),
        "Combined_All_Imaging": (np.column_stack([arc_vol_log, arc_X_xt27, arc_X_cort89, arc_X_mol]),),
    }

    frozen_sev_models = {}
    frozen_nf_models = {}
    for mname, (X_tr,) in arc_feature_sets.items():
        ms = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
        ms.fit(X_tr, arc_y_sev)
        frozen_sev_models[mname] = ms

        mf = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=Cs, cv=5, max_iter=1000, scoring="roc_auc"))
        mf.fit(X_tr[arc_nf_mask], arc_y_nf)
        frozen_nf_models[mname] = mf

    # ---- Define the 4 Analysis Cohorts ----
    prim_mask = df_cn["LH_Vol_Clean_mL"].notna() & (df_cn["LH_Vol_Clean_mL"] >= 1.0)
    sens1_mask = prim_mask & (df_cn["Stroke_Type"].astype(str).str.strip() == "Ischemic")
    sens2_mask = prim_mask & (df_cn["RH_Vol_Clean_mL"] < 1.0)
    sens3_mask = prim_mask | df_cn["Post_Rescued_Clean"].fillna(False).astype(bool)

    cohort_specs = [
        ("Primary", prim_mask, False),
        ("Sens1_PureIschemic", sens1_mask, False),
        ("Sens2_UnilateralOnly", sens2_mask, False),
        ("Sens3_WithPostRescued", sens3_mask, True),
    ]

    print("\n" + "=" * 86)
    print("[TASK 3] Zero-Shot External Transfer & 6-Dimensional Replication")
    print("=" * 86)
    for cname, cmask, _ in cohort_specs:
        nf_n = int((df_cn.loc[cmask, "is_nonfluent"] == 1).sum())
        fl_n = int((df_cn.loc[cmask, "is_nonfluent"] == 0).sum())
        print(f"  Cohort {cname:<22s}: N = {int(cmask.sum()):2d} (Non-Fluent = {nf_n:2d}, Fluent = {fl_n:2d})")

    results_all = {
        "cohort_counts": {},
        "cleaning_summary": {
            "raw_tiers": df_clean["Raw_QC_Tier"].value_counts().to_dict(),
            "clean_tiers": df_clean["QC_Tier_Clean"].value_counts().to_dict(),
        },
        "test1_zeroshot_severity": [],
        "test2_zeroshot_fluency": [],
        "test3_effect_map_consistency": [],
        "test4_pharma_dissociation": [],
        "test5_invivo_dmn_fmri": [],
        "test6_longitudinal_prognosis": [],
    }

    # Pre-load ARC reference tables for Test 3 & Test 4
    arc_mol_assoc = pd.read_csv(ARC_MOL_ASSOC_CSV).set_index("patient_biomarker").loc[mol_names]
    arc_pharma = pd.read_csv(ARC_PHARMA_CSV)
    arc_pharma_nf_dir = {}
    for dname in DRUG_CLASSES.keys():
        sub_p = arc_pharma[arc_pharma["is_nonfluent"].notna()]
        diff = sub_p.loc[sub_p["is_nonfluent"] == 1, dname].mean() - sub_p.loc[sub_p["is_nonfluent"] == 0, dname].mean()
        arc_pharma_nf_dir[dname] = float(diff)

    # Pre-load in-vivo rs-fMRI Schaefer-200 FC matrices for Test 5 & Test 6
    fc_npz = np.load(str(CN_FC_NPZ), allow_pickle=True)
    fc_sess_keys = [str(s) for s in fc_npz["session_keys"]]
    fc_z_all = fc_npz["fc_z"]  # (158, 200, 200)
    fc_sess_to_idx = {k: i for i, k in enumerate(fc_sess_keys)}

    # Exact Fig 3C DMN hubs from fc_lnm_nf_fulladj_200parcels.csv
    fc_hubs_df = pd.read_csv(ARC_FC_HUBS_CSV).sort_values("t_fulladj")
    dmn_top_df = fc_hubs_df[fc_hubs_df["label"].str.contains("_Default_")]
    rh_top5_ids = dmn_top_df[dmn_top_df["hemisphere"] == "R"].head(5)["id"].to_numpy(dtype=int) - 1  # 0-based
    bilat_top9_ids = dmn_top_df.head(9)["id"].to_numpy(dtype=int) - 1  # 5 RH + 4 LH = 9 bilateral DMN hubs
    lh_top4_ids = dmn_top_df[dmn_top_df["hemisphere"] == "L"].head(4)["id"].to_numpy(dtype=int) - 1
    print(f"\n  Fig 3C RH Top-5 DMN hub IDs (1-based)     : {(rh_top5_ids + 1).tolist()}")
    print(f"  Fig 3C Bilateral Top-9 DMN hub IDs (1-based): {(bilat_top9_ids + 1).tolist()}")

    # Compute per-subject pre & post in-vivo DMN metrics (79 subjects)
    invivo_metrics = []
    for sk in sk_list:
        ipre = fc_sess_to_idx[f"{sk}_pre"]
        ipost = fc_sess_to_idx[f"{sk}_post"]
        Zpre = fc_z_all[ipre]
        Zpost = fc_z_all[ipost]

        def hub_feats(Z: np.ndarray) -> dict:
            # Whole-brain mean FC of RH Top-5 DMN hubs & Bilateral Top-9 DMN hubs
            rh5_wb = float(np.mean(Z[rh_top5_ids, :]))
            b9_wb = float(np.mean(Z[bilat_top9_ids, :]))
            # Intra-hub coherence (off-diagonal mean within RH Top-5 and within Bilateral Top-9)
            sub_r5 = Z[np.ix_(rh_top5_ids, rh_top5_ids)]
            rh5_intra = float((sub_r5.sum() - np.trace(sub_r5)) / (len(rh_top5_ids) * (len(rh_top5_ids) - 1)))
            sub_b9 = Z[np.ix_(bilat_top9_ids, bilat_top9_ids)]
            b9_intra = float((sub_b9.sum() - np.trace(sub_b9)) / (len(bilat_top9_ids) * (len(bilat_top9_ids) - 1)))
            # Inter-hemispheric LH-4 <-> RH-5 DMN coupling
            inter_dmn = float(np.mean(Z[np.ix_(lh_top4_ids, rh_top5_ids)]))
            return {
                "RH5_DMN_WholeBrain_FC": rh5_wb,
                "Bilat9_DMN_WholeBrain_FC": b9_wb,
                "RH5_DMN_Intra_FC": rh5_intra,
                "Bilat9_DMN_Intra_FC": b9_intra,
                "InterHemi_DMN_Coupling": inter_dmn,
            }

        fp = hub_feats(Zpre)
        fq = hub_feats(Zpost)
        rec_iv = {"subject_key": sk}
        for k in fp:
            rec_iv[f"Pre_{k}"] = fp[k]
            rec_iv[f"Post_{k}"] = fq[k]
            rec_iv[f"Delta_{k}"] = fq[k] - fp[k]
        invivo_metrics.append(rec_iv)
    df_invivo = pd.DataFrame(invivo_metrics)
    df_cn = df_cn.merge(df_invivo, on="subject_key", how="left")

    # ---- Loop over all 4 Cohorts ----
    for cname, cmask, use_rescued in cohort_specs:
        idx_c = np.flatnonzero(cmask.to_numpy())
        df_sub = df_cn.iloc[idx_c].copy().reset_index(drop=True)
        if use_rescued:
            df_sub["LH_Vol_Use_mL"] = np.where(
                df_sub["Post_Rescued_Clean"].fillna(False),
                df_sub["Post_LH_Vol_Clean_mL"],
                df_sub["LH_Vol_Clean_mL"],
            )
            X_xt = X_xt27_res[idx_c]
            X_ml = X_mol_res[idx_c]
            X_l200 = X_les200_res[idx_c]
        else:
            df_sub["LH_Vol_Use_mL"] = df_sub["LH_Vol_Clean_mL"]
            X_xt = X_xt27_base[idx_c]
            X_ml = X_mol_base[idx_c]
            X_l200 = X_les200_base[idx_c]

        vol_log = np.log1p(np.clip(df_sub["LH_Vol_Use_mL"].to_numpy(dtype=np.float64), 0.0, None))
        X_c89 = X_l200[:, :100][:, cov_mask_89]
        y_sev = df_sub["severity"].to_numpy(dtype=np.float64)
        y_nf = df_sub["is_nonfluent"].to_numpy(dtype=int)
        C_cov = build_cn_covariates(df_sub, include_aq_pre=False)
        C_prog = build_cn_covariates(df_sub, include_aq_pre=True)

        results_all["cohort_counts"][cname] = {
            "N": int(len(df_sub)),
            "NonFluent": int((y_nf == 1).sum()),
            "Fluent": int((y_nf == 0).sum()),
            "Mean_LH_Vol_mL": round(float(df_sub["LH_Vol_Use_mL"].mean()), 2),
        }

        cn_feature_sets = {
            "LogVol_Only": vol_log[:, None],
            "XTRACT27": X_xt,
            "Molecular21": X_ml,
            "Combined_Vol_XT27_Mol21": np.column_stack([vol_log, X_xt, X_ml]),
            "Combined_XT27_Cort89": np.column_stack([X_xt, X_c89]),
            "Combined_All_Imaging": np.column_stack([vol_log, X_xt, X_c89, X_ml]),
        }

        # --- TEST 1: Zero-Shot Severity Prediction ---
        sev_preds = {}
        for mname, X_te in cn_feature_sets.items():
            pred = frozen_sev_models[mname].predict(X_te)
            sev_preds[mname] = pred
            r_o, rho_o, p_perm = perm_test_corr(y_sev, pred, n_perm=5000, seed=42)
            r2_ext = float(r2_score(y_sev, pred))
            pr_cov, pt_cov, pp_cov = partial_ols_one(pred, y_sev, C_cov)
            results_all["test1_zeroshot_severity"].append({
                "Cohort": cname,
                "N": len(df_sub),
                "Model": mname,
                "Pearson_r": round(r_o, 4),
                "Spearman_rho": round(rho_o, 4),
                "R2_corr_pct": round((r_o ** 2) * 100.0, 2),
                "R2_ext_raw": round(r2_ext, 4),
                "P_perm_5000": round(p_perm, 4),
                "Partial_r_adjVolDemo": round(pr_cov, 4) if np.isfinite(pr_cov) else np.nan,
                "Partial_P_adjVolDemo": round(pp_cov, 4) if np.isfinite(pp_cov) else np.nan,
            })

        # --- TEST 2: Zero-Shot Fluency Classification ---
        nf_probs = {}
        for mname, X_te in cn_feature_sets.items():
            prob = frozen_nf_models[mname].predict_proba(X_te)[:, 1]
            nf_probs[mname] = prob
            auc_o, p_perm = perm_test_auc(y_nf, prob, n_perm=5000, seed=42)
            # Balanced accuracy at frozen 0.5 threshold and median-calibrated threshold
            bacc_05 = float(balanced_accuracy_score(y_nf, (prob >= 0.5).astype(int)))
            pr_cov, pt_cov, pp_cov = partial_ols_one(prob, y_nf.astype(float), C_cov)
            results_all["test2_zeroshot_fluency"].append({
                "Cohort": cname,
                "N": len(df_sub),
                "Model": mname,
                "ROC_AUC": round(auc_o, 4),
                "Balanced_Acc_pct": round(bacc_05 * 100.0, 2),
                "P_perm_5000": round(p_perm, 4),
                "Partial_r_adjVolDemo": round(pr_cov, 4) if np.isfinite(pr_cov) else np.nan,
                "Partial_P_adjVolDemo": round(pp_cov, 4) if np.isfinite(pp_cov) else np.nan,
            })

        # --- TEST 3: Cross-Cohort Effect-Map Consistency (XTRACT-27 & 21 Molecular) ---
        cn_xt_sev_t = np.array([partial_ols_one(X_xt[:, j], y_sev, C_cov)[1] for j in range(X_xt.shape[1])])
        cn_xt_nf_t = np.array([partial_ols_one(X_xt[:, j], y_nf.astype(float), C_cov)[1] for j in range(X_xt.shape[1])])
        cn_ml_sev_t = np.array([partial_ols_one(X_ml[:, j], y_sev, C_cov)[1] for j in range(X_ml.shape[1])])
        cn_ml_nf_t = np.array([partial_ols_one(X_ml[:, j], y_nf.astype(float), C_cov)[1] for j in range(X_ml.shape[1])])

        for label_m, arc_vec, cn_vec in [
            ("XTRACT-27 Severity t-map", xt27_arc_res["sev_t_fulladj"].to_numpy(), cn_xt_sev_t),
            ("XTRACT-27 Fluency t-map", xt27_arc_res["nf_t_fulladj"].to_numpy(), cn_xt_nf_t),
            ("Molecular-21 Severity t-map", arc_mol_assoc["sev_t_fulladj"].to_numpy(), cn_ml_sev_t),
            ("Molecular-21 Fluency t-map", arc_mol_assoc["nf_t_fulladj"].to_numpy(), cn_ml_nf_t),
        ]:
            ok = np.isfinite(arc_vec) & np.isfinite(cn_vec)
            r_v, p_r = pearsonr(arc_vec[ok], cn_vec[ok])
            rho_v, p_rho = spearmanr(arc_vec[ok], cn_vec[ok])
            results_all["test3_effect_map_consistency"].append({
                "Cohort": cname,
                "N": len(df_sub),
                "Map_Domain": label_m,
                "n_features": int(ok.sum()),
                "Pearson_r": round(float(r_v), 4),
                "P_pearson": round(float(p_r), 4),
                "Spearman_rho": round(float(rho_v), 4),
                "P_spearman": round(float(p_rho), 4),
            })

        # --- TEST 4: Pharmacotherapy Target Double Dissociation (Fig 6 Replication) ---
        # Compute 6 pharmacotherapy composite scores within this cohort
        ph_mat = np.zeros((len(df_sub), len(DRUG_CLASSES)), dtype=np.float64)
        ph_names = list(DRUG_CLASSES.keys())
        for j, dname in enumerate(ph_names):
            idxs = [mol_idx_map[c] for c in DRUG_CLASSES[dname]]
            ph_mat[:, j] = zscore_1d(np.mean(zscore_cols(X_ml[:, idxs]), axis=1))

        # Contrast A: Non-Fluent vs Fluent; Contrast B: Broca vs Wernicke
        bw_mask = df_sub["WAB_Subtype"].isin(["Broca", "Wernicke"]).to_numpy()
        y_bw = (df_sub.loc[bw_mask, "WAB_Subtype"] == "Broca").astype(float).to_numpy()

        for contrast_name, mask_use, grp_vec in [
            ("Non-Fluent vs. Fluent", np.ones(len(df_sub), dtype=bool), y_nf.astype(float)),
            ("Broca vs. Wernicke", bw_mask, y_bw),
        ]:
            if int(mask_use.sum()) < 10 or int((grp_vec == 1).sum()) < 3 or int((grp_vec == 0).sum()) < 3:
                continue
            C_use = build_cn_covariates(df_sub.loc[mask_use].reset_index(drop=True), include_aq_pre=False)
            p_raws = []
            tmp_rows = []
            for j, dname in enumerate(ph_names):
                vals = ph_mat[mask_use, j]
                d_adj, t_v, p_v = group_adj_cohend(vals, grp_vec, C_use)
                arc_sign = np.sign(arc_pharma_nf_dir[dname])
                cn_sign = np.sign(d_adj) if np.isfinite(d_adj) else 0.0
                p_raws.append(p_v if np.isfinite(p_v) else 1.0)
                tmp_rows.append({
                    "Cohort": cname,
                    "Contrast": contrast_name,
                    "N_Contrast": int(mask_use.sum()),
                    "Pharmacotherapy_Axis": dname,
                    "ARC_NF_minus_Fl_Z": round(arc_pharma_nf_dir[dname], 3),
                    "CN_Cohen_d_adj": round(d_adj, 3) if np.isfinite(d_adj) else np.nan,
                    "CN_t_adj": round(t_v, 3) if np.isfinite(t_v) else np.nan,
                    "CN_P": round(p_v, 4) if np.isfinite(p_v) else np.nan,
                    "Direction_Match_ARC": bool(arc_sign == cn_sign),
                })
            _, q_vals, _, _ = multipletests(p_raws, method="fdr_bh")
            for rr, qv in zip(tmp_rows, q_vals):
                rr["CN_FDR_q"] = round(float(qv), 4)
                results_all["test4_pharma_dissociation"].append(rr)

        # --- TEST 5: Volume-Calibrated In-Vivo rs-fMRI DMN Hub Validation (Fig 3C) ---
        dmn_cols = [
            "Pre_RH5_DMN_WholeBrain_FC",
            "Pre_Bilat9_DMN_WholeBrain_FC",
            "Pre_RH5_DMN_Intra_FC",
            "Pre_Bilat9_DMN_Intra_FC",
            "Pre_InterHemi_DMN_Coupling",
        ]
        for target_name, y_tgt, is_bin in [
            ("Fluency (NF vs Fl)", y_nf.astype(float), True),
            ("Severity (100 - AQ_pre)", y_sev, False),
        ]:
            p_list = []
            t_rows = []
            for dcol in dmn_cols:
                x_fc = df_sub[dcol].to_numpy(dtype=np.float64)
                if is_bin:
                    d_adj, tv, pv = group_adj_cohend(x_fc, y_tgt, C_cov)
                    eff_val = d_adj
                else:
                    rv, tv, pv = partial_ols_one(x_fc, y_tgt, C_cov)
                    eff_val = rv
                p_list.append(pv if np.isfinite(pv) else 1.0)
                t_rows.append({
                    "Cohort": cname,
                    "N": len(df_sub),
                    "Target": target_name,
                    "InVivo_DMN_Metric": dcol,
                    "Effect_d_or_r_adj": round(eff_val, 4) if np.isfinite(eff_val) else np.nan,
                    "t_adj": round(tv, 3) if np.isfinite(tv) else np.nan,
                    "P_adj": round(pv, 4) if np.isfinite(pv) else np.nan,
                })
            _, q_list, _, _ = multipletests(p_list, method="fdr_bh")
            for rr, qv in zip(t_rows, q_list):
                rr["FDR_q"] = round(float(qv), 4)
                results_all["test5_invivo_dmn_fmri"].append(rr)

        # --- TEST 6: Longitudinal Rehabilitation Prognosis (Delta_AQ & PRR) ---
        y_daq = df_sub["Delta_AQ"].to_numpy(dtype=np.float64)
        y_prr = df_sub["PRR"].to_numpy(dtype=np.float64)

        # Build key candidate longitudinal predictors
        xt_idx = {nm: i for i, nm in enumerate(xt27_names)}
        prog_predictors = {
            "ARC_Frozen_Sev_Combined": sev_preds["Combined_Vol_XT27_Mol21"],
            "ARC_Frozen_Sev_XTRACT27": sev_preds["XTRACT27"],
            "ARC_Frozen_Sev_Mol21": sev_preds["Molecular21"],
            "ARC_Frozen_NF_Prob_Combined": nf_probs["Combined_Vol_XT27_Mol21"],
            "Baseline_AF_L_Load": X_xt[:, xt_idx["Arcuate Fasciculus L"]],
            "Baseline_SLF2_L_Load": X_xt[:, xt_idx["Superior Longitudinal Fasciculus 2 L"]],
            "Baseline_SLF3_L_Load": X_xt[:, xt_idx["Superior Longitudinal Fasciculus 3 L"]],
            "Baseline_FAT_L_Load": X_xt[:, xt_idx["Frontal Aslant Tract L"]],
            "Baseline_Mean_Dorsal4_Tracts": np.mean(
                X_xt[:, [xt_idx["Arcuate Fasciculus L"], xt_idx["Superior Longitudinal Fasciculus 2 L"], xt_idx["Superior Longitudinal Fasciculus 3 L"], xt_idx["Frontal Aslant Tract L"]]],
                axis=1,
            ),
            "Baseline_Cholinergic_Score": ph_mat[:, ph_names.index("Cholinergic (Donepezil/Galantamine)")],
            "Baseline_Serotonergic_Score": ph_mat[:, ph_names.index("Serotonergic (Fluoxetine/Escitalopram)")],
            "Baseline_Noradrenergic_Score": ph_mat[:, ph_names.index("Noradrenergic (Atomoxetine/Amphetamine)")],
            "Baseline_Dopaminergic_Score": ph_mat[:, ph_names.index("Dopaminergic (Bromocriptine/Levodopa)")],
            "Baseline_NeuroImmune_Score": ph_mat[:, ph_names.index("Neuro-Immune/Vascular Axis")],
            "Pre_RH5_DMN_Intra_FC": df_sub["Pre_RH5_DMN_Intra_FC"].to_numpy(dtype=np.float64),
            "Pre_Bilat9_DMN_Intra_FC": df_sub["Pre_Bilat9_DMN_Intra_FC"].to_numpy(dtype=np.float64),
            "Delta_RH5_DMN_Intra_FC": df_sub["Delta_RH5_DMN_Intra_FC"].to_numpy(dtype=np.float64),
            "Delta_Bilat9_DMN_Intra_FC": df_sub["Delta_Bilat9_DMN_Intra_FC"].to_numpy(dtype=np.float64),
            "Delta_InterHemi_DMN_Coupling": df_sub["Delta_InterHemi_DMN_Coupling"].to_numpy(dtype=np.float64),
        }

        for out_name, y_out in [("Delta_AQ", y_daq), ("Proportional_Recovery_PRR", y_prr)]:
            p_list = []
            t_rows = []
            for pname, pvec in prog_predictors.items():
                rv, tv, pv = partial_ols_one(pvec, y_out, C_prog)
                p_list.append(pv if np.isfinite(pv) else 1.0)
                t_rows.append({
                    "Cohort": cname,
                    "N": len(df_sub),
                    "Outcome": out_name,
                    "Predictor": pname,
                    "Partial_r_adj": round(rv, 4) if np.isfinite(rv) else np.nan,
                    "t_adj": round(tv, 3) if np.isfinite(tv) else np.nan,
                    "P_adj": round(pv, 4) if np.isfinite(pv) else np.nan,
                })
            _, q_list, _, _ = multipletests(p_list, method="fdr_bh")
            for rr, qv in zip(t_rows, q_list):
                rr["FDR_q"] = round(float(qv), 4)
                results_all["test6_longitudinal_prognosis"].append(rr)

    # ---- Export JSON & Structured Multi-Sheet Excel ----
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results_all, f, ensure_ascii=False, indent=2)

    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as writer:
        df_clean.to_excel(writer, sheet_name="1_Clean_QC_79", index=False)
        pd.DataFrame(results_all["test1_zeroshot_severity"]).to_excel(writer, sheet_name="2_ZeroShot_Severity", index=False)
        pd.DataFrame(results_all["test2_zeroshot_fluency"]).to_excel(writer, sheet_name="3_ZeroShot_Fluency", index=False)
        pd.DataFrame(results_all["test3_effect_map_consistency"]).to_excel(writer, sheet_name="4_EffectMap_Consistency", index=False)
        pd.DataFrame(results_all["test4_pharma_dissociation"]).to_excel(writer, sheet_name="5_Pharma_Dissociation", index=False)
        pd.DataFrame(results_all["test5_invivo_dmn_fmri"]).to_excel(writer, sheet_name="6_InVivo_DMN_fMRI", index=False)
        pd.DataFrame(results_all["test6_longitudinal_prognosis"]).to_excel(writer, sheet_name="7_Longitudinal_Prognosis", index=False)

    # ---- Print Comprehensive Primary Summary Tables to Terminal ----
    print("\n" + "=" * 86)
    print("PRIMARY COHORT SUMMARY TABLES (All 4 Cohorts Saved in JSON & XLSX)")
    print("=" * 86)

    for title, key, flt_col, flt_val in [
        ("TEST 1: Zero-Shot Severity Prediction (Primary)", "test1_zeroshot_severity", "Cohort", "Primary"),
        ("TEST 2: Zero-Shot Fluency Classification (Primary)", "test2_zeroshot_fluency", "Cohort", "Primary"),
        ("TEST 3: Cross-Cohort Effect-Map Consistency (All 4 Cohorts)", "test3_effect_map_consistency", None, None),
        ("TEST 4: Pharmacotherapy Target Dissociation (Primary)", "test4_pharma_dissociation", "Cohort", "Primary"),
        ("TEST 5: In-Vivo rs-fMRI DMN Hub Validation (Primary)", "test5_invivo_dmn_fmri", "Cohort", "Primary"),
    ]:
        print(f"\n--- {title} ---")
        d_show = pd.DataFrame(results_all[key])
        if flt_col:
            d_show = d_show[d_show[flt_col] == flt_val]
        print(d_show.to_string(index=False))

    print("\n--- TEST 6: Longitudinal Prognosis (Primary, P_adj < 0.10 or Top Predictors) ---")
    d6 = pd.DataFrame(results_all["test6_longitudinal_prognosis"])
    d6_p = d6[d6["Cohort"] == "Primary"].sort_values(["Outcome", "P_adj"])
    print(d6_p.groupby("Outcome").head(8).to_string(index=False))

    print("\n--- SENSITIVITY COHORTS SNAPSHOT (Test 1 & Test 2 Combined Models) ---")
    d1_s = pd.DataFrame(results_all["test1_zeroshot_severity"])
    print(d1_s[d1_s["Model"].isin(["LogVol_Only", "XTRACT27", "Molecular21", "Combined_Vol_XT27_Mol21"])].to_string(index=False))
    d2_s = pd.DataFrame(results_all["test2_zeroshot_fluency"])
    print(d2_s[d2_s["Model"].isin(["LogVol_Only", "XTRACT27", "Molecular21", "Combined_Vol_XT27_Mol21"])].to_string(index=False))

    print("\n" + "=" * 86)
    print(f"[SAVED] {OUT_JSON}")
    print(f"[SAVED] {OUT_XLSX}")
    print(f"[DONE]  All tasks completed in {time.time() - t_start:.1f}s")
    print("=" * 86)


if __name__ == "__main__":
    main()
