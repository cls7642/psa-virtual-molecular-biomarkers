import os
import re
import time
import warnings
import requests
import numpy as np
import pandas as pd
import nibabel as nib
import statsmodels.api as sm
from scipy.stats import pearsonr, spearmanr, f_oneway, kruskal, t as t_dist
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV, LogisticRegressionCV
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, r2_score, silhouette_score, adjusted_rand_score
from sklearn.cluster import KMeans, AgglomerativeClustering
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

BASE_DIR = os.environ.get("PSA_PROJECT_DIR", ".")
OUT_V2_DIR = os.path.join(BASE_DIR, "outputs", "upgrade_v2")
OUT_V3_DIR = os.path.join(BASE_DIR, "outputs", "expansion_v3")
CONN_DIR = os.path.join(BASE_DIR, "ref_data", "connectome")
MS_DIR = os.path.join(BASE_DIR, "ref_data", "multiscale_maps")
os.makedirs(OUT_V3_DIR, exist_ok=True)
os.makedirs(MS_DIR, exist_ok=True)

COHORT_CSV = os.path.join(BASE_DIR, "outputs", "lsm", "arc_qc_cohort.csv")
RLSM_ROI_CSV = os.path.join(BASE_DIR, "outputs", "lsm", "rlsm_lh100_results.csv")
SCHAEFER_2MM_PATH = os.path.join(
    BASE_DIR, "ref_data", "atlas", "schaefer_2018",
    "Schaefer2018_200Parcels_7Networks_order_FSLMNI152_2mm.nii.gz"
)
SCHAEFER_INFO_CSV = os.path.join(BASE_DIR, "ref_data", "atlas", "schaefer200_info.csv")
AHBA_LH_CSV = os.path.join(BASE_DIR, "outputs", "ahba_schaefer200_LH100.csv")
CELLTYPE_CSV = os.path.join(BASE_DIR, "ref_data", "gene_sets", "celltypes_7class_AHBA15633.csv")

HEADERS = {"User-Agent": "Mozilla/5.0"}


def zscore_1d(a):
    a = np.asarray(a, dtype=np.float64)
    sd = np.std(a, ddof=0)
    return (a - np.mean(a)) / sd if sd > 1e-12 else np.zeros_like(a)


def zscore_cols(m):
    m = np.asarray(m, dtype=np.float64)
    sd = np.std(m, axis=0, ddof=0, keepdims=True)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (m - np.mean(m, axis=0, keepdims=True)) / sd


def residualize_1d(y, C):
    X = np.column_stack([np.ones(len(y)), C])
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ beta


def generate_msr_nulls(y_z, dist_mat, n_perm, rng):
    k = len(y_z)
    W = np.zeros((k, k), dtype=np.float64)
    off = ~np.eye(k, dtype=bool)
    W[off] = 1.0 / np.maximum(dist_mat[off], 1e-6)
    W = W / np.sum(W) * k
    H = np.eye(k) - np.ones((k, k)) / float(k)
    M = 0.5 * ((H @ W @ H) + (H @ W @ H).T)
    _, eigvecs = np.linalg.eigh(M)
    proj = eigvecs.T @ y_z
    signs = rng.choice(np.array([-1.0, 1.0]), size=(k, n_perm))
    return zscore_cols(eigvecs @ (proj[:, None] * signs))


def fit_ols_t_batch(Y_mat, x_target, cov_mat):
    n = len(x_target)
    C = np.column_stack([np.ones(n), cov_mat])
    df_resid = n - C.shape[1] - 1
    Bx, _, _, _ = np.linalg.lstsq(C, x_target, rcond=None)
    xr = x_target - C @ Bx
    By, _, _, _ = np.linalg.lstsq(C, Y_mat, rcond=None)
    Yr = Y_mat - C @ By
    x_norm = np.linalg.norm(xr)
    Y_norms = np.linalg.norm(Yr, axis=0)
    valid = (x_norm > 1e-12) & (Y_norms > 1e-12)
    r = np.zeros(Y_mat.shape[1], dtype=np.float64)
    r[valid] = (xr @ Yr[:, valid]) / (x_norm * Y_norms[valid])
    r = np.clip(r, -0.999999, 0.999999)
    t_vals = r * np.sqrt(df_resid / np.maximum(1.0 - r ** 2, 1e-12))
    p_vals = 2.0 * t_dist.sf(np.abs(t_vals), df=df_resid)
    return t_vals, p_vals, r


def download_file(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 50:
        return True
    r = requests.get(url, headers=HEADERS, timeout=60)
    r.raise_for_status()
    with open(dest, "wb") as f:
        f.write(r.content)
    return True


def paired_perm_test(y_true, pred_base, pred_new, metric_fn, n_perm=5000, seed=42):
    rng = np.random.default_rng(seed)
    obs_diff = float(metric_fn(y_true, pred_new) - metric_fn(y_true, pred_base))
    n = len(y_true)
    ge = 0
    for _ in range(n_perm):
        swap = rng.random(n) < 0.5
        p1 = np.where(swap, pred_new, pred_base)
        p2 = np.where(swap, pred_base, pred_new)
        if float(metric_fn(y_true, p2) - metric_fn(y_true, p1)) >= obs_diff:
            ge += 1
    return obs_diff, (1 + ge) / float(n_perm + 1)


def bootstrap_mediation(X_in, M_in, Y_in, C_in, n_boot=5000, seed=42):
    """Nonparametric bootstrap mediation controlling for covariates C_in."""
    x = zscore_1d(residualize_1d(X_in, C_in))
    m = zscore_1d(residualize_1d(M_in, C_in))
    y = zscore_1d(residualize_1d(Y_in, C_in))
    n = len(x)

    def calc(xv, mv, yv):
        # Path a: m ~ x
        a = float(np.dot(xv, mv) / max(np.dot(xv, xv), 1e-12))
        # Path c: y ~ x
        c = float(np.dot(xv, yv) / max(np.dot(xv, xv), 1e-12))
        # Path b & c': y ~ x + m
        Xm = np.column_stack([xv, mv])
        beta, _, _, _ = np.linalg.lstsq(Xm, yv, rcond=None)
        c_prime, b = float(beta[0]), float(beta[1])
        return a, b, c, c_prime, a * b

    a, b, c, cp, ab = calc(x, m, y)
    rng = np.random.default_rng(seed)
    ab_boot = np.zeros(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        _, _, _, _, ab_boot[i] = calc(x[idx], m[idx], y[idx])
    ci_lo, ci_hi = np.percentile(ab_boot, [2.5, 97.5])
    p_ab = 2.0 * min(np.mean(ab_boot <= 0), np.mean(ab_boot >= 0))
    prop_med = (ab / c * 100.0) if abs(c) > 1e-6 else np.nan
    return {"a": a, "b": b, "total_c": c, "direct_c_prime": cp, "indirect_ab": ab, "ci_lo": ci_lo, "ci_hi": ci_hi, "p_boot": p_ab, "prop_med_pct": prop_med}


def load_enigma_sctx_matrix(base_url, mat_rel, lbl_rel, local_prefix):
    mat_p = os.path.join(CONN_DIR, f"{local_prefix}_mat.csv")
    lbl_p = os.path.join(CONN_DIR, f"{local_prefix}_lbl.csv")
    download_file(base_url + mat_rel, mat_p)
    download_file(base_url + lbl_rel, lbl_p)

    # Read labels flexibly
    with open(lbl_p, "r", encoding="utf-8") as f:
        raw_lines = [ln.strip() for ln in f if ln.strip()]
    if len(raw_lines) == 1 and "," in raw_lines[0]:
        labels = [x.strip().strip('"') for x in raw_lines[0].split(",") if x.strip()]
    else:
        labels = [ln.split(",")[0].strip().strip('"') for ln in raw_lines]

    # Read numeric matrix (detect header automatically)
    df_test = pd.read_csv(mat_p, header=None)
    try:
        float(df_test.iloc[0, 0])
        arr = df_test.to_numpy(dtype=np.float64)
    except ValueError:
        arr = pd.read_csv(mat_p).to_numpy(dtype=np.float64)

    # Orient strictly as (200, n_sctx)
    if arr.shape[0] == 200:
        mat_200_sctx = arr
    elif arr.shape[1] == 200:
        mat_200_sctx = arr.T
    elif 14 in arr.shape and 214 in arr.shape:
        a = arr if arr.shape[0] == 14 else arr.T
        b_first, b_last = a[:, :14], a[:, -14:]
        err_first = float(np.max(np.abs(b_first - b_first.T)))
        err_last = float(np.max(np.abs(b_last - b_last.T)))
        if err_first <= err_last:
            mat_200_sctx = a[:, 14:].T
            print(f"  [FIX] {local_prefix} (14x214): stripped leading 14x14 sctx block (sym_err={err_first:.2e} vs {err_last:.2e})", flush=True)
        else:
            mat_200_sctx = a[:, :200].T
            print(f"  [FIX] {local_prefix} (14x214): stripped trailing 14x14 sctx block (sym_err={err_last:.2e} vs {err_first:.2e})", flush=True)
    else:
        raise ValueError(f"Unexpected subcortical matrix shape: {arr.shape}")

    if len(labels) != mat_200_sctx.shape[1]:
        labels = labels[:mat_200_sctx.shape[1]] if len(labels) > mat_200_sctx.shape[1] else [f"SCTX_{i+1}" for i in range(mat_200_sctx.shape[1])]
    return mat_200_sctx, labels


def main():
    t0 = time.time()
    cohort = pd.read_csv(COHORT_CSV)
    info200 = pd.read_csv(SCHAEFER_INFO_CSV).sort_values("id").reset_index(drop=True)
    sch_img = nib.load(SCHAEFER_2MM_PATH)
    sch_data = np.rint(sch_img.get_fdata()).astype(np.int32)
    coords_200 = np.zeros((200, 3), dtype=np.float64)
    for i, r in info200.iterrows():
        ijk = np.argwhere(sch_data == int(r["id"]))
        coords_200[i, :] = nib.affines.apply_affine(sch_img.affine, ijk).mean(axis=0)
    dist_200 = np.sqrt(np.sum((coords_200[:, None, :] - coords_200[None, :, :]) ** 2, axis=-1))
    dist_lh = dist_200[:100, :100]

    lesion_200 = pd.read_csv(os.path.join(OUT_V2_DIR, "arc_schaefer200_lesion_load.csv"), index_col=0).reindex(cohort["participant_id"]).to_numpy(dtype=np.float64)
    disc_fc = pd.read_csv(os.path.join(OUT_V2_DIR, "arc_schaefer200_FC_lnm.csv"), index_col=0).reindex(cohort["participant_id"]).to_numpy(dtype=np.float64)
    disc_sc = pd.read_csv(os.path.join(OUT_V2_DIR, "arc_schaefer200_SC_disconnectome.csv"), index_col=0).reindex(cohort["participant_id"]).to_numpy(dtype=np.float64)
    xt_df = pd.read_csv(os.path.join(OUT_V2_DIR, "arc_xtract42_tract_load.csv"), index_col=0).reindex(cohort["participant_id"])
    rec_df = pd.read_csv(os.path.join(OUT_V2_DIR, "hansen19_receptors_schaefer200_aligned.csv"), index_col=0)
    roi_lh = pd.read_csv(RLSM_ROI_CSV).sort_values("id").reset_index(drop=True)
    d200_df = pd.read_csv(os.path.join(OUT_V2_DIR, "wholebrain200_disconnectome_maps.csv"))
    fc_nf_200_tbl = pd.read_csv(os.path.join(OUT_V2_DIR, "fc_lnm_nf_fulladj_200parcels.csv")).sort_values("id").reset_index(drop=True)

    # Covariates & core outcomes
    vol = pd.to_numeric(cohort["mni_lesion_ml"], errors="coerce").to_numpy(dtype=np.float64)
    age = pd.to_numeric(cohort["age_at_stroke"], errors="coerce")
    age = age.fillna(age.median()).to_numpy(dtype=np.float64)
    sex = cohort["sex"].astype(str).str.strip().str.upper().map({"M": 1.0, "F": 0.0}).fillna(1.0).to_numpy(dtype=np.float64)
    days = np.log1p(np.clip(pd.to_numeric(cohort["wab_days"], errors="coerce").fillna(cohort["wab_days"].median()), 0, None)).to_numpy(dtype=np.float64)
    C_full = np.column_stack([vol, age, sex, days])
    C_demo = np.column_stack([age, sex, days])

    y_sev = cohort["aphasia_severity"].to_numpy(dtype=np.float64)
    y_aq = pd.to_numeric(cohort["wab_aq"], errors="coerce").to_numpy(dtype=np.float64)
    nf_mask = cohort["is_nonfluent"].notna().to_numpy()
    y_nf = cohort.loc[nf_mask, "is_nonfluent"].to_numpy(dtype=np.float64)

    lh_xt_cols = [c for c in xt_df.columns if c.endswith(" L") and (xt_df[c] >= 0.05).sum() >= 11]
    X_xt = xt_df[lh_xt_cols].to_numpy(dtype=np.float64)
    cov_mask = roi_lh["sufficient_coverage"].astype(bool).to_numpy()
    X_cort = lesion_200[:, :100][:, cov_mask]

    # =========================================================================
    # MODULE 3A: Subcortical (14 Bilateral Nuclei) SC & FC Disconnection
    # =========================================================================
    print("\n================ [1/5] Module 3A: Bilateral Subcortical Nuclei (Thalamus/Basal Ganglia) Disconnection ================", flush=True)
    enigma_raw = "https://raw.githubusercontent.com/MICA-MNI/ENIGMA/master/"
    sctx_fc_mat, sctx_fc_lbls = load_enigma_sctx_matrix(
        enigma_raw,
        "enigmatoolbox/datasets/matrices/hcp_connectivity/funcMatrix_sctx_schaefer_200.csv",
        "enigmatoolbox/datasets/matrices/hcp_connectivity/funcLabels_sctx_schaefer_200.csv",
        "enigma_sctx_fc_200"
    )
    sctx_sc_mat, sctx_sc_lbls = load_enigma_sctx_matrix(
        enigma_raw,
        "enigmatoolbox/datasets/matrices/hcp_connectivity/strucMatrix_sctx_schaefer_200.csv",
        "enigmatoolbox/datasets/matrices/hcp_connectivity/strucLabels_sctx_schaefer_200.csv",
        "enigma_sctx_sc_200"
    )
    print(f"  Loaded Subcortical HCP FC {sctx_fc_mat.shape} ({sctx_fc_lbls}) & SC {sctx_sc_mat.shape}", flush=True)

    # Compute patient-level subcortical disconnection loads (220 x 14)
    sctx_fc_pos = np.maximum(sctx_fc_mat, 0.0)
    sctx_fc_norm = sctx_fc_pos / np.maximum(sctx_fc_pos.sum(axis=0, keepdims=True), 1e-8)
    pat_sctx_fc = lesion_200 @ sctx_fc_norm

    sctx_sc_pos = np.maximum(sctx_sc_mat, 0.0)
    sctx_sc_norm = sctx_sc_pos / np.maximum(sctx_sc_pos.sum(axis=0, keepdims=True), 1e-8)
    pat_sctx_sc = lesion_200 @ sctx_sc_norm

    pd.DataFrame(pat_sctx_fc, index=cohort["participant_id"], columns=sctx_fc_lbls).to_csv(os.path.join(OUT_V3_DIR, "arc_subcortical_FC_disc.csv"))
    pd.DataFrame(pat_sctx_sc, index=cohort["participant_id"], columns=sctx_sc_lbls).to_csv(os.path.join(OUT_V3_DIR, "arc_subcortical_SC_disc.csv"))

    for mod_name, P_mat, lbls in [("Subcortical FC", pat_sctx_fc, sctx_fc_lbls), ("Subcortical SC", pat_sctx_sc, sctx_sc_lbls)]:
        t_s, p_s, _ = fit_ols_t_batch(P_mat, y_sev, C_full)
        t_n, p_n, _ = fit_ols_t_batch(P_mat[nf_mask], y_nf, C_full[nf_mask])
        _, fdr_s, _, _ = multipletests(p_s, method="fdr_bh")
        _, fdr_n, _, _ = multipletests(p_n, method="fdr_bh")
        sdf = pd.DataFrame({
            "nucleus": lbls,
            "sev_t_fulladj": np.round(t_s, 2),
            "sev_fdr": np.round(fdr_s, 4),
            "nf_t_fulladj": np.round(t_n, 2),
            "nf_fdr": np.round(fdr_n, 4),
        })
        sdf.to_csv(os.path.join(OUT_V3_DIR, f"{mod_name.lower().replace(' ', '_')}_rlsm.csv"), index=False)
        print(f"\n  --- {mod_name} Disconnection (Full-Adj, FDR<0.05: Sev={int((fdr_s<0.05).sum())}, NF={int((fdr_n<0.05).sum())}) ---", flush=True)
        print(sdf.sort_values("nf_t_fulladj", key=np.abs, ascending=False).to_string(index=False), flush=True)

    # Check CV gain with Subcortical + XTRACT + Cortical
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    y_nf_int = y_nf.astype(int)
    clf_base = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=np.logspace(-3, 2, 20), cv=5, max_iter=1000, scoring="roc_auc"))
    p_base = cross_val_predict(clf_base, C_full[nf_mask], y_nf_int, cv=skf, method="predict_proba")[:, 1]
    X_sctx_comb = np.column_stack([C_full, pat_sctx_fc, pat_sctx_sc])
    p_sctx = cross_val_predict(clf_base, X_sctx_comb[nf_mask], y_nf_int, cv=skf, method="predict_proba")[:, 1]
    X_all_clean = np.column_stack([C_full, X_xt, X_cort, pat_sctx_fc, pat_sctx_sc])
    p_all = cross_val_predict(clf_base, X_all_clean[nf_mask], y_nf_int, cv=skf, method="predict_proba")[:, 1]
    _, pv_sctx = paired_perm_test(y_nf_int, p_base, p_sctx, roc_auc_score, n_perm=5000)
    _, pv_all = paired_perm_test(y_nf_int, p_base, p_all, roc_auc_score, n_perm=5000)
    print(
        f"\n  [CV Check] Fluency AUC: Base={roc_auc_score(y_nf_int, p_base):.3f} | "
        f"+Subcortical={roc_auc_score(y_nf_int, p_sctx):.3f} (P={pv_sctx:.4f}) | "
        f"+XTRACT+Cortical+Subcortical={roc_auc_score(y_nf_int, p_all):.3f} (P={pv_all:.4f})",
        flush=True,
    )

    # =========================================================================
    # MODULE 2: Patient-Level Molecular Burden, Brain Resilience & Mediation
    # =========================================================================
    print("\n================ [2/5] Module 2: Patient-Level Molecular Burden, Brain Resilience & Mediation ================", flush=True)
    # 2A. Patient-level receptor-weighted FC-LNM burden & local Micro/Endo lesion burden
    rec_names = list(rec_df.columns)
    R_z200 = zscore_cols(rec_df.to_numpy(dtype=np.float64))  # (200, 19)
    # Patient-level normalized spatial alignment (cosine/z-weighted mean) between each patient's FC-LNM and each PET receptor
    fc_pat_z = np.apply_along_axis(zscore_1d, 1, disc_fc)  # (220, 200)
    pat_rec_fc_align = (fc_pat_z @ R_z200) / 200.0  # (220, 19): spatial correlation of each patient's disconnectome with each receptor!

    # Patient-level Microglia & Endothelial exclusive expression weighted lesion load on LH-100
    ahba = pd.read_csv(AHBA_LH_CSV, index_col=0)
    ahba.index = ahba.index.astype(int)
    ahba = ahba.sort_index()
    X_ahba_z = zscore_cols(ahba.to_numpy(dtype=np.float64))
    genes = list(ahba.columns)
    g2i = {g: i for i, g in enumerate(genes)}
    ct_df = pd.read_csv(CELLTYPE_CSV)
    ct_df = ct_df[ct_df["in_ahba_15633"].astype(bool)]
    micro_set = set(ct_df.loc[ct_df["cell_type"] == "Micro", "gene_symbol"])
    endo_set = set(ct_df.loc[ct_df["cell_type"] == "Endo", "gene_symbol"])
    micro_idx = [g2i[g] for g in (micro_set - endo_set) if g in g2i]
    endo_idx = [g2i[g] for g in (endo_set - micro_set) if g in g2i]
    micro_map_lh100 = zscore_1d(np.mean(X_ahba_z[:, micro_idx], axis=1))
    endo_map_lh100 = zscore_1d(np.mean(X_ahba_z[:, endo_idx], axis=1))

    lh_lesion_z = np.apply_along_axis(zscore_1d, 1, lesion_200[:, :100])
    pat_micro_align = (lh_lesion_z @ micro_map_lh100) / 100.0
    pat_endo_align = (lh_lesion_z @ endo_map_lh100) / 100.0

    # Combine all 21 patient-level molecular biomarkers and test independent association with Severity & Fluency (controlling for Volume+Age+Sex+Days!)
    mol_mat = np.column_stack([pat_rec_fc_align, pat_micro_align, pat_endo_align])
    mol_names = [f"Pat_FC_{rn}" for rn in rec_names] + ["Pat_Lesion_Microglia", "Pat_Lesion_Endothelial"]
    pd.DataFrame(mol_mat, index=cohort["participant_id"], columns=mol_names).to_csv(os.path.join(OUT_V3_DIR, "patient_level_molecular_biomarkers.csv"))

    t_ms, p_ms, r_ms = fit_ols_t_batch(mol_mat, y_sev, C_full)
    t_mn, p_mn, r_mn = fit_ols_t_batch(mol_mat[nf_mask], y_nf, C_full[nf_mask])
    _, fdr_ms, _, _ = multipletests(p_ms, method="fdr_bh")
    _, fdr_mn, _, _ = multipletests(p_mn, method="fdr_bh")
    mol_res = pd.DataFrame({
        "patient_biomarker": mol_names,
        "sev_partial_r": np.round(r_ms, 3),
        "sev_t_fulladj": np.round(t_ms, 2),
        "sev_fdr": np.round(fdr_ms, 4),
        "nf_partial_r": np.round(r_mn, 3),
        "nf_t_fulladj": np.round(t_mn, 2),
        "nf_fdr": np.round(fdr_mn, 4),
    })
    mol_res.to_csv(os.path.join(OUT_V3_DIR, "patient_level_molecular_associations.csv"), index=False)
    print(f"  [2A] Patient-Level Molecular Alignment (N=220, Vol+Demo Adj) | FDR<0.05: Sev={int((fdr_ms<0.05).sum())}/21, NF={int((fdr_mn<0.05).sum())}/21", flush=True)
    print(mol_res.sort_values("sev_t_fulladj", key=np.abs, ascending=False).head(10).to_string(index=False), flush=True)
    print("  (Top patient-level biomarkers for Fluency):", flush=True)
    print(mol_res.sort_values("nf_t_fulladj", key=np.abs, ascending=False).head(6).to_string(index=False), flush=True)

    # 2B. Brain Resilience Phenotype (Actual WAB-AQ minus predicted WAB-AQ from Volume + Age + Sex + Days)
    X_res_cov = sm.add_constant(C_full, has_constant="add")
    res_ols = sm.OLS(y_aq, X_res_cov).fit()
    resilience = res_ols.resid  # Positive = unexpectedly preserved language (High Resilience); Negative = High Vulnerability
    cohort_res = cohort[["participant_id", "wab_aq", "wab_type", "mni_lesion_ml"]].copy()
    cohort_res["predicted_aq_from_vol_demo"] = np.round(res_ols.fittedvalues, 2)
    cohort_res["resilience_score"] = np.round(resilience, 2)
    cohort_res["resilience_group"] = np.where(resilience >= np.percentile(resilience, 75), "High_Resilience_Q4",
                                     np.where(resilience <= np.percentile(resilience, 25), "High_Vulnerability_Q1", "Intermediate"))
    cohort_res.to_csv(os.path.join(OUT_V3_DIR, "patient_resilience_scores.csv"), index=False)

    # What tracts, subcortical nuclei, and patient-level receptors explain Resilience?
    t_r_xt, p_r_xt, _ = fit_ols_t_batch(X_xt, resilience, C_full)
    _, fdr_r_xt, _, _ = multipletests(p_r_xt, method="fdr_bh")
    t_r_mol, p_r_mol, r_r_mol = fit_ols_t_batch(mol_mat, resilience, C_full)
    _, fdr_r_mol, _, _ = multipletests(p_r_mol, method="fdr_bh")
    print(f"\n  [2B] Brain Resilience (Unexpected Language Preservation, SD={np.std(resilience):.1f} AQ pts):", flush=True)
    xt_resil = pd.DataFrame({"tract": lh_xt_cols, "resil_t": np.round(t_r_xt, 2), "resil_fdr": np.round(fdr_r_xt, 4)}).sort_values("resil_t")
    print("  Tracts whose SPARING predicts High Resilience (negative t = damage causes vulnerability):", flush=True)
    print(xt_resil.head(5).to_string(index=False), flush=True)
    mol_resil = pd.DataFrame({"biomarker": mol_names, "resil_r": np.round(r_r_mol, 3), "resil_t": np.round(t_r_mol, 2), "resil_fdr": np.round(fdr_r_mol, 4)}).sort_values("resil_t", key=np.abs, ascending=False)
    print("  Top Patient-Level Molecular Correlates of Language Resilience:", flush=True)
    print(mol_resil.head(6).to_string(index=False), flush=True)

    # 2C. Structure -> Function -> Clinical Mediation Analysis (5,000 bootstrap)
    print("\n  [2C] Structural Tract -> Bilateral DMN Functional Disconnection -> Fluency Mediation (5,000 Boot, Full-Adj):", flush=True)
    dmn_sig_idx = fc_nf_200_tbl.index[(fc_nf_200_tbl["fdr_fulladj"] < 0.05) & (fc_nf_200_tbl["label"].str.contains("Default"))].to_numpy()
    pat_dmn_fc = np.mean(disc_fc[:, dmn_sig_idx], axis=1)
    pat_rh_dmn_fc = np.mean(disc_fc[:, dmn_sig_idx[dmn_sig_idx >= 100]], axis=1)

    med_rows = []
    for tract_col in ["Superior Longitudinal Fasciculus 3 L", "Frontal Aslant Tract L", "Arcuate Fasciculus L", "Superior Longitudinal Fasciculus 2 L"]:
        if tract_col in xt_df.columns:
            x_tr = xt_df[tract_col].to_numpy(dtype=np.float64)[nf_mask]
            m_dmn = pat_dmn_fc[nf_mask]
            m_rhdmn = pat_rh_dmn_fc[nf_mask]
            res_bil = bootstrap_mediation(x_tr, m_dmn, y_nf, C_full[nf_mask], n_boot=5000)
            res_rh = bootstrap_mediation(x_tr, m_rhdmn, y_nf, C_full[nf_mask], n_boot=5000)
            med_rows.append({"tract": tract_col, "mediator": "Bilateral_DMN_FC", **{k: round(v, 4) for k, v in res_bil.items()}})
            med_rows.append({"tract": tract_col, "mediator": "Contralesional_RH_DMN_FC", **{k: round(v, 4) for k, v in res_rh.items()}})
    med_df = pd.DataFrame(med_rows)
    med_df.to_csv(os.path.join(OUT_V3_DIR, "mediation_tract_dmn_fluency.csv"), index=False)
    print(med_df[["tract", "mediator", "total_c", "direct_c_prime", "indirect_ab", "ci_lo", "ci_hi", "p_boot", "prop_med_pct"]].to_string(index=False), flush=True)

    # =========================================================================
    # MODULE 3B & 3C: 5 Clinical Aphasia Subtypes & Unsupervised Data-Driven Biotypes
    # =========================================================================
    print("\n================ [3/5] Module 3B/3C: 5-Subtype Multi-Scale Fingerprints & Data-Driven Biotypes ================", flush=True)
    subtypes = ["Global", "Broca", "Conduction", "Wernicke", "Anomic"]
    sub_fingerprints = []
    sub_rec_matrix = pd.DataFrame(index=rec_names, columns=subtypes, dtype=float)

    for st in subtypes:
        y_st = (cohort["wab_type"] == st).astype(float).to_numpy()
        n_st = int(y_st.sum())
        # Tract profile (full-adj)
        t_st_xt, _, _ = fit_ols_t_batch(X_xt, y_st, C_full)
        top_tr_i = int(np.argmax(t_st_xt))
        # FC-LNM 200 profile (full-adj)
        t_st_fc, _, _ = fit_ols_t_batch(disc_fc, y_st, C_full)
        # Receptor correlation on LH-100 FC-LNM
        r_recs = [float(pearsonr(t_st_fc[:100], R_z200[:100, j])[0]) for j in range(len(rec_names))]
        sub_rec_matrix[st] = r_recs
        top_rec_i = int(np.argmax(np.abs(r_recs)))
        # Patient-level mean lesion volume & AQ
        sub_c = cohort[cohort["wab_type"] == st]
        sub_fingerprints.append({
            "subtype": st,
            "n": n_st,
            "med_AQ": round(float(sub_c["wab_aq"].median()), 1),
            "med_Vol_mL": round(float(sub_c["mni_lesion_ml"].median()), 1),
            "top_XTRACT_tract": f"{lh_xt_cols[top_tr_i]} (t={t_st_xt[top_tr_i]:+.2f})",
            "top_LH100_receptor": f"{rec_names[top_rec_i]} (r={r_recs[top_rec_i]:+.2f})",
        })

    fp_df = pd.DataFrame(sub_fingerprints)
    fp_df.to_csv(os.path.join(OUT_V3_DIR, "five_subtypes_multiscale_fingerprints.csv"), index=False)
    sub_rec_matrix.to_csv(os.path.join(OUT_V3_DIR, "five_subtypes_19receptor_profiles.csv"))
    print("  [3B] 5 Clinical Aphasia Subtypes Multi-Scale Fingerprints:", flush=True)
    print(fp_df.to_string(index=False), flush=True)

    # Unsupervised Data-Driven Biotypes on aphasic patients (N=192 with known fluency/aphasia)
    print("\n  [3C] Unsupervised Data-Driven Biotypes (K=2..5 on Multimodal Structural+Subcortical Disconnection, N=192):", flush=True)
    X_bio_raw = np.column_stack([X_xt, X_cort, pat_sctx_fc, pat_sctx_sc])[nf_mask]
    # Also test volume-residualized anatomical topology clustering (pure topological biotypes independent of lesion size!)
    X_bio_std = StandardScaler().fit_transform(X_bio_raw)
    X_bio_topo = StandardScaler().fit_transform(np.column_stack([residualize_1d(X_bio_raw[:, j], vol[nf_mask][:, None]) for j in range(X_bio_raw.shape[1])]))

    y_aq_aph = y_aq[nf_mask]
    y_nf_aph = y_nf
    wab_aph = cohort.loc[nf_mask, "wab_type"].astype(str).to_numpy()
    vol_aph = vol[nf_mask]

    # Benchmark: Variance in WAB-AQ explained by traditional WAB-type (6 classes) vs KMeans biotypes
    def eta_sq(groups, values):
        grand = np.mean(values)
        ss_tot = np.sum((values - grand) ** 2)
        ss_bet = sum(len(values[groups == g]) * (np.mean(values[groups == g]) - grand) ** 2 for g in np.unique(groups))
        return ss_bet / max(ss_tot, 1e-12)

    # Volume-adjusted AQ residual for pure topological comparison
    aq_vol_resid = residualize_1d(y_aq_aph, C_full[nf_mask])
    print(f"  [Reference: Clinical WAB-type (6 classes)] WAB-AQ Eta2={eta_sq(wab_aph, y_aq_aph)*100:.1f}% | Vol-Adj AQ Eta2={eta_sq(wab_aph, aq_vol_resid)*100:.1f}%", flush=True)

    bio_rows = []
    best_labels_raw = None
    best_labels_topo = None
    for space_nm, Xb in [("Anatomical_Multimodal", X_bio_std), ("Pure_Topology_VolResid", X_bio_topo)]:
        for k_cl in [2, 3, 4, 5]:
            km = KMeans(n_clusters=k_cl, n_init=50, random_state=42).fit(Xb)
            lbl = km.labels_
            sil = silhouette_score(Xb, lbl)
            ari_nf = adjusted_rand_score(y_nf_aph.astype(int), lbl)
            ari_wab = adjusted_rand_score(wab_aph, lbl)
            e2_aq = eta_sq(lbl, y_aq_aph) * 100.0
            e2_res = eta_sq(lbl, aq_vol_resid) * 100.0
            _, p_aq = kruskal(*[y_aq_aph[lbl == c] for c in range(k_cl)])
            _, p_res = kruskal(*[aq_vol_resid[lbl == c] for c in range(k_cl)])
            bio_rows.append({
                "space": space_nm, "K": k_cl, "silhouette": round(sil, 3),
                "ARI_vs_Fluency": round(ari_nf, 3), "ARI_vs_WAB": round(ari_wab, 3),
                "AQ_Eta2%": round(e2_aq, 1), "AQ_P": f"{p_aq:.2e}",
                "VolAdjAQ_Eta2%": round(e2_res, 1), "VolAdjAQ_P": f"{p_res:.3f}",
            })
            if space_nm == "Anatomical_Multimodal" and k_cl == 3:
                best_labels_raw = lbl
            if space_nm == "Pure_Topology_VolResid" and k_cl == 3:
                best_labels_topo = lbl

    bio_df = pd.DataFrame(bio_rows)
    bio_df.to_csv(os.path.join(OUT_V3_DIR, "unsupervised_biotypes_benchmark.csv"), index=False)
    print(bio_df.to_string(index=False), flush=True)

    # Characterize the K=3 Pure Topological Biotypes
    if best_labels_topo is not None:
        bt_df = cohort.loc[nf_mask, ["participant_id", "wab_aq", "wab_type", "is_nonfluent", "mni_lesion_ml"]].copy()
        bt_df["biotype_raw_K3"] = best_labels_raw
        bt_df["biotype_topo_K3"] = best_labels_topo
        bt_df.to_csv(os.path.join(OUT_V3_DIR, "patient_biotype_assignments_K3.csv"), index=False)
        print("\n  --- K=3 Anatomical Biotypes Clinical Profile (N=192) ---", flush=True)
        for c in range(3):
            sub = bt_df[bt_df["biotype_raw_K3"] == c]
            print(f"    Biotype {c+1} (n={len(sub):2d}): Med AQ={sub['wab_aq'].median():4.1f} | Med Vol={sub['mni_lesion_ml'].median():5.1f} mL | Non-Fluent={sub['is_nonfluent'].mean()*100:4.1f}% | Top WAB={sub['wab_type'].value_counts().head(2).to_dict()}", flush=True)

    # =========================================================================
    # MODULE 4: Multi-Scale Brain Architecture (BigBrain Histology + MEG + Neurosynth)
    # =========================================================================
    print("\n================ [4/5] Module 4: Fetching & Decoding Multi-Scale Brain Maps (BigBrain / MEG / Neurosynth) ================", flush=True)
    # 4A. Fetch BigBrain histological gradient (Schaefer 200) from MICA-MNI/ENIGMA
    bb_path = os.path.join(MS_DIR, "bb_gradient_schaefer_200.csv")
    bb_ok = False
    try:
        download_file(enigma_raw + "enigmatoolbox/histology/bb_gradient_schaefer_200.csv", bb_path)
        bb_raw = pd.read_csv(bb_path, header=None)
        try:
            float(bb_raw.iloc[0, 0])
            bb_arr = bb_raw.to_numpy(dtype=np.float64)
        except ValueError:
            bb_arr = pd.read_csv(bb_path).to_numpy(dtype=np.float64)
        if bb_arr.shape[0] != 200 and bb_arr.shape[1] == 200:
            bb_arr = bb_arr.T
        print(f"  [OK] BigBrain histological gradient loaded: shape={bb_arr.shape}", flush=True)
        bb_ok = (bb_arr.shape[0] == 200)
    except Exception as e:
        print(f"  [WARN] BigBrain load failed: {e}", flush=True)

    # 4B. Inspect & fetch Hansen MEG & Neurosynth repositories at scale200 if available
    extra_maps_200 = {}
    if bb_ok:
        for gi in range(min(bb_arr.shape[1], 3)):
            extra_maps_200[f"BigBrain_Histology_G{gi+1}"] = bb_arr[:, gi]

    # Also compute HCP Functional Connectivity Principal Gradient (Margulies G1: Sensory-Motor -> Transmodal DMN!) directly from our 200x200 HCP FC matrix!
    fc_200 = np.load(os.path.join(CONN_DIR, "enigma_hcp_fc_schaefer200.npy"))
    # Standard diffusion map embedding / cosine affinity on top 10% rows
    fc_thr = fc_200.copy()
    for i in range(200):
        thr = np.percentile(fc_thr[i, :], 90)
        fc_thr[i, fc_thr[i, :] < thr] = 0.0
    norms = np.maximum(np.linalg.norm(fc_thr, axis=1, keepdims=True), 1e-12)
    aff = (fc_thr @ fc_thr.T) / (norms @ norms.T)
    aff = np.clip(aff, 0.0, 1.0)
    d_inv_sqrt = np.diag(1.0 / np.sqrt(np.maximum(aff.sum(axis=1), 1e-12)))
    L_sym = d_inv_sqrt @ aff @ d_inv_sqrt
    evals, evecs = np.linalg.eigh(L_sym)
    idx_desc = np.argsort(evals)[::-1]
    fc_g1 = evecs[:, idx_desc[1]]  # Principal functional gradient (Sensory -> DMN)
    fc_g2 = evecs[:, idx_desc[2]]  # Secondary functional gradient (Visual -> SomMot)
    # Orient G1 so Default Mode Network is positive
    dmn_mask_200 = info200["label"].str.contains("Default").to_numpy()
    if np.mean(fc_g1[dmn_mask_200]) < 0:
        fc_g1 = -fc_g1
    extra_maps_200["HCP_FuncGradient_G1_SensToDMN"] = fc_g1
    extra_maps_200["HCP_FuncGradient_G2_VisToSomMot"] = fc_g2

    # Check Hansen MEG & Neurosynth folders on GitHub
    for folder in ["data/MEG", "data/neurosynth"]:
        try:
            r = requests.get(f"https://api.github.com/repos/netneurolab/hansen_receptors/contents/{folder}?ref=main", headers=HEADERS, timeout=25)
            if r.status_code == 200:
                items = [x["name"] for x in r.json() if isinstance(x, dict)]
                print(f"  GitHub hansen_receptors/{folder}: {items[:12]}", flush=True)
        except Exception:
            pass

    # Compute FC-MCA residualized maps + Resilience FC-LNM map (200 parcels)
    fc_pos = np.maximum(fc_200, 0.0)
    np.fill_diagonal(fc_pos, 0.0)
    fc_norm = fc_pos / np.maximum(fc_pos.sum(axis=0, keepdims=True), 1e-8)
    fc_mca = lesion_200.mean(axis=0) @ fc_norm
    fc_sev_res = residualize_1d(d200_df["FC_LNM_sev_fulladj (200)"].to_numpy(), fc_mca[:, None])
    fc_nf_res = residualize_1d(d200_df["FC_LNM_nf_fulladj (200)"].to_numpy(), fc_mca[:, None])
    t_resil_fc, _, _ = fit_ols_t_batch(disc_fc, resilience, C_full)

    # Decode against BigBrain & Functional Gradients (5,000 MSR spatial nulls, LH-100 & RH-100 separately)
    print("\n================ [5/5] Multi-Scale Hierarchy Decoding (BigBrain Histology & Functional Gradients, 5000 MSR) ================", flush=True)
    rng = np.random.default_rng(2026)
    n_perm = 5000
    hier_rows = []

    target_maps_lh = [
        ("FC_MCA_NegCtrl_LH100", fc_mca[:100]),
        ("FC_Sev_fulladj_LH100", d200_df["FC_LNM_sev_fulladj (200)"].to_numpy()[:100]),
        ("FC_Sev_residMCA_LH100", fc_sev_res[:100]),
        ("FC_NF_fulladj_LH100", d200_df["FC_LNM_nf_fulladj (200)"].to_numpy()[:100]),
        ("FC_NF_residMCA_LH100", fc_nf_res[:100]),
        ("FC_Resilience_LH100", t_resil_fc[:100]),
    ]

    for tname, yv in target_maps_lh:
        y_z = zscore_1d(yv)
        Y_null = generate_msr_nulls(y_z, dist_lh, n_perm, rng)
        for mname, mvec in extra_maps_200.items():
            mz = zscore_1d(mvec[:100])
            r_obs = float(np.mean(y_z * mz))
            r_null = np.mean(Y_null * mz[:, None], axis=0)
            mu, sd = float(np.mean(r_null)), max(float(np.std(r_null)), 1e-12)
            z_sp = (r_obs - mu) / sd
            p_sp = float((1 + np.sum(np.abs(r_null - mu) >= abs(r_obs - mu))) / (n_perm + 1))
            hier_rows.append({
                "aphasia_map": tname,
                "reference_axis": mname,
                "pearson_r": round(r_obs, 3),
                "z_spatial": round(z_sp, 2),
                "p_spatial": round(p_sp, 4),
            })

    hier_df = pd.DataFrame(hier_rows)
    hier_df.to_csv(os.path.join(OUT_V3_DIR, "multiscale_hierarchy_decoding_lh100.csv"), index=False)
    print(hier_df.to_string(index=False), flush=True)
    print(f"\n[ALL DONE] Script 19 completed in {time.time() - t0:.1f}s -> {OUT_V3_DIR}", flush=True)


if __name__ == "__main__":
    main()