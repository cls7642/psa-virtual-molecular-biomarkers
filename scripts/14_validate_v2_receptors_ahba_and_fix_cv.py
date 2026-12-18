import os
import re
import warnings
import numpy as np
import pandas as pd
import nibabel as nib
from scipy.stats import pearsonr, t as t_dist
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV, LogisticRegressionCV
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, r2_score
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

BASE_DIR = os.environ.get("PSA_PROJECT_DIR", ".")
OUT_V2_DIR = os.path.join(BASE_DIR, "outputs", "upgrade_v2")
SCHAEFER_2MM_PATH = os.path.join(
    BASE_DIR, "ref_data", "atlas", "schaefer_2018",
    "Schaefer200_dummy"
)
SCHAEFER_2MM_PATH = os.path.join(
    BASE_DIR, "ref_data", "atlas", "schaefer_2018",
    "Schaefer2018_200Parcels_7Networks_order_FSLMNI152_2mm.nii.gz"
)
SCHAEFER_INFO_CSV = os.path.join(BASE_DIR, "ref_data", "atlas", "schaefer200_info.csv")
COHORT_CSV = os.path.join(BASE_DIR, "outputs", "lsm", "arc_qc_cohort.csv")
JHU_LOAD_CSV = os.path.join(BASE_DIR, "outputs", "lsm", "arc_jhu20_tract_load.csv")
RLSM_ROI_CSV = os.path.join(BASE_DIR, "outputs", "lsm", "rlsm_lh100_results.csv")
CONN_DIR = os.path.join(BASE_DIR, "ref_data", "connectome")
AHBA_LH_CSV = os.path.join(BASE_DIR, "outputs", "ahba_schaefer200_LH100.csv")
CELLTYPE_CSV = os.path.join(BASE_DIR, "ref_data", "gene_sets", "celltypes_7class_AHBA15633.csv")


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


def compute_morans_i(y_z, W):
    n = len(y_z)
    return float((n / np.sum(W)) * (y_z @ W @ y_z) / max(float(y_z @ y_z), 1e-12))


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
    Y_null = zscore_cols(eigvecs @ (proj[:, None] * signs))
    return Y_null, compute_morans_i(y_z, W)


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
    return t_vals, p_vals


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


def decode_receptors_strict(map_name, y_vec, X_rec, dist_sub, rec_names, n_perm, rng):
    k = len(y_vec)
    y_z = zscore_1d(y_vec)
    X_z = zscore_cols(X_rec)
    Y_null, mi = generate_msr_nulls(y_z, dist_sub, n_perm, rng)

    r_obs = (X_z.T @ y_z) / float(k)
    R_null = (X_z.T @ Y_null) / float(k)
    mu = np.mean(R_null, axis=1)
    sd = np.maximum(np.std(R_null, axis=1), 1e-12)
    z_sp = (r_obs - mu) / sd
    p_sp = (1.0 + np.sum(np.abs(R_null - mu[:, None]) >= np.abs(r_obs - mu)[:, None], axis=1)) / float(n_perm + 1)
    _, fdr_sp, _, _ = multipletests(p_sp, method="fdr_bh")

    Q, _ = np.linalg.qr(X_z)
    r2_obs = float(np.sum((Q.T @ y_z) ** 2) / float(k))
    r2_null = np.sum((Q.T @ Y_null) ** 2, axis=0) / float(k)
    p_r2 = float((1 + np.sum(r2_null >= r2_obs)) / (n_perm + 1))
    z_r2 = float((r2_obs - np.mean(r2_null)) / max(np.std(r2_null), 1e-12))

    w_obs = r_obs / max(np.linalg.norm(r_obs), 1e-12)
    t1_z = zscore_1d(X_z @ w_obs)
    pls1_r2 = float(np.corrcoef(t1_z, y_z)[0, 1]) ** 2
    W_null = R_null / np.maximum(np.linalg.norm(R_null, axis=0, keepdims=True), 1e-12)
    T1_null_z = zscore_cols(X_z @ W_null)
    pls1_r2_null = (np.sum(T1_null_z * Y_null, axis=0) / float(k)) ** 2
    p_pls1 = float((1 + np.sum(pls1_r2_null >= pls1_r2)) / (n_perm + 1))

    tbl = pd.DataFrame({
        "receptor": rec_names,
        "r_obs": r_obs,
        "z_sp": z_sp,
        "p_sp": p_sp,
        "fdr_sp": fdr_sp,
    }).sort_values("z_sp", key=np.abs, ascending=False).reset_index(drop=True)

    sig = tbl[tbl["fdr_sp"] < 0.05]
    top_str = ", ".join([f"{r['receptor']}({r['r_obs']:+.2f},fdr={r['fdr_sp']:.3f})" for _, r in tbl.head(4).iterrows()])
    return {
        "map_name": map_name,
        "n": k,
        "morans_I": round(mi, 3),
        "R2%": round(r2_obs * 100, 1),
        "R2_P_sp": round(p_r2, 4),
        "PLS1_R2%": round(pls1_r2 * 100, 1),
        "PLS1_P_sp": round(p_pls1, 4),
        "n_FDR05": int(len(sig)),
        "top_receptors": top_str,
    }, tbl


def main():
    # Load geometry & core tables
    sch_img = nib.load(SCHAEFER_2MM_PATH)
    sch_data = np.rint(sch_img.get_fdata()).astype(np.int32)
    info200 = pd.read_csv(SCHAEFER_INFO_CSV).sort_values("id").reset_index(drop=True)
    coords_200 = np.zeros((200, 3), dtype=np.float64)
    for i, r in info200.iterrows():
        ijk = np.argwhere(sch_data == int(r["id"]))
        coords_200[i, :] = nib.affines.apply_affine(sch_img.affine, ijk).mean(axis=0)
    dist_200 = np.sqrt(np.sum((coords_200[:, None, :] - coords_200[None, :, :]) ** 2, axis=-1))
    dist_lh = dist_200[:100, :100]
    dist_rh = dist_200[100:, 100:]

    cohort = pd.read_csv(COHORT_CSV)
    rec_df = pd.read_csv(os.path.join(OUT_V2_DIR, "hansen19_receptors_schaefer200_aligned.csv"), index_col=0)
    rec_names = list(rec_df.columns)
    X_rec_200 = rec_df.to_numpy(dtype=np.float64)

    lesion_200 = pd.read_csv(os.path.join(OUT_V2_DIR, "arc_schaefer200_lesion_load.csv"), index_col=0).reindex(cohort["participant_id"]).to_numpy(dtype=np.float64)
    disc_sc = pd.read_csv(os.path.join(OUT_V2_DIR, "arc_schaefer200_SC_disconnectome.csv"), index_col=0).reindex(cohort["participant_id"]).to_numpy(dtype=np.float64)
    disc_fc = pd.read_csv(os.path.join(OUT_V2_DIR, "arc_schaefer200_FC_lnm.csv"), index_col=0).reindex(cohort["participant_id"]).to_numpy(dtype=np.float64)
    xt_df = pd.read_csv(os.path.join(OUT_V2_DIR, "arc_xtract42_tract_load.csv"), index_col=0).reindex(cohort["participant_id"])
    jhu_df = pd.read_csv(JHU_LOAD_CSV, index_col=0).reindex(cohort["participant_id"])
    roi_lh = pd.read_csv(RLSM_ROI_CSV).sort_values("id").reset_index(drop=True)
    d200_df = pd.read_csv(os.path.join(OUT_V2_DIR, "wholebrain200_disconnectome_maps.csv"))

    # Covariates & targets
    vol = pd.to_numeric(cohort["mni_lesion_ml"], errors="coerce").to_numpy(dtype=np.float64)
    age = pd.to_numeric(cohort["age_at_stroke"], errors="coerce")
    age = age.fillna(age.median()).to_numpy(dtype=np.float64)
    sex = cohort["sex"].astype(str).str.strip().str.upper().map({"M": 1.0, "F": 0.0}).fillna(1.0).to_numpy(dtype=np.float64)
    days = np.log1p(np.clip(pd.to_numeric(cohort["wab_days"], errors="coerce").fillna(cohort["wab_days"].median()), 0, None)).to_numpy(dtype=np.float64)
    C_full = np.column_stack([vol, age, sex, days])
    y_sev = cohort["aphasia_severity"].to_numpy(dtype=np.float64)
    nf_mask = cohort["is_nonfluent"].notna().to_numpy()
    y_nf = cohort.loc[nf_mask, "is_nonfluent"].to_numpy(dtype=int)

    # =========================================================================
    # [1/4] Fix XTRACT near-zero-variance bug & re-run clean leak-free 10-fold CV
    # =========================================================================
    print("\n================ [1/4] Clean Leak-Free 10-Fold CV (Filtering Sparse XTRACT Tracts >=5% Incidence) ================", flush=True)
    lh_xt_cols = [c for c in xt_df.columns if c.endswith(" L")]
    xt_lh_all = xt_df[lh_xt_cols]
    # Keep LH XTRACT tracts with >=5% load in at least 11 subjects (same 5% rule as cortical ROIs)
    valid_xt_cols = [c for c in lh_xt_cols if (xt_lh_all[c] >= 0.05).sum() >= 11]
    dropped_xt = [c for c in lh_xt_cols if c not in valid_xt_cols]
    print(f"  XTRACT LH tracts kept: {len(valid_xt_cols)}/{len(lh_xt_cols)} | Dropped near-empty tracts ({len(dropped_xt)}): {dropped_xt}", flush=True)

    X_xt = xt_df[valid_xt_cols].to_numpy(dtype=np.float64)
    X_jhu = jhu_df[[c for c in jhu_df.columns if c.endswith(" L")]].to_numpy(dtype=np.float64)
    cov_mask = roi_lh["sufficient_coverage"].astype(bool).to_numpy()
    X_cort = lesion_200[:, :100][:, cov_mask]

    models = [
        ("1. Demo + Volume [Baseline]", C_full),
        ("2. Demo + Vol + JHU-9 Tracts", np.column_stack([C_full, X_jhu])),
        (f"3. Demo + Vol + XTRACT-{len(valid_xt_cols)} Tracts", np.column_stack([C_full, X_xt])),
        ("4. Demo + Vol + LH-89 Cortical", np.column_stack([C_full, X_cort])),
        ("5. Demo + Vol + XTRACT + Cortical", np.column_stack([C_full, X_xt, X_cort])),
        ("6. Demo + Vol + SC+FC Disconnectome", np.column_stack([C_full, disc_sc, disc_fc])),
        ("7. Full Multimodal (All Clean)", np.column_stack([C_full, X_xt, X_cort, disc_sc, disc_fc])),
    ]

    kf = KFold(n_splits=10, shuffle=True, random_state=42)
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    alphas = np.logspace(0, 5, 40)

    print("  [Task A: Aphasia Severity (100 - WAB_AQ, N=220)]", flush=True)
    base_p = None
    for nm, Xm in models:
        pipe = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
        preds = cross_val_predict(pipe, Xm, y_sev, cv=kf)
        r_v, _ = pearsonr(y_sev, preds)
        r2_v = r2_score(y_sev, preds)
        if base_p is None:
            base_p = preds
            ps = "(ref)"
        else:
            d, pv = paired_perm_test(y_sev, base_p, preds, r2_score, n_perm=5000)
            ps = f"dR2={d*100:+.1f}%, P_perm={pv:.4f}"
        print(f"    {nm:38s} | k={Xm.shape[1]:3d} | OOF r={r_v:.3f} | OOF R2={r2_v*100:5.1f}% | {ps}", flush=True)

    print(f"\n  [Task B: Non-Fluent vs Fluent Classification (N={len(y_nf)})]", flush=True)
    base_pr = None
    for nm, Xm in models:
        pipe = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=np.logspace(-3, 2, 20), cv=5, max_iter=1000, scoring="roc_auc"))
        probs = cross_val_predict(pipe, Xm[nf_mask], y_nf, cv=skf, method="predict_proba")[:, 1]
        auc_v = roc_auc_score(y_nf, probs)
        acc_v = float(np.mean((probs >= 0.5).astype(int) == y_nf))
        if base_pr is None:
            base_pr = probs
            ps = "(ref)"
        else:
            d, pv = paired_perm_test(y_nf, base_pr, probs, roc_auc_score, n_perm=5000)
            ps = f"dAUC={d:+.3f}, P_perm={pv:.4f}"
        print(f"    {nm:38s} | k={Xm.shape[1]:3d} | OOF AUC={auc_v:.3f} | Acc={acc_v*100:5.1f}% | {ps}", flush=True)

    # =========================================================================
    # [2/4] Inspect the 32 FDR-Significant Bilateral FC-LNM Parcels (incl. 17 RH)
    # =========================================================================
    print("\n================ [2/4] Anatomy of Significant Bilateral FC-LNM Disconnection (NF vs F, Full-Adj) ================", flush=True)
    t_fc_nf, p_fc_nf = fit_ols_t_batch(disc_fc[nf_mask], y_nf.astype(float), C_full[nf_mask])
    _, fdr_fc_nf, _, _ = multipletests(p_fc_nf, method="fdr_bh")
    fc_nf_tbl = info200[["id", "label", "hemisphere"]].copy()
    fc_nf_tbl["t_fulladj"] = np.round(t_fc_nf, 2)
    fc_nf_tbl["p_fulladj"] = p_fc_nf
    fc_nf_tbl["fdr_fulladj"] = np.round(fdr_fc_nf, 4)
    fc_nf_tbl.to_csv(os.path.join(OUT_V2_DIR, "fc_lnm_nf_fulladj_200parcels.csv"), index=False)

    sig_fc = fc_nf_tbl[fc_nf_tbl["fdr_fulladj"] < 0.05].sort_values("t_fulladj", key=np.abs, ascending=False)
    print(f"  Total FDR<0.05 parcels: {len(sig_fc)} (LH: {int((sig_fc['hemisphere']=='L').sum())}, RH: {int((sig_fc['hemisphere']=='R').sum())})", flush=True)
    print("  --- Top 10 Left-Hemisphere FC-LNM Parcels ---", flush=True)
    print(sig_fc[sig_fc["hemisphere"] == "L"].head(10)[["id", "label", "t_fulladj", "fdr_fulladj"]].to_string(index=False), flush=True)
    print("  --- Top 10 Contralesional Right-Hemisphere FC-LNM Parcels ---", flush=True)
    print(sig_fc[sig_fc["hemisphere"] == "R"].head(10)[["id", "label", "t_fulladj", "fdr_fulladj"]].to_string(index=False), flush=True)

    # =========================================================================
    # [3/4] Reviewer-Proof Hemispheric & Vascular-Control Validation of 19 PET Receptors
    # =========================================================================
    print("\n================ [3/4] Strict Hemispheric & MCA-Controlled Receptor Validation (5000 MSR Nulls) ================", flush=True)
    # Compute MCA vascular bias projected through HCP FC matrix
    fc_200 = np.load(os.path.join(CONN_DIR, "enigma_hcp_fc_schaefer200.npy"))
    fc_pos = np.maximum(fc_200, 0.0)
    np.fill_diagonal(fc_pos, 0.0)
    fc_norm = fc_pos / np.maximum(fc_pos.sum(axis=0, keepdims=True), 1e-8)
    fc_mca_ctrl = lesion_200.mean(axis=0) @ fc_norm  # (200,)

    fc_sev = d200_df["FC_LNM_sev_fulladj (200)"].to_numpy(dtype=np.float64)
    fc_nf = d200_df["FC_LNM_nf_fulladj (200)"].to_numpy(dtype=np.float64)

    # Residualize FC-LNM symptom maps against FC-projected MCA vascular incidence
    fc_sev_resid_mca = residualize_1d(fc_sev, fc_mca_ctrl[:, None])
    fc_nf_resid_mca = residualize_1d(fc_nf, fc_mca_ctrl[:, None])

    print(f"  Correlation with FC-MCA bias: Sev r={pearsonr(fc_sev, fc_mca_ctrl)[0]:.3f} | NF r={pearsonr(fc_nf, fc_mca_ctrl)[0]:.3f}", flush=True)
    print(f"  LH-vs-RH homotopic symmetry of FC-LNM: Sev r={pearsonr(fc_sev[:100], fc_sev[100:])[0]:.3f} | NF r={pearsonr(fc_nf[:100], fc_nf[100:])[0]:.3f}", flush=True)

    rng = np.random.default_rng(777)
    n_perm = 5000
    val_tests = [
        ("FC_MCA_NegCtrl (LH-100)", fc_mca_ctrl[:100], X_rec_200[:100], dist_lh),
        ("FC_MCA_NegCtrl (RH-100)", fc_mca_ctrl[100:], X_rec_200[100:], dist_rh),
        ("FC_Sev_fulladj (LH-100)", fc_sev[:100], X_rec_200[:100], dist_lh),
        ("FC_Sev_fulladj (RH-100)", fc_sev[100:], X_rec_200[100:], dist_rh),
        ("FC_Sev_residMCA (LH-100)", fc_sev_resid_mca[:100], X_rec_200[:100], dist_lh),
        ("FC_Sev_residMCA (RH-100)", fc_sev_resid_mca[100:], X_rec_200[100:], dist_rh),
        ("FC_NF_fulladj (LH-100)", fc_nf[:100], X_rec_200[:100], dist_lh),
        ("FC_NF_fulladj (RH-100)", fc_nf[100:], X_rec_200[100:], dist_rh),
        ("FC_NF_residMCA (LH-100)", fc_nf_resid_mca[:100], X_rec_200[:100], dist_lh),
        ("FC_NF_residMCA (RH-100)", fc_nf_resid_mca[100:], X_rec_200[100:], dist_rh),
    ]

    val_rows = []
    for nm, yv, Xr, dm in val_tests:
        s, tbl = decode_receptors_strict(nm, yv, Xr, dm, rec_names, n_perm, rng)
        val_rows.append(s)
        safe = re.sub(r"[^A-Za-z0-9_]+", "_", nm)
        tbl.to_csv(os.path.join(OUT_V2_DIR, f"strict_rec_{safe}.csv"), index=False)

    val_df = pd.DataFrame(val_rows)
    val_df.to_csv(os.path.join(OUT_V2_DIR, "strict_hemispheric_receptor_validation.csv"), index=False)
    print(val_df.to_string(index=False), flush=True)

    # =========================================================================
    # [4/4] Decode Smooth Disconnectome Maps (LH-100) against AHBA 15,633 Genes & 7 Cell Types
    # =========================================================================
    print("\n================ [4/4] AHBA Transcriptomics & Relative Cell-Type Decoding of Disconnectomes (LH-100, 5000 MSR) ================", flush=True)
    ahba = pd.read_csv(AHBA_LH_CSV, index_col=0)
    ahba.index = ahba.index.astype(int)
    ahba = ahba.sort_index()
    X_ahba = zscore_cols(ahba.to_numpy(dtype=np.float64))
    genes = list(ahba.columns)
    gene_to_idx = {g: i for i, g in enumerate(genes)}

    ct_df = pd.read_csv(CELLTYPE_CSV)
    ct_df = ct_df[ct_df["in_ahba_15633"].astype(bool)]
    cell_idxs = {ct: np.array([gene_to_idx[g] for g in gdf["gene_symbol"] if g in gene_to_idx], dtype=int)
                 for ct, gdf in ct_df.groupby("cell_type")}

    sc_sev_lh = d200_df["SC_disc_sev_fulladj (200)"].to_numpy(dtype=np.float64)[:100]
    sc_nf_lh = d200_df["SC_disc_nf_fulladj (200)"].to_numpy(dtype=np.float64)[:100]

    ahba_targets = [
        ("FC_MCA_NegCtrl_LH100", fc_mca_ctrl[:100]),
        ("FC_Sev_fulladj_LH100", fc_sev[:100]),
        ("FC_Sev_residMCA_LH100", fc_sev_resid_mca[:100]),
        ("FC_NF_fulladj_LH100", fc_nf[:100]),
        ("FC_NF_residMCA_LH100", fc_nf_resid_mca[:100]),
        ("SC_Sev_fulladj_LH100", sc_sev_lh),
        ("SC_NF_fulladj_LH100", sc_nf_lh),
    ]

    ahba_rows = []
    for nm, yv in ahba_targets:
        y_z = zscore_1d(yv)
        Y_null, mi = generate_msr_nulls(y_z, dist_lh, n_perm, rng)
        r_obs = (X_ahba.T @ y_z) / 100.0
        R_null = (X_ahba.T @ Y_null) / 100.0

        # PLS1 spatial null
        w_obs = r_obs / np.linalg.norm(r_obs)
        t1_z = zscore_1d(X_ahba @ w_obs)
        pls1_r2 = float(np.corrcoef(t1_z, y_z)[0, 1]) ** 2
        W_null = R_null / np.maximum(np.linalg.norm(R_null, axis=0, keepdims=True), 1e-12)
        T1_null_z = zscore_cols(X_ahba @ W_null)
        pls1_r2_null = (np.sum(T1_null_z * Y_null, axis=0) / 100.0) ** 2
        p_pls1 = float((1 + np.sum(pls1_r2_null >= pls1_r2)) / (n_perm + 1))

        # Genome-mean-centered 7 cell types
        r_rel = r_obs - float(np.mean(r_obs))
        R_rel = R_null - np.mean(R_null, axis=0, keepdims=True)
        ct_names, ct_zs, ct_ps = [], [], []
        for ct, idxs in cell_idxs.items():
            obs_m = float(np.mean(r_rel[idxs]))
            null_m = np.mean(R_rel[idxs, :], axis=0)
            mu, sd = float(np.mean(null_m)), max(float(np.std(null_m)), 1e-12)
            ct_names.append(ct)
            ct_zs.append((obs_m - mu) / sd)
            ct_ps.append(float((1 + np.sum(np.abs(null_m - mu) >= abs(obs_m - mu))) / (n_perm + 1)))
        _, ct_fdr, _, _ = multipletests(ct_ps, method="fdr_bh")
        order = np.argsort(np.abs(ct_zs))[::-1]
        top_ct = ", ".join([f"{ct_names[i]}({ct_zs[i]:+.2f},fdr={ct_fdr[i]:.3f})" for i in order[:3]])

        ahba_rows.append({
            "map_name": nm,
            "morans_I": round(mi, 3),
            "PLS1_R2%": round(pls1_r2 * 100, 1),
            "PLS1_P_sp": round(p_pls1, 4),
            "top3_cells_rel_FDR": top_ct,
        })

    ahba_res_df = pd.DataFrame(ahba_rows)
    ahba_res_df.to_csv(os.path.join(OUT_V2_DIR, "disconnectome_lh100_ahba_celltypes.csv"), index=False)
    print(ahba_res_df.to_string(index=False), flush=True)
    print("\n================ Script 14 Completed ================", flush=True)


if __name__ == "__main__":
    main()