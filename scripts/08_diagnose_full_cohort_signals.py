import os
import warnings
import numpy as np
import pandas as pd
import nibabel as nib
from scipy.stats import spearmanr, pearsonr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from statsmodels.stats.multitest import multipletests

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from nilearn import plotting

warnings.filterwarnings("ignore")

BASE_DIR = os.environ.get("PSA_PROJECT_DIR", ".")
MANIFEST_CSV = os.path.join(BASE_DIR, "outputs", "arc_manifest.csv")
REG_LOG_CSV = os.path.join(BASE_DIR, "outputs", "registration_log.csv")
LESION_DIR = os.path.join(BASE_DIR, "outputs", "mni_lesions_schaefer2mm")
TPL_T2_PATH = os.path.join(BASE_DIR, "ref_data", "template", "tpl-MNI152NLin2009cAsym_res-02_T2w.nii.gz")

COHORT_CSV = os.path.join(BASE_DIR, "outputs", "lsm", "arc_qc_cohort.csv")
LH_LOAD_CSV = os.path.join(BASE_DIR, "outputs", "lsm", "arc_lh100_lesion_load.csv")
RLSM_ROI_CSV = os.path.join(BASE_DIR, "outputs", "lsm", "rlsm_lh100_results.csv")
RLSM_TRACT_CSV = os.path.join(BASE_DIR, "outputs", "lsm", "rlsm_jhu20_tracts_results.csv")
LH_META_CSV = os.path.join(BASE_DIR, "outputs", "spatial_nulls", "schaefer200_LH100_metadata.csv")
SPATIAL_NPZ = os.path.join(BASE_DIR, "outputs", "spatial_nulls", "lh100_spatial_null_basis.npz")
AHBA_LH_CSV = os.path.join(BASE_DIR, "outputs", "ahba_schaefer200_LH100.csv")
CELLTYPE_CSV = os.path.join(BASE_DIR, "ref_data", "gene_sets", "celltypes_7class_AHBA15633.csv")

OUT_DIAG_DIR = os.path.join(BASE_DIR, "outputs", "diagnostics")
os.makedirs(OUT_DIAG_DIR, exist_ok=True)


def zscore_1d(a):
    a = np.asarray(a, dtype=np.float64)
    sd = np.std(a, ddof=0)
    return (a - np.mean(a)) / sd if sd > 1e-12 else np.zeros_like(a)


def zscore_cols(m):
    m = np.asarray(m, dtype=np.float64)
    sd = np.std(m, axis=0, ddof=0, keepdims=True)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (m - np.mean(m, axis=0, keepdims=True)) / sd


def compute_morans_i(y_z, W):
    n = len(y_z)
    return float((n / np.sum(W)) * (y_z @ W @ y_z) / max(float(y_z @ y_z), 1e-12))


def generate_msr_nulls(y_z, dist_sub, n_perm, rng):
    k = len(y_z)
    W = np.zeros((k, k), dtype=np.float64)
    off = ~np.eye(k, dtype=bool)
    W[off] = 1.0 / np.maximum(dist_sub[off], 1e-6)
    W = W / np.sum(W) * k
    H = np.eye(k) - np.ones((k, k)) / float(k)
    M = 0.5 * ((H @ W @ H) + (H @ W @ H).T)
    _, eigvecs = np.linalg.eigh(M)
    proj = eigvecs.T @ y_z
    signs = rng.choice(np.array([-1.0, 1.0]), size=(k, n_perm))
    Y_null = zscore_cols(eigvecs @ (proj[:, None] * signs))
    return Y_null, compute_morans_i(y_z, W)


def residualize_1d(y, covs):
    X = np.column_stack([np.ones(len(y)), covs])
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ beta


def audit_flagged_subjects():
    print("\n================ [1/4] Auditing the 8 QC-Flagged ARC Subjects ================", flush=True)
    manifest = pd.read_csv(MANIFEST_CSV)
    rlog = pd.read_csv(REG_LOG_CSV)
    df = pd.merge(manifest, rlog, on="participant_id", how="inner")
    df["vol_ratio"] = df["mni_lesion_ml"] / np.maximum(df["native_lesion_ml"], 0.1)
    qc_pass = (
        (df["status"] == "OK")
        & df["wab_aq"].notna()
        & (df["mni_lesion_ml"] > 0.05)
        & (df["lh_fraction"] >= 0.80)
        & (df["vol_ratio"] >= 0.35)
        & (df["vol_ratio"] <= 2.50)
    )
    flagged = df.loc[~qc_pass].copy()
    cols = ["participant_id", "wab_aq", "wab_type", "native_lesion_ml", "mni_lesion_ml", "vol_ratio", "lh_fraction"]
    print(flagged[cols].to_string(index=False), flush=True)

    # Save quick MNI lesion mosaic for flagged subjects with non-empty MNI mask
    fig, axes = plt.subplots(len(flagged), 1, figsize=(10, 2.2 * len(flagged)), facecolor="black")
    if len(flagged) == 1:
        axes = [axes]
    for ax, (_, row) in zip(axes, flagged.iterrows()):
        sid = row["participant_id"]
        lp = os.path.join(LESION_DIR, f"{sid}_space-Schaefer2mm_lesion.nii.gz")
        title = f"{sid} | AQ={row['wab_aq']} ({row['wab_type']}) | Nat={row['native_lesion_ml']} -> MNI={row['mni_lesion_ml']} mL | LH={row['lh_fraction']}"
        if os.path.exists(lp) and row["mni_lesion_ml"] > 0:
            plotting.plot_roi(
                lp, bg_img=TPL_T2_PATH, axes=ax, display_mode="z",
                cut_coords=[-10, 0, 10, 20, 35], title=title,
                alpha=0.8, cmap="autumn", annotate=False, draw_cross=False
            )
        else:
            ax.set_facecolor("black")
            ax.text(0.5, 0.5, f"{title} [EMPTY MASK]", color="white", ha="center", va="center")
            ax.axis("off")
    out_png = os.path.join(OUT_DIAG_DIR, "qc_flagged_8_subjects.png")
    fig.savefig(out_png, dpi=120, bbox_inches="tight", facecolor="black")
    plt.close(fig)
    print(f"  [OK] Flagged subjects mosaic saved -> {out_png}", flush=True)


def inspect_rlsm_maps_and_tracts():
    print("\n================ [2/4] Full RLSM Cortical & White-Matter Summary (N=220) ================", flush=True)
    roi = pd.read_csv(RLSM_ROI_CSV)
    cov = roi[roi["sufficient_coverage"]].copy()

    for col_t, col_p, label in [
        ("sev_t_unadj", "sev_p_unadj", "Severity (Unadjusted)"),
        ("sev_t_voladj", "sev_p_voladj", "Severity (Vol-Adj)"),
        ("sev_t_fulladj", "sev_p_fulladj", "Severity (Full-Adj)"),
        ("nf_t_unadj", "nf_p_unadj", "Non-fluent vs Fluent (Unadj)"),
        ("nf_t_fulladj", "nf_p_fulladj", "Non-fluent vs Fluent (Full-Adj)"),
    ]:
        pvals = cov[col_p].to_numpy(dtype=np.float64)
        _, fdr, _, _ = multipletests(pvals, method="fdr_bh")
        cov[col_p + "_fdr"] = fdr
        print(
            f"  {label:32s} | FDR<0.05: {int(np.sum(fdr < 0.05)):2d}/89 | "
            f"P<0.01: {int(np.sum(pvals < 0.01)):2d}/89 | "
            f"t range: [{cov[col_t].min():+.2f}, {cov[col_t].max():+.2f}]",
            flush=True,
        )

    print("\n  --- Top 8 Positive & Top 5 Negative Parcels: Severity (Full-Adj) ---")
    cols_s = ["id", "label", "incidence_5pct", "sev_t_unadj", "sev_t_fulladj", "sev_p_fulladj", "sev_p_fulladj_fdr"]
    print(cov.nlargest(8, "sev_t_fulladj")[cols_s].to_string(index=False))
    print("  (Negative end):")
    print(cov.nsmallest(5, "sev_t_fulladj")[cols_s].to_string(index=False))

    print("\n  --- Top 8 Positive (Non-fluent) & Top 8 Negative (Fluent) Parcels: Fluency (Full-Adj) ---")
    cols_n = ["id", "label", "incidence_5pct", "nf_t_unadj", "nf_t_fulladj", "nf_p_fulladj", "nf_p_fulladj_fdr"]
    print(cov.nlargest(8, "nf_t_fulladj")[cols_n].to_string(index=False))
    print("  (Fluent-predominant / negative end):")
    print(cov.nsmallest(8, "nf_t_fulladj")[cols_n].to_string(index=False))

    print("\n  --- All Left-Hemisphere JHU White-Matter Tracts (Full-Adj) ---")
    tr = pd.read_csv(RLSM_TRACT_CSV)
    lh_tr = tr[tr["tract_name"].str.contains(" L$", regex=True)].copy()
    _, lh_tr["sev_fdr_fulladj"], _, _ = multipletests(lh_tr["sev_p_fulladj"], method="fdr_bh")
    _, lh_tr["nf_fdr_fulladj"], _, _ = multipletests(lh_tr["nf_p_fulladj"], method="fdr_bh")
    cols_t = ["tract_name", "mean_tract_load", "sev_t_unadj", "sev_t_fulladj", "sev_fdr_fulladj", "nf_t_fulladj", "nf_fdr_fulladj"]
    print(lh_tr.sort_values("sev_t_fulladj", ascending=False)[cols_t].to_string(index=False))


def fit_ridge_rlsm_maps(cohort, X_load_cov, cov_ids):
    """
    Multivariate Ridge-RLSM (avoids univariate suppressor distortion from lesion volume collinearity).
    Returns out-of-fold CV r2 and standardized parcel weight maps.
    """
    alphas = np.logspace(-1, 5, 40)
    kf = KFold(n_splits=10, shuffle=True, random_state=42)

    # Covariates: age, sex, log(wab_days) [without total volume, since Ridge jointly models all 89 parcels]
    age = pd.to_numeric(cohort["age_at_stroke"], errors="coerce")
    age = age.fillna(age.median()).to_numpy(dtype=np.float64)
    sex = cohort["sex"].astype(str).str.strip().str.upper().map({"M": 1.0, "F": 0.0}).fillna(1.0).to_numpy(dtype=np.float64)
    days = np.log1p(np.clip(pd.to_numeric(cohort["wab_days"], errors="coerce").fillna(cohort["wab_days"].median()), 0, None)).to_numpy(dtype=np.float64)
    vol = pd.to_numeric(cohort["mni_lesion_ml"], errors="coerce").to_numpy(dtype=np.float64)

    C_demo = np.column_stack([age, sex, days])
    C_demo_vol = np.column_stack([age, sex, days, vol])

    out_maps = {}

    # 1) Severity Ridge (residualized for age/sex/days only; joint parcel weights control lesion size naturally)
    y_sev_raw = cohort["aphasia_severity"].to_numpy(dtype=np.float64)
    y_sev_demo = zscore_1d(residualize_1d(y_sev_raw, C_demo))
    y_sev_vol = zscore_1d(residualize_1d(y_sev_raw, C_demo_vol))
    X_std = zscore_cols(X_load_cov)

    for name, y_target in [("ridge_sev_demo", y_sev_demo), ("ridge_sev_voladj", y_sev_vol)]:
        model = RidgeCV(alphas=alphas)
        preds = cross_val_predict(model, X_std, y_target, cv=kf)
        r_cv, p_cv = pearsonr(y_target, preds)
        model.fit(X_std, y_target)
        out_maps[name] = model.coef_.copy()
        print(f"  [Ridge-RLSM] {name:20s} | 10-fold CV r = {r_cv:.3f} (R2={r_cv**2*100:.1f}%, p={p_cv:.2e}) | best alpha={model.alpha_:.1f}", flush=True)

    # 2) Non-fluent vs Fluent Ridge (restricted to aphasic subjects with fluency label)
    nf_mask = cohort["is_nonfluent"].notna().to_numpy()
    y_nf_raw = cohort.loc[nf_mask, "is_nonfluent"].to_numpy(dtype=np.float64)
    y_nf_demo = zscore_1d(residualize_1d(y_nf_raw, C_demo[nf_mask]))
    y_nf_vol = zscore_1d(residualize_1d(y_nf_raw, C_demo_vol[nf_mask]))
    X_nf_std = zscore_cols(X_load_cov[nf_mask])

    for name, y_target in [("ridge_nf_demo", y_nf_demo), ("ridge_nf_voladj", y_nf_vol)]:
        model = RidgeCV(alphas=alphas)
        preds = cross_val_predict(model, X_nf_std, y_target, cv=kf)
        r_cv, p_cv = pearsonr(y_target, preds)
        model.fit(X_nf_std, y_target)
        out_maps[name] = model.coef_.copy()
        print(f"  [Ridge-RLSM] {name:20s} | 10-fold CV r = {r_cv:.3f} (R2={r_cv**2*100:.1f}%, p={p_cv:.2e}) | best alpha={model.alpha_:.1f}", flush=True)

    return out_maps


def benchmark_maps_against_ahba():
    print("\n================ [3/4] Comparing Univariate, Multivariate Ridge & Vascular Bias vs AHBA (2000 MSR nulls) ================", flush=True)
    cohort = pd.read_csv(COHORT_CSV)
    lh_load_df = pd.read_csv(LH_LOAD_CSV, index_col=0).reindex(cohort["participant_id"])
    roi = pd.read_csv(RLSM_ROI_CSV).sort_values("id").reset_index(drop=True)
    lh_meta = pd.read_csv(LH_META_CSV).sort_values("id").reset_index(drop=True)
    ahba = pd.read_csv(AHBA_LH_CSV, index_col=0)
    ahba.index = ahba.index.astype(int)

    sp = np.load(SPATIAL_NPZ)
    roi_ids_full = sp["roi_ids"].astype(int)
    dist_full = sp["dist_mm"].astype(np.float64)

    cov_mask = roi["sufficient_coverage"].astype(bool)
    sub_roi = roi.loc[cov_mask].reset_index(drop=True)
    sub_meta = lh_meta.loc[lh_meta["id"].isin(sub_roi["id"])].sort_values("id").reset_index(drop=True)
    valid_ids = sub_roi["id"].to_numpy(dtype=np.int32)
    valid_labels = sub_roi["label"].tolist()

    id_to_pos = {int(rid): idx for idx, rid in enumerate(roi_ids_full)}
    pos_idx = [id_to_pos[int(rid)] for rid in valid_ids]
    dist_sub = dist_full[np.ix_(pos_idx, pos_idx)]

    X_ahba = zscore_cols(ahba.loc[valid_ids].to_numpy(dtype=np.float64))
    genes = list(ahba.columns)
    gene_to_idx = {g: i for i, g in enumerate(genes)}

    # Load 7 cell types
    ct_df = pd.read_csv(CELLTYPE_CSV)
    ct_df = ct_df[ct_df["in_ahba_15633"].astype(bool)]
    cell_idxs = {ct: np.array([gene_to_idx[g] for g in gdf["gene_symbol"] if g in gene_to_idx], dtype=int)
                 for ct, gdf in ct_df.groupby("cell_type")}

    # Compute multivariate Ridge-RLSM maps
    X_load_cov = lh_load_df[valid_labels].to_numpy(dtype=np.float64)
    ridge_maps = fit_ridge_rlsm_maps(cohort, X_load_cov, valid_ids)

    # Build full suite of candidate cortical maps to compare side-by-side
    inc = sub_roi["incidence_5pct"].to_numpy(dtype=np.float64)
    mni_y = sub_meta["mni_y"].to_numpy(dtype=np.float64)
    nf_full = sub_roi["nf_t_fulladj"].to_numpy(dtype=np.float64)
    nf_adj_inc = residualize_1d(nf_full, inc[:, None])
    nf_adj_inc_y = residualize_1d(nf_full, np.column_stack([inc, mni_y]))

    candidate_maps = {
        "incidence_MCA_bias": inc,
        "sev_t_unadj": sub_roi["sev_t_unadj"].to_numpy(dtype=np.float64),
        "sev_t_fulladj": sub_roi["sev_t_fulladj"].to_numpy(dtype=np.float64),
        "ridge_sev_demo": ridge_maps["ridge_sev_demo"],
        "ridge_sev_voladj": ridge_maps["ridge_sev_voladj"],
        "nf_t_unadj": sub_roi["nf_t_unadj"].to_numpy(dtype=np.float64),
        "nf_t_fulladj": nf_full,
        "nf_fulladj_resid_MCA": nf_adj_inc,
        "nf_fulladj_resid_MCA_Y": nf_adj_inc_y,
        "ridge_nf_demo": ridge_maps["ridge_nf_demo"],
        "ridge_nf_voladj": ridge_maps["ridge_nf_voladj"],
    }

    # Save Ridge maps for downstream use if helpful
    out_ridge_df = sub_roi[["id", "label", "yeo7_network", "incidence_5pct"]].copy()
    for k_name, vec in ridge_maps.items():
        out_ridge_df[k_name] = vec
    out_ridge_df.to_csv(os.path.join(OUT_DIAG_DIR, "ridge_rlsm_lh89_maps.csv"), index=False)

    print("\n================ [4/4] Side-by-Side AHBA Coupling & Cell-Type Robustness Table ================", flush=True)
    rng = np.random.default_rng(123)
    n_perm = 2000
    k = len(valid_ids)

    rows = []
    for name, vec in candidate_maps.items():
        y_z = zscore_1d(vec)
        Y_null, mi = generate_msr_nulls(y_z, dist_sub, n_perm, rng)

        r_obs = (X_ahba.T @ y_z) / float(k)
        w_obs = r_obs / np.linalg.norm(r_obs)
        t1_z = zscore_1d(X_ahba @ w_obs)
        r2_obs = float(np.corrcoef(t1_z, y_z)[0, 1]) ** 2

        R_null = (X_ahba.T @ Y_null) / float(k)
        W_null = R_null / np.maximum(np.linalg.norm(R_null, axis=0, keepdims=True), 1e-12)
        T1_null_z = zscore_cols(X_ahba @ W_null)
        r2_null = (np.sum(T1_null_z * Y_null, axis=0) / float(k)) ** 2
        p_pls = float((1 + np.sum(r2_null >= r2_obs)) / (n_perm + 1))
        z_pls = float((r2_obs - np.mean(r2_null)) / max(np.std(r2_null), 1e-12))

        # Check top cell type (and specifically Micro & Endo)
        best_ct, best_z, best_p = "", 0.0, 1.0
        micro_z, micro_p, endo_z, endo_p = np.nan, np.nan, np.nan, np.nan
        ct_pvals = []
        ct_names = []
        ct_zs = []
        for ct, idxs in cell_idxs.items():
            obs_m = float(np.mean(r_obs[idxs]))
            null_m = np.mean(R_null[idxs, :], axis=0)
            mu, sd = float(np.mean(null_m)), max(float(np.std(null_m)), 1e-12)
            z_ct = (obs_m - mu) / sd
            p_ct = float((1 + np.sum(np.abs(null_m - mu) >= abs(obs_m - mu))) / (n_perm + 1))
            ct_names.append(ct)
            ct_zs.append(z_ct)
            ct_pvals.append(p_ct)
            if ct == "Micro":
                micro_z, micro_p = z_ct, p_ct
            if ct == "Endo":
                endo_z, endo_p = z_ct, p_ct
        _, ct_fdr, _, _ = multipletests(ct_pvals, method="fdr_bh")
        best_i = int(np.argmax(np.abs(ct_zs)))
        best_ct = f"{ct_names[best_i]}({ct_zs[best_i]:+.2f},fdr={ct_fdr[best_i]:.3f})"

        r_inc, _ = spearmanr(vec, inc)
        r_mniy, _ = spearmanr(vec, mni_y)

        rows.append({
            "map_name": name,
            "morans_I": round(mi, 3),
            "r_with_MCA": round(float(r_inc), 3),
            "r_with_MNI_Y": round(float(r_mniy), 3),
            "PLS1_R2%": round(r2_obs * 100, 1),
            "PLS1_Z_sp": round(z_pls, 2),
            "PLS1_P_sp": round(p_pls, 4),
            "Micro_Z": round(micro_z, 2),
            "Micro_P": round(micro_p, 4),
            "Endo_Z": round(endo_z, 2),
            "top_cell_FDR": best_ct,
        })

    bench_df = pd.DataFrame(rows)
    out_csv = os.path.join(OUT_DIAG_DIR, "map_comparison_ahba_benchmark.csv")
    bench_df.to_csv(out_csv, index=False)
    print(bench_df.to_string(index=False), flush=True)
    print(f"\n[DONE] Diagnostic benchmark saved -> {out_csv}", flush=True)


if __name__ == "__main__":
    audit_flagged_subjects()
    inspect_rlsm_maps_and_tracts()
    benchmark_maps_against_ahba()