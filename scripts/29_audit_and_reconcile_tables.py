#!/usr/bin/env python3
"""
29_audit_and_reconcile_tables.py

Step 1 of publication table finalization:
  1. Forensically audit Anomic n=58 vs. Broca(85)_vs_Anomic(61) (N=143 vs. 146)
     and re-run exact Broca (n=85) vs. Anomic (n=58) subgroup MSR sensitivity tests ->
       - outputs/final_tables/micro_endo_independence_and_subgroups_reconciled.csv
       - outputs/stress_test/celltype_relative_stress_test_reconciled.csv
  2. Forensically audit XTRACT 30 vs. 27 LH tracts, drop the 3 non-qualifying tracts
     (1 LH tract with n<11 coverage + 2 RH tracts), recompute 27-tract BH-FDR ->
       - outputs/upgrade_v2/rlsm_xtract_lh27_reconciled.csv
  3. Run complete leak-free 10-fold CV across all 8 feature modalities for BOTH
     Aphasia Severity (N=220, OOF r & R2) and Non-Fluent vs. Fluent (N=192, OOF AUC & Acc) ->
       - outputs/final_tables/cv10_all_models_reconciled.csv
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, t as student_t
from statsmodels.stats.multitest import multipletests
from sklearn.linear_model import RidgeCV, LogisticRegressionCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, r2_score

BASE_DIR = os.environ.get("PSA_PROJECT_DIR", ".")
OUT_LSM = os.path.join(BASE_DIR, "outputs", "lsm")
OUT_V2 = os.path.join(BASE_DIR, "outputs", "upgrade_v2")
OUT_V3 = os.path.join(BASE_DIR, "outputs", "expansion_v3")
OUT_FIN = os.path.join(BASE_DIR, "outputs", "final_tables")
OUT_STRESS = os.path.join(BASE_DIR, "outputs", "stress_test")

COHORT_CSV = os.path.join(OUT_LSM, "arc_qc_cohort.csv")
MANIFEST_CSV = os.path.join(BASE_DIR, "outputs", "arc_manifest.csv")
LH_LOAD_CSV = os.path.join(OUT_LSM, "arc_lh100_lesion_load.csv")
JHU_LOAD_CSV = os.path.join(OUT_LSM, "arc_jhu20_tract_load.csv")
RLSM_ROI_CSV = os.path.join(OUT_LSM, "rlsm_lh100_results.csv")
RIDGE_CSV = os.path.join(BASE_DIR, "outputs", "diagnostics", "ridge_rlsm_lh89_maps.csv")
LH_META_CSV = os.path.join(BASE_DIR, "outputs", "spatial_nulls", "schaefer200_LH100_metadata.csv")
SPATIAL_NPZ = os.path.join(BASE_DIR, "outputs", "spatial_nulls", "lh100_spatial_null_basis.npz")
AHBA_LH_CSV = os.path.join(BASE_DIR, "outputs", "ahba_schaefer200_LH100.csv")
AHBA_COUNTS_CSV = os.path.join(BASE_DIR, "outputs", "ahba_schaefer200_sample_counts.csv")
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


def ols_t_and_p(x_vec, y_vec, cov_mat):
    """Two-sided OLS t-statistic and exact p-value for x_vec predicting y_vec controlling for cov_mat."""
    X = np.column_stack([np.ones(len(y_vec)), x_vec, cov_mat])
    n, p = X.shape
    df = n - p
    beta, _, _, _ = np.linalg.lstsq(X, y_vec, rcond=None)
    resid = y_vec - X @ beta
    s2 = float(np.sum(resid ** 2) / df)
    xtx_inv = np.linalg.pinv(X.T @ X)
    se = np.sqrt(max(s2 * xtx_inv[1, 1], 1e-18))
    t_val = float(beta[1] / se)
    p_val = float(2.0 * student_t.sf(abs(t_val), df))
    return t_val, p_val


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
    return obs_diff, float((1 + ge) / (n_perm + 1))


def step1_audit_anomic_and_reconcile_celltypes():
    print("================================================================================")
    print("[AUDIT 1] Anomic n=58 vs. Broca(85)_vs_Anomic(61) (N=143 vs. 146)")
    print("================================================================================")
    cohort = pd.read_csv(COHORT_CSV)
    n_broca = int((cohort["wab_type"] == "Broca").sum())
    n_anomic = int((cohort["wab_type"] == "Anomic").sum())
    ba_mask = cohort["wab_type"].isin(["Broca", "Anomic"]).to_numpy()
    print(f"  Final QC cohort (arc_qc_cohort.csv): Total N={len(cohort)}, Broca={n_broca}, Anomic={n_anomic}, Broca+Anomic={int(ba_mask.sum())}")

    # Check pre-QC manifest to explain where '61' originated!
    if os.path.exists(MANIFEST_CSV):
        man = pd.read_csv(MANIFEST_CSV)
        if "wab_type" in man.columns:
            man_an = man[man["wab_type"] == "Anomic"]
            excluded_an = man_an[~man_an["participant_id"].isin(cohort["participant_id"])]
            print(f"  Pre-QC manifest (arc_manifest.csv): Anomic={len(man_an)} | Excluded during QC={len(excluded_an)}:")
            if len(excluded_an) > 0:
                cols_show = [c for c in ["participant_id", "wab_type", "wab_aq", "is_nonfluent", "qc_status", "qc_reason"] if c in excluded_an.columns]
                print(excluded_an[cols_show].to_string(index=False))
            else:
                print("  (0 Anomic excluded between manifest and QC cohort -> '61'/'146' was a hardcoded label typo in scripts 09 & 15; actual mask used N=143!)")

    # Verify exact sample counts across all other subgroups
    ng_mask = cohort["is_nonfluent"].notna().to_numpy() & (cohort["wab_type"] != "Global").to_numpy()
    nf_mask = cohort["is_nonfluent"].notna().to_numpy()
    sub5_mask = cohort["wab_type"].isin(["Global", "Broca", "Conduction", "Wernicke", "Anomic"]).to_numpy()
    sub6_mask = cohort["wab_type"].isin(["Global", "Broca", "Conduction", "Wernicke", "Anomic"]).to_numpy() | cohort["is_nonfluent"].isna().to_numpy()
    print(f"  Subgroup N verification: All={len(cohort)}, Aphasic(NF+F)={int(nf_mask.sum())}, ExclGlobal={int(ng_mask.sum())}, Broca+Anomic={int(ba_mask.sum())}, 5-Subtype={int(sub5_mask.sum())}, 6-Group={int(sub6_mask.sum())}")

    # Re-run BOTH reconciled cell-type tables using exact N=143 (Broca 85 vs Anomic 58)
    lh_load = pd.read_csv(LH_LOAD_CSV, index_col=0).reindex(cohort["participant_id"])
    roi = pd.read_csv(RLSM_ROI_CSV).sort_values("id").reset_index(drop=True)
    ridge_df = pd.read_csv(RIDGE_CSV).sort_values("id").reset_index(drop=True)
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

    ct_df = pd.read_csv(CELLTYPE_CSV)
    ct_df = ct_df[ct_df["in_ahba_15633"].astype(bool)]
    micro_set = set(ct_df.loc[ct_df["cell_type"] == "Micro", "gene_symbol"])
    endo_set = set(ct_df.loc[ct_df["cell_type"] == "Endo", "gene_symbol"])
    test_sets = {
        "Micro_all": [gene_to_idx[g] for g in micro_set if g in gene_to_idx],
        "Micro_exclusive": [gene_to_idx[g] for g in (micro_set - endo_set) if g in gene_to_idx],
        "Endo_all": [gene_to_idx[g] for g in endo_set if g in gene_to_idx],
        "Endo_exclusive": [gene_to_idx[g] for g in (endo_set - micro_set) if g in gene_to_idx],
    }
    cell_idxs = {ct: np.array([gene_to_idx[g] for g in gdf["gene_symbol"] if g in gene_to_idx], dtype=int)
                 for ct, gdf in ct_df.groupby("cell_type")}

    X_load = lh_load[valid_labels].to_numpy(dtype=np.float64)
    vol = pd.to_numeric(cohort["mni_lesion_ml"], errors="coerce").to_numpy(dtype=np.float64)
    age = pd.to_numeric(cohort["age_at_stroke"], errors="coerce")
    age = age.fillna(age.median()).to_numpy(dtype=np.float64)
    sex = cohort["sex"].astype(str).str.strip().str.upper().map({"M": 1.0, "F": 0.0}).fillna(1.0).to_numpy(dtype=np.float64)
    days = np.log1p(np.clip(pd.to_numeric(cohort["wab_days"], errors="coerce").fillna(cohort["wab_days"].median()), 0, None)).to_numpy(dtype=np.float64)
    C_all = np.column_stack([age, sex, days, vol])

    df_c = pd.read_csv(AHBA_COUNTS_CSV, index_col=0)
    df_c.index = df_c.index.astype(int)
    ahba_cnt = np.log1p(df_c.apply(pd.to_numeric, errors="coerce").fillna(0.0).sum(axis=1).reindex(valid_ids).fillna(0.0).to_numpy())
    conf_mat = np.column_stack([sub_roi["incidence_5pct"].to_numpy(), sub_meta["mni_y"].to_numpy(), sub_meta["volume_ml"].to_numpy(), ahba_cnt])

    # 1A) Reconcile micro_endo_independence_and_subgroups_reconciled.csv (seed=999, 5000 MSR)
    alphas = np.logspace(-1, 5, 40)
    def fit_ridge_sub(mask_b, y_raw):
        y_res = zscore_1d(residualize_1d(y_raw, C_all[mask_b]))
        X_std = zscore_cols(X_load[mask_b])
        return RidgeCV(alphas=alphas).fit(X_std, y_res).coef_.copy()

    ridge_main = ridge_df["ridge_nf_voladj"].to_numpy(dtype=np.float64)
    ridge_main_resid = residualize_1d(ridge_main, conf_mat)
    ridge_ng = fit_ridge_sub(ng_mask, cohort.loc[ng_mask, "is_nonfluent"].to_numpy(dtype=float))
    ridge_ba = fit_ridge_sub(ba_mask, (cohort.loc[ba_mask, "wab_type"] == "Broca").to_numpy(dtype=float))

    rng1 = np.random.default_rng(999)
    n_perm = 5000
    me_rows = []
    for mname, n_sub, vec in [
        ("Fluency Ridge RLSM (Volume-Adjusted)", int(nf_mask.sum()), ridge_main),
        ("Fluency Ridge RLSM (Four-Confounder Residualized)", int(nf_mask.sum()), ridge_main_resid),
        ("Fluency Ridge RLSM (Excluding Global Aphasia)", int(ng_mask.sum()), ridge_ng),
        ("Broca vs. Anomic Ridge RLSM (Volume-Adjusted)", int(ba_mask.sum()), ridge_ba),
    ]:
        y_z = zscore_1d(vec)
        Y_null = generate_msr_nulls(y_z, dist_sub, n_perm, rng1)
        r_obs = (X_ahba.T @ y_z) / float(len(valid_ids))
        R_null = (X_ahba.T @ Y_null) / float(len(valid_ids))
        r_rel = r_obs - float(np.mean(r_obs))
        R_rel = R_null - np.mean(R_null, axis=0, keepdims=True)
        row = {"map_name": mname, "n_patients": n_sub}
        for sname, idxs in test_sets.items():
            obs_m = float(np.mean(r_rel[idxs]))
            null_m = np.mean(R_rel[idxs, :], axis=0)
            mu, sd = float(np.mean(null_m)), max(float(np.std(null_m)), 1e-12)
            row[f"{sname}_Z"] = round((obs_m - mu) / sd, 2)
            row[f"{sname}_P"] = round(float((1 + np.sum(np.abs(null_m - mu) >= abs(obs_m - mu))) / (n_perm + 1)), 4)
        me_rows.append(row)

    me_rec = pd.DataFrame(me_rows)
    me_out = os.path.join(OUT_FIN, "micro_endo_independence_and_subgroups_reconciled.csv")
    me_rec.to_csv(me_out, index=False)
    print("\n  [SAVED]", me_out)
    print(me_rec.to_string(index=False))

    # 1B) Reconcile celltype_relative_stress_test_reconciled.csv (seed=2026, 5000 MSR)
    def fit_ols_sub_vec(mask_b, y_raw):
        ts = np.zeros(X_load.shape[1], dtype=np.float64)
        for j in range(X_load.shape[1]):
            ts[j], _ = ols_t_and_p(X_load[mask_b, j], y_raw, C_all[mask_b])
        return ts

    t_ba = fit_ols_sub_vec(ba_mask, (cohort.loc[ba_mask, "wab_type"] == "Broca").to_numpy(dtype=float))
    t_ng = fit_ols_sub_vec(ng_mask, cohort.loc[ng_mask, "is_nonfluent"].to_numpy(dtype=float))
    inc = sub_roi["incidence_5pct"].to_numpy(dtype=np.float64)
    nf_full = sub_roi["nf_t_fulladj"].to_numpy(dtype=np.float64)
    ridge_nf_demo = ridge_df["ridge_nf_demo"].to_numpy(dtype=np.float64)

    test_maps = [
        ("MCA Lesion Incidence (Negative Control)", len(cohort), inc),
        ("Aphasia Severity RLSM (Full-Adjusted)", len(cohort), sub_roi["sev_t_fulladj"].to_numpy(dtype=np.float64)),
        ("Fluency RLSM (Full-Adjusted)", int(nf_mask.sum()), nf_full),
        ("Fluency RLSM (Four-Confounder Residualized)", int(nf_mask.sum()), residualize_1d(nf_full, conf_mat)),
        ("Broca vs. Anomic RLSM (Full-Adjusted)", int(ba_mask.sum()), t_ba),
        ("Fluency RLSM (Excluding Global Aphasia)", int(ng_mask.sum()), t_ng),
        ("Fluency Ridge RLSM (Demographics-Adjusted)", int(nf_mask.sum()), ridge_nf_demo),
        ("Fluency Ridge RLSM (Volume-Adjusted)", int(nf_mask.sum()), ridge_main),
        ("Fluency Ridge RLSM (Four-Confounder Residualized)", int(nf_mask.sum()), ridge_main_resid),
    ]

    rng2 = np.random.default_rng(2026)
    ct_order = ["Micro", "Endo", "Oligo", "OPC", "Astro", "Neuro-In", "Neuro-Ex"]
    st_rows = []
    for mname, n_sub, vec in test_maps:
        y_z = zscore_1d(vec)
        Y_null = generate_msr_nulls(y_z, dist_sub, n_perm, rng2)
        r_obs = (X_ahba.T @ y_z) / float(len(valid_ids))
        R_null = (X_ahba.T @ Y_null) / float(len(valid_ids))
        gmean = float(np.mean(r_obs))
        r_rel = r_obs - gmean
        R_rel = R_null - np.mean(R_null, axis=0, keepdims=True)

        z_raw, z_rel, p_rel = {}, {}, {}
        for ct in ct_order:
            idxs = cell_idxs[ct]
            om_raw = float(np.mean(r_obs[idxs]))
            nm_raw = np.mean(R_null[idxs, :], axis=0)
            z_raw[ct] = (om_raw - float(np.mean(nm_raw))) / max(float(np.std(nm_raw)), 1e-12)

            om = float(np.mean(r_rel[idxs]))
            nm = np.mean(R_rel[idxs, :], axis=0)
            mu, sd = float(np.mean(nm)), max(float(np.std(nm)), 1e-12)
            z_rel[ct] = (om - mu) / sd
            p_rel[ct] = float((1 + np.sum(np.abs(nm - mu) >= abs(om - mu))) / (n_perm + 1))

        _, fdrs, _, _ = multipletests([p_rel[ct] for ct in ct_order], method="fdr_bh")
        fdr_map = dict(zip(ct_order, fdrs))
        st_rows.append({
            "map_name": mname,
            "n_patients": n_sub,
            "genome_mean_r": round(gmean, 4),
            "Micro_Z_raw": round(z_raw["Micro"], 2),
            "Micro_Z_rel": round(z_rel["Micro"], 2),
            "Micro_FDR_rel": round(float(fdr_map["Micro"]), 4),
            "Endo_Z_rel": round(z_rel["Endo"], 2),
            "Endo_FDR_rel": round(float(fdr_map["Endo"]), 4),
            "NeuroIn_Z_rel": round(z_rel["Neuro-In"], 2),
            "NeuroEx_Z_rel": round(z_rel["Neuro-Ex"], 2),
        })

    st_rec = pd.DataFrame(st_rows)
    st_out = os.path.join(OUT_STRESS, "celltype_relative_stress_test_reconciled.csv")
    st_rec.to_csv(st_out, index=False)
    print("\n  [SAVED]", st_out)
    print(st_rec.to_string(index=False))


def step2_audit_xtract_and_reconcile_27():
    print("\n================================================================================")
    print("[AUDIT 2] XTRACT 30 Tracts vs. 27 Coverage-Passing LH Tracts")
    print("================================================================================")
    cohort = pd.read_csv(COHORT_CSV)
    xt_old = pd.read_csv(os.path.join(OUT_V2, "rlsm_xtract_lh_results.csv"))
    xt_load = pd.read_csv(os.path.join(OUT_V2, "arc_xtract42_tract_load.csv"), index_col=0).reindex(cohort["participant_id"])

    valid_lh27 = [c for c in xt_load.columns if c.endswith(" L") and (xt_load[c] >= 0.05).sum() >= 11]
    diff3 = xt_old[~xt_old["tract"].isin(valid_lh27)].copy()
    diff3["n_ge5pct"] = [int((xt_load[t] >= 0.05).sum()) if t in xt_load.columns else -1 for t in diff3["tract"]]
    print(f"  Original rlsm_xtract_lh_results.csv: {len(xt_old)} rows | Qualifying LH tracts (>=5% load in >=11 subjects): {len(valid_lh27)}")
    print("  3 Excluded non-qualifying tracts:")
    print(diff3[["tract", "n_ge5pct", "mean_load", "sev_t_fulladj", "sev_fdr", "nf_t_fulladj", "nf_fdr"]].to_string(index=False))

    # Recompute exact OLS t, raw p, and 27-tract BH-FDR
    vol = pd.to_numeric(cohort["mni_lesion_ml"], errors="coerce").to_numpy(dtype=np.float64)
    age = pd.to_numeric(cohort["age_at_stroke"], errors="coerce")
    age = age.fillna(age.median()).to_numpy(dtype=np.float64)
    sex = cohort["sex"].astype(str).str.strip().str.upper().map({"M": 1.0, "F": 0.0}).fillna(1.0).to_numpy(dtype=np.float64)
    days = np.log1p(np.clip(pd.to_numeric(cohort["wab_days"], errors="coerce").fillna(cohort["wab_days"].median()), 0, None)).to_numpy(dtype=np.float64)

    C_demo = np.column_stack([age, sex, days])
    C_full = np.column_stack([vol, age, sex, days])
    y_sev = cohort["aphasia_severity"].to_numpy(dtype=np.float64)
    nf_mask = cohort["is_nonfluent"].notna().to_numpy()
    y_nf = cohort.loc[nf_mask, "is_nonfluent"].to_numpy(dtype=np.float64)

    rows = []
    for tr in valid_lh27:
        x = xt_load[tr].to_numpy(dtype=np.float64)
        n_aff = int((x >= 0.05).sum())
        t_sd, p_sd = ols_t_and_p(x, y_sev, C_demo)
        t_sf, p_sf = ols_t_and_p(x, y_sev, C_full)
        t_nf, p_nf = ols_t_and_p(x[nf_mask], y_nf, C_full[nf_mask])
        rows.append({
            "tract": tr,
            "n_ge5pct": n_aff,
            "mean_load": round(float(np.mean(x)), 4),
            "sev_t_demo": round(t_sd, 2),
            "sev_t_fulladj": round(t_sf, 2),
            "sev_p_raw": p_sf,
            "nf_t_fulladj": round(t_nf, 2),
            "nf_p_raw": p_nf,
        })

    df27 = pd.DataFrame(rows)
    _, df27["sev_fdr"], _, _ = multipletests(df27["sev_p_raw"], method="fdr_bh")
    _, df27["nf_fdr"], _, _ = multipletests(df27["nf_p_raw"], method="fdr_bh")
    df27["sev_fdr"] = df27["sev_fdr"].round(4)
    df27["nf_fdr"] = df27["nf_fdr"].round(4)

    out27 = os.path.join(OUT_V2, "rlsm_xtract_lh27_reconciled.csv")
    df27.to_csv(out27, index=False)
    sig27 = df27[(df27["sev_fdr"] < 0.05) | (df27["nf_fdr"] < 0.05)].copy()
    sig27["max_t"] = np.maximum(np.abs(sig27["nf_t_fulladj"]), np.abs(sig27["sev_t_fulladj"]))
    sig27 = sig27.sort_values("max_t", ascending=False)
    print(f"\n  [SAVED] {out27} ({len(df27)} tracts; {len(sig27)} significant at 27-tract BH-FDR < 0.05):")
    print(sig27[["tract", "n_ge5pct", "mean_load", "sev_t_fulladj", "sev_fdr", "nf_t_fulladj", "nf_fdr"]].to_string(index=False))


def step3_reconcile_cv10_all_models():
    print("\n================================================================================")
    print("[AUDIT 3] Complete Leak-Free 10-Fold CV Benchmark (Severity N=220 & Fluency N=192)")
    print("================================================================================")
    cohort = pd.read_csv(COHORT_CSV)
    lesion_200 = pd.read_csv(os.path.join(OUT_V2, "arc_schaefer200_lesion_load.csv"), index_col=0).reindex(cohort["participant_id"]).to_numpy(dtype=np.float64)
    disc_sc = pd.read_csv(os.path.join(OUT_V2, "arc_schaefer200_SC_disconnectome.csv"), index_col=0).reindex(cohort["participant_id"]).to_numpy(dtype=np.float64)
    disc_fc = pd.read_csv(os.path.join(OUT_V2, "arc_schaefer200_FC_lnm.csv"), index_col=0).reindex(cohort["participant_id"]).to_numpy(dtype=np.float64)
    xt_df = pd.read_csv(os.path.join(OUT_V2, "arc_xtract42_tract_load.csv"), index_col=0).reindex(cohort["participant_id"])
    jhu_df = pd.read_csv(JHU_LOAD_CSV, index_col=0).reindex(cohort["participant_id"])
    roi_lh = pd.read_csv(RLSM_ROI_CSV).sort_values("id").reset_index(drop=True)
    mol_df = pd.read_csv(os.path.join(OUT_V3, "patient_level_molecular_biomarkers.csv"), index_col=0).reindex(cohort["participant_id"])

    vol = pd.to_numeric(cohort["mni_lesion_ml"], errors="coerce").to_numpy(dtype=np.float64)
    age = pd.to_numeric(cohort["age_at_stroke"], errors="coerce")
    age = age.fillna(age.median()).to_numpy(dtype=np.float64)
    sex = cohort["sex"].astype(str).str.strip().str.upper().map({"M": 1.0, "F": 0.0}).fillna(1.0).to_numpy(dtype=np.float64)
    days = np.log1p(np.clip(pd.to_numeric(cohort["wab_days"], errors="coerce").fillna(cohort["wab_days"].median()), 0, None)).to_numpy(dtype=np.float64)
    C_full = np.column_stack([vol, age, sex, days])

    y_sev = cohort["aphasia_severity"].to_numpy(dtype=np.float64)
    nf_mask = cohort["is_nonfluent"].notna().to_numpy()
    y_nf = cohort.loc[nf_mask, "is_nonfluent"].to_numpy(dtype=int)

    valid_xt_cols = [c for c in xt_df.columns if c.endswith(" L") and (xt_df[c] >= 0.05).sum() >= 11]
    X_xt = xt_df[valid_xt_cols].to_numpy(dtype=np.float64)
    X_jhu = jhu_df[[c for c in jhu_df.columns if c.endswith(" L")]].to_numpy(dtype=np.float64)
    cov_mask = roi_lh["sufficient_coverage"].astype(bool).to_numpy()
    X_cort = lesion_200[:, :100][:, cov_mask]
    X_mol = mol_df.to_numpy(dtype=np.float64)

    models = [
        ("Demographics + Lesion Volume (Baseline)", C_full, True),
        ("+ JHU-9 Left-Hemisphere Tracts", np.column_stack([C_full, X_jhu]), True),
        ("+ 21 Patient Molecular Biomarkers", np.column_stack([C_full, X_mol]), True),
        ("+ XTRACT-27 Left-Hemisphere Tracts", np.column_stack([C_full, X_xt]), True),
        ("+ LH-89 Cortical Lesion Load", np.column_stack([C_full, X_cort]), False),
        ("+ XTRACT-27 Tracts + LH-89 Cortical", np.column_stack([C_full, X_xt, X_cort]), True),
        ("+ XTRACT-27 + Cortical + Molecular", np.column_stack([C_full, X_xt, X_cort, X_mol]), False),
        ("+ Bilateral SC and FC Disconnectome", np.column_stack([C_full, disc_sc, disc_fc]), False),
    ]

    kf = KFold(n_splits=10, shuffle=True, random_state=42)
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    alphas = np.logspace(0, 5, 40)

    base_sev, base_nf = None, None
    rows = []
    for nm, Xm, in_main in models:
        # Severity (N = 220)
        pipe_s = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
        pred_s = cross_val_predict(pipe_s, Xm, y_sev, cv=kf)
        r_s, _ = pearsonr(y_sev, pred_s)
        r2_s = float(r2_score(y_sev, pred_s))
        if base_sev is None:
            base_sev = pred_s
            dr2_s, p_s = np.nan, np.nan
        else:
            dr2_s, p_s = paired_perm_test(y_sev, base_sev, pred_s, r2_score, n_perm=5000, seed=42)

        # Fluency (N = 192)
        pipe_f = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=np.logspace(-3, 2, 20), cv=5, max_iter=1000, scoring="roc_auc"))
        prob_f = cross_val_predict(pipe_f, Xm[nf_mask], y_nf, cv=skf, method="predict_proba")[:, 1]
        auc_f = float(roc_auc_score(y_nf, prob_f))
        acc_f = float(np.mean((prob_f >= 0.5).astype(int) == y_nf) * 100.0)
        if base_nf is None:
            base_nf = prob_f
            dauc_f, p_f = np.nan, np.nan
        else:
            dauc_f, p_f = paired_perm_test(y_nf, base_nf, prob_f, roc_auc_score, n_perm=5000, seed=42)

        rows.append({
            "model": nm,
            "in_main_table2": in_main,
            "n_features": int(Xm.shape[1]),
            "fluency_auc": round(auc_f, 3),
            "fluency_dauc": None if np.isnan(dauc_f) else round(dauc_f, 3),
            "fluency_acc_pct": round(acc_f, 1),
            "fluency_p_perm": None if np.isnan(p_f) else round(p_f, 4),
            "severity_r": round(float(r_s), 3),
            "severity_r2_pct": round(r2_s * 100.0, 1),
            "severity_dr2_pct": None if np.isnan(dr2_s) else round(dr2_s * 100.0, 1),
            "severity_p_perm": None if np.isnan(p_s) else round(p_s, 4),
        })

    cv_df = pd.DataFrame(rows)
    out_cv = os.path.join(OUT_FIN, "cv10_all_models_reconciled.csv")
    cv_df.to_csv(out_cv, index=False)
    print("\n  [SAVED]", out_cv)
    print(cv_df.to_string(index=False))


if __name__ == "__main__":
    step1_audit_anomic_and_reconcile_celltypes()
    step2_audit_xtract_and_reconcile_27()
    step3_reconcile_cv10_all_models()
    print("\n[AUDIT & RECONCILIATION COMPLETE]")
