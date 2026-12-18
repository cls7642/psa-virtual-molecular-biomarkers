import os
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import sparse
from scipy.stats import pearsonr
from sklearn.linear_model import RidgeCV, LogisticRegressionCV
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, r2_score
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

BASE_DIR = os.environ.get("PSA_PROJECT_DIR", ".")
COHORT_CSV = os.path.join(BASE_DIR, "outputs", "lsm", "arc_qc_cohort.csv")
LH_LOAD_CSV = os.path.join(BASE_DIR, "outputs", "lsm", "arc_lh100_lesion_load.csv")
JHU_LOAD_CSV = os.path.join(BASE_DIR, "outputs", "lsm", "arc_jhu20_tract_load.csv")
RLSM_ROI_CSV = os.path.join(BASE_DIR, "outputs", "lsm", "rlsm_lh100_results.csv")
RIDGE_CSV = os.path.join(BASE_DIR, "outputs", "diagnostics", "ridge_rlsm_lh89_maps.csv")
LH_META_CSV = os.path.join(BASE_DIR, "outputs", "spatial_nulls", "schaefer200_LH100_metadata.csv")
SPATIAL_NPZ = os.path.join(BASE_DIR, "outputs", "spatial_nulls", "lh100_spatial_null_basis.npz")
AHBA_LH_CSV = os.path.join(BASE_DIR, "outputs", "ahba_schaefer200_LH100.csv")
AHBA_COUNTS_CSV = os.path.join(BASE_DIR, "outputs", "ahba_schaefer200_sample_counts.csv")
CELLTYPE_CSV = os.path.join(BASE_DIR, "ref_data", "gene_sets", "celltypes_7class_AHBA15633.csv")
GMT_DIR = os.path.join(BASE_DIR, "ref_data", "gene_sets", "gmt")
GWAS_MERGED_CSV = os.path.join(BASE_DIR, "outputs", "gwas_genes", "gwas_gene_scores_AHBA15633_merged.csv")

OUT_DIR = os.path.join(BASE_DIR, "outputs", "stress_test")
os.makedirs(OUT_DIR, exist_ok=True)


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
    return zscore_cols(eigvecs @ (proj[:, None] * signs))


def eval_celltypes_relative(vec, X_ahba, dist_sub, cell_idxs, n_perm, rng):
    """
    Evaluate BOTH raw mean(r_cell) AND genome-mean-centered delta_r = mean(r_cell) - mean(r_all)
    against MSR spatial nulls. Controls for global transcriptomic baseline shift.
    """
    k = len(vec)
    y_z = zscore_1d(vec)
    Y_null = generate_msr_nulls(y_z, dist_sub, n_perm, rng)

    r_obs = (X_ahba.T @ y_z) / float(k)
    R_null = (X_ahba.T @ Y_null) / float(k)

    global_mean_obs = float(np.mean(r_obs))
    global_mean_null = np.mean(R_null, axis=0)  # (n_perm,)

    r_obs_rel = r_obs - global_mean_obs
    R_null_rel = R_null - global_mean_null[None, :]

    rows = []
    for ct, idxs in cell_idxs.items():
        # Raw spatial null
        raw_obs = float(np.mean(r_obs[idxs]))
        raw_null = np.mean(R_null[idxs, :], axis=0)
        raw_mu, raw_sd = float(np.mean(raw_null)), max(float(np.std(raw_null)), 1e-12)
        z_raw = (raw_obs - raw_mu) / raw_sd
        p_raw = float((1 + np.sum(np.abs(raw_null - raw_mu) >= abs(raw_obs - raw_mu))) / (n_perm + 1))

        # Relative (genome-mean-centered) spatial null
        rel_obs = float(np.mean(r_obs_rel[idxs]))
        rel_null = np.mean(R_null_rel[idxs, :], axis=0)
        rel_mu, rel_sd = float(np.mean(rel_null)), max(float(np.std(rel_null)), 1e-12)
        z_rel = (rel_obs - rel_mu) / rel_sd
        p_rel = float((1 + np.sum(np.abs(rel_null - rel_mu) >= abs(rel_obs - rel_mu))) / (n_perm + 1))

        rows.append({
            "cell_type": ct,
            "n_genes": len(idxs),
            "raw_mean_r": raw_obs,
            "z_raw_sp": z_raw,
            "p_raw_sp": p_raw,
            "rel_delta_r": rel_obs,
            "z_rel_sp": z_rel,
            "p_rel_sp": p_rel,
        })

    df = pd.DataFrame(rows)
    _, df["fdr_raw_sp"], _, _ = multipletests(df["p_raw_sp"], method="fdr_bh")
    _, df["fdr_rel_sp"], _, _ = multipletests(df["p_rel_sp"], method="fdr_bh")
    df = df.sort_values("z_rel_sp", ascending=False).reset_index(drop=True)
    return df, global_mean_obs, r_obs, R_null, r_obs_rel, R_null_rel


def fit_subgroup_rlsm_t(cohort, X_load_cov, mask_sub, y_binary):
    """Fit full-covariate OLS t-stat for a binary clinical contrast across covered LH parcels."""
    sub = cohort.loc[mask_sub].reset_index(drop=True)
    X_sub = X_load_cov[mask_sub, :]
    vol = pd.to_numeric(sub["mni_lesion_ml"], errors="coerce").to_numpy(dtype=np.float64)
    age = pd.to_numeric(sub["age_at_stroke"], errors="coerce")
    age = age.fillna(age.median()).to_numpy(dtype=np.float64)
    sex = sub["sex"].astype(str).str.strip().str.upper().map({"M": 1.0, "F": 0.0}).fillna(1.0).to_numpy(dtype=np.float64)
    days = np.log1p(np.clip(pd.to_numeric(sub["wab_days"], errors="coerce").fillna(sub["wab_days"].median()), 0, None)).to_numpy(dtype=np.float64)

    tvals = np.zeros(X_sub.shape[1], dtype=np.float64)
    for j in range(X_sub.shape[1]):
        xj = X_sub[:, j]
        if np.std(xj) < 1e-8:
            tvals[j] = 0.0
            continue
        X_des = sm.add_constant(np.column_stack([xj, vol, age, sex, days]), has_constant="add")
        try:
            res = sm.OLS(y_binary, X_des).fit()
            tvals[j] = float(res.tvalues[1])
        except Exception:
            tvals[j] = 0.0
    return tvals


def load_ahba_sample_counts(valid_ids):
    """Sum AHBA tissue sample counts across all 6 donors per LH ROI."""
    df_c = pd.read_csv(AHBA_COUNTS_CSV, index_col=0)
    df_c.index = df_c.index.astype(int)
    num_df = df_c.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    total_counts = num_df.sum(axis=1)
    return total_counts.reindex(valid_ids).fillna(0.0).to_numpy(dtype=np.float64)


def run_relative_pathway_enrichment(gmt_path, ahba_set, gene_to_idx, r_obs_rel, R_null_rel):
    sets = {}
    with open(gmt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            term = parts[0].strip()
            genes = {g.split(",")[0].strip() for g in parts[2:] if g.strip()} & ahba_set
            if 15 <= len(genes) <= 500:
                sets[term] = genes

    n_genes = len(r_obs_rel)
    n_perm = R_null_rel.shape[1]
    names, sizes, rows_sp, cols_sp, vals_sp = [], [], [], [], []
    for name, gset in sets.items():
        idxs = [gene_to_idx[g] for g in gset if g in gene_to_idx]
        if len(idxs) < 15:
            continue
        names.append(name)
        sizes.append(len(idxs))
        w = 1.0 / float(len(idxs))
        rows_sp.extend([len(names) - 1] * len(idxs))
        cols_sp.extend(idxs)
        vals_sp.extend([w] * len(idxs))

    G = sparse.csr_matrix((vals_sp, (rows_sp, cols_sp)), shape=(len(names), n_genes), dtype=np.float64)
    obs_m = np.asarray(G @ r_obs_rel).ravel()
    null_m = np.asarray(G @ R_null_rel)
    mu = np.mean(null_m, axis=1)
    sd = np.maximum(np.std(null_m, axis=1), 1e-12)
    z_sp = (obs_m - mu) / sd
    p_sp = (1.0 + np.sum(np.abs(null_m - mu[:, None]) >= np.abs(obs_m - mu)[:, None], axis=1)) / float(n_perm + 1)
    _, fdr_sp, _, _ = multipletests(p_sp, method="fdr_bh")

    return pd.DataFrame({
        "pathway": names,
        "n_genes": sizes,
        "rel_delta_r": obs_m,
        "z_rel_sp": z_sp,
        "p_rel_sp": p_sp,
        "fdr_rel_sp": fdr_sp,
    }).sort_values("z_rel_sp", key=np.abs, ascending=False).reset_index(drop=True)


def run_multimodal_prediction(cohort, X_load_cov, jhu_df):
    print("\n================ [4/4] Multimodal Cortical + White-Matter Predictive Modeling (10-fold CV) ================", flush=True)
    lh_tract_cols = [c for c in jhu_df.columns if c.endswith(" L")]
    X_tracts = jhu_df[lh_tract_cols].to_numpy(dtype=np.float64)

    vol = pd.to_numeric(cohort["mni_lesion_ml"], errors="coerce").to_numpy(dtype=np.float64)
    age = pd.to_numeric(cohort["age_at_stroke"], errors="coerce")
    age = age.fillna(age.median()).to_numpy(dtype=np.float64)
    sex = cohort["sex"].astype(str).str.strip().str.upper().map({"M": 1.0, "F": 0.0}).fillna(1.0).to_numpy(dtype=np.float64)
    days = np.log1p(np.clip(pd.to_numeric(cohort["wab_days"], errors="coerce").fillna(cohort["wab_days"].median()), 0, None)).to_numpy(dtype=np.float64)

    X_base = zscore_cols(np.column_stack([age, sex, days]))
    X_base_vol = zscore_cols(np.column_stack([age, sex, days, vol]))
    X_cort = zscore_cols(X_load_cov)
    X_wm = zscore_cols(X_tracts)

    feature_sets = [
        ("1. Demo only (Age+Sex+Days)", X_base),
        ("2. Demo + Total Volume", X_base_vol),
        ("3. Demo + LH-89 Cortical", np.column_stack([X_base, X_cort])),
        ("4. Demo + JHU-9 LH Tracts", np.column_stack([X_base, X_wm])),
        ("5. Demo + Vol + Cortical + Tracts", np.column_stack([X_base_vol, X_cort, X_wm])),
    ]

    # Task A: WAB-AQ Severity Regression
    y_sev = cohort["aphasia_severity"].to_numpy(dtype=np.float64)
    kf = KFold(n_splits=10, shuffle=True, random_state=42)
    alphas = np.logspace(-1, 5, 40)
    print("  --- Task A: Predicting Aphasia Severity (100 - WAB_AQ, N=220) ---", flush=True)
    sev_rows = []
    for name, Xf in feature_sets:
        mdl = RidgeCV(alphas=alphas)
        preds = cross_val_predict(mdl, Xf, y_sev, cv=kf)
        r_val, p_val = pearsonr(y_sev, preds)
        r2_oof = r2_score(y_sev, preds)
        sev_rows.append({"model": name, "n_features": Xf.shape[1], "cv_r": round(r_val, 3), "cv_r2_pct": round(r2_oof * 100, 1), "p_val": p_val})
        print(f"    {name:35s} | k={Xf.shape[1]:3d} | OOF r={r_val:.3f} | OOF R2={r2_oof*100:5.1f}% | p={p_val:.2e}", flush=True)

    # Task B: Non-fluent vs Fluent Classification
    nf_mask = cohort["is_nonfluent"].notna().to_numpy()
    y_nf = cohort.loc[nf_mask, "is_nonfluent"].to_numpy(dtype=int)
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    print(f"\n  --- Task B: Classifying Non-Fluent vs Fluent Aphasia (N={len(y_nf)}: {int(y_nf.sum())} NF vs {int((y_nf==0).sum())} F) ---", flush=True)
    nf_rows = []
    for name, Xf in feature_sets:
        Xf_sub = zscore_cols(Xf[nf_mask])
        clf = LogisticRegressionCV(Cs=np.logspace(-3, 2, 20), cv=5, max_iter=1000, scoring="roc_auc")
        probs = cross_val_predict(clf, Xf_sub, y_nf, cv=skf, method="predict_proba")[:, 1]
        auc = roc_auc_score(y_nf, probs)
        acc = float(np.mean((probs >= 0.5).astype(int) == y_nf))
        nf_rows.append({"model": name, "n_features": Xf.shape[1], "cv_auc": round(auc, 3), "cv_acc_pct": round(acc * 100, 1)})
        print(f"    {name:35s} | k={Xf.shape[1]:3d} | OOF AUC={auc:.3f} | OOF Acc={acc*100:5.1f}%", flush=True)

    pd.DataFrame(sev_rows).to_csv(os.path.join(OUT_DIR, "cv_prediction_severity.csv"), index=False)
    pd.DataFrame(nf_rows).to_csv(os.path.join(OUT_DIR, "cv_prediction_fluency.csv"), index=False)


def main():
    cohort = pd.read_csv(COHORT_CSV)
    lh_load_df = pd.read_csv(LH_LOAD_CSV, index_col=0).reindex(cohort["participant_id"])
    jhu_df = pd.read_csv(JHU_LOAD_CSV, index_col=0).reindex(cohort["participant_id"])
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
    assert np.array_equal(valid_ids, ridge_df["id"].to_numpy(dtype=np.int32))

    id_to_pos = {int(rid): idx for idx, rid in enumerate(roi_ids_full)}
    pos_idx = [id_to_pos[int(rid)] for rid in valid_ids]
    dist_sub = dist_full[np.ix_(pos_idx, pos_idx)]

    X_ahba = zscore_cols(ahba.loc[valid_ids].to_numpy(dtype=np.float64))
    genes = list(ahba.columns)
    ahba_set = set(genes)
    gene_to_idx = {g: i for i, g in enumerate(genes)}

    ct_df = pd.read_csv(CELLTYPE_CSV)
    ct_df = ct_df[ct_df["in_ahba_15633"].astype(bool)]
    cell_idxs = {ct: np.array([gene_to_idx[g] for g in gdf["gene_symbol"] if g in gene_to_idx], dtype=int)
                 for ct, gdf in ct_df.groupby("cell_type")}

    X_load_cov = lh_load_df[valid_labels].to_numpy(dtype=np.float64)

    # Technical & anatomical confounders per ROI
    inc = sub_roi["incidence_5pct"].to_numpy(dtype=np.float64)
    mni_y = sub_meta["mni_y"].to_numpy(dtype=np.float64)
    vol_roi = sub_meta["volume_ml"].to_numpy(dtype=np.float64)
    ahba_cnt = np.log1p(load_ahba_sample_counts(valid_ids))

    # Build clean clinical subgroup maps
    broca_anom_mask = cohort["wab_type"].isin(["Broca", "Anomic"]).to_numpy()
    y_ba = (cohort.loc[broca_anom_mask, "wab_type"] == "Broca").astype(float).to_numpy()
    t_broca_vs_anomic = fit_subgroup_rlsm_t(cohort, X_load_cov, broca_anom_mask, y_ba)

    noglobal_mask = cohort["is_nonfluent"].notna().to_numpy() & (cohort["wab_type"] != "Global").to_numpy()
    y_ng = cohort.loc[noglobal_mask, "is_nonfluent"].astype(float).to_numpy()
    t_nf_excl_global = fit_subgroup_rlsm_t(cohort, X_load_cov, noglobal_mask, y_ng)

    nf_full = sub_roi["nf_t_fulladj"].to_numpy(dtype=np.float64)
    ridge_nf_vol = ridge_df["ridge_nf_voladj"].to_numpy(dtype=np.float64)
    ridge_nf_demo = ridge_df["ridge_nf_demo"].to_numpy(dtype=np.float64)

    conf_all = np.column_stack([inc, mni_y, vol_roi, ahba_cnt])
    nf_full_resid_all = residualize_1d(nf_full, conf_all)
    ridge_nf_vol_resid_all = residualize_1d(ridge_nf_vol, conf_all)

    test_maps = [
        ("incidence_MCA_bias [NegCtrl]", inc),
        ("sev_t_fulladj", sub_roi["sev_t_fulladj"].to_numpy(dtype=np.float64)),
        ("nf_t_fulladj", nf_full),
        ("nf_fulladj_resid_MCA_Y_Vol_AHBAcnt", nf_full_resid_all),
        ("Broca(85)_vs_Anomic(61)_fulladj", t_broca_vs_anomic),
        ("NonFluent_exclGlobal_vs_Fluent", t_nf_excl_global),
        ("ridge_nf_demo", ridge_nf_demo),
        ("ridge_nf_voladj", ridge_nf_vol),
        ("ridge_nf_voladj_resid_AllConf", ridge_nf_vol_resid_all),
    ]

    print("\n================ [1/4] Genome-Mean-Centered (Relative) Cell-Type MSR Stress Test (5000 perms) ================", flush=True)
    rng = np.random.default_rng(2026)
    n_perm = 5000

    summary_rows = []
    saved_rel_data = {}

    for mname, vec in test_maps:
        df_ct, gmean, r_obs, R_null, r_rel, R_rel = eval_celltypes_relative(vec, X_ahba, dist_sub, cell_idxs, n_perm, rng)
        ct_map = df_ct.set_index("cell_type")

        row_sum = {
            "map_name": mname,
            "genome_mean_r": round(gmean, 4),
            "Micro_Z_raw": round(ct_map.loc["Micro", "z_raw_sp"], 2),
            "Micro_Z_rel": round(ct_map.loc["Micro", "z_rel_sp"], 2),
            "Micro_FDR_rel": round(ct_map.loc["Micro", "fdr_rel_sp"], 4),
            "Endo_Z_rel": round(ct_map.loc["Endo", "z_rel_sp"], 2),
            "Endo_FDR_rel": round(ct_map.loc["Endo", "fdr_rel_sp"], 4),
            "NeuroIn_Z_rel": round(ct_map.loc["Neuro-In", "z_rel_sp"], 2),
            "NeuroEx_Z_rel": round(ct_map.loc["Neuro-Ex", "z_rel_sp"], 2),
        }
        summary_rows.append(row_sum)

        if mname in ("nf_t_fulladj", "ridge_nf_voladj", "Broca(85)_vs_Anomic(61)_fulladj"):
            saved_rel_data[mname] = (df_ct, r_obs, r_rel, R_rel)

    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(os.path.join(OUT_DIR, "celltype_relative_stress_test.csv"), index=False)
    print(sum_df.to_string(index=False), flush=True)

    print("\n================ [2/4] Detailed 7-Cell-Type Relative Profile (nf_t_fulladj vs ridge_nf_voladj) ================", flush=True)
    for key in ["nf_t_fulladj", "Broca(85)_vs_Anomic(61)_fulladj", "ridge_nf_voladj"]:
        print(f"\n  >>> {key} <<<", flush=True)
        df_ct = saved_rel_data[key][0]
        print(df_ct[["cell_type", "n_genes", "raw_mean_r", "rel_delta_r", "z_raw_sp", "z_rel_sp", "p_rel_sp", "fdr_rel_sp"]].to_string(index=False), flush=True)

    print("\n================ [3/4] Relative-Centered GO BP & Reactome Enrichment on ridge_nf_voladj ================", flush=True)
    _, r_obs_rv, r_rel_rv, R_rel_rv = saved_rel_data["ridge_nf_voladj"]
    for lib_name, fname in [("GO_BP", "GO_Biological_Process_2023.gmt"), ("Reactome", "Reactome_2022.gmt")]:
        pdf = run_relative_pathway_enrichment(os.path.join(GMT_DIR, fname), ahba_set, gene_to_idx, r_rel_rv, R_rel_rv)
        pdf.to_csv(os.path.join(OUT_DIR, f"ridge_nf_voladj_relative_{lib_name}.csv"), index=False)
        n_fdr05 = int((pdf["fdr_rel_sp"] < 0.05).sum())
        n_fdr10 = int((pdf["fdr_rel_sp"] < 0.10).sum())
        print(f"  [{lib_name}] Tested: {len(pdf)} | FDR<0.05: {n_fdr05} | FDR<0.10: {n_fdr10}", flush=True)
        for _, pr in pdf.head(8).iterrows():
            print(f"    {pr['pathway'][:64]:64s} | n={int(pr['n_genes']):3d} | Z_rel={pr['z_rel_sp']:+.2f} | P={pr['p_rel_sp']:.4f} | FDR={pr['fdr_rel_sp']:.3f}", flush=True)

    # Top individual Microglia & Endothelial marker genes correlated with ridge_nf_voladj
    print("\n  --- Top 10 Microglia Marker Genes aligned with Non-Fluent Topography (ridge_nf_voladj) ---", flush=True)
    micro_genes = [genes[i] for i in cell_idxs["Micro"]]
    micro_r = [r_obs_rv[i] for i in cell_idxs["Micro"]]
    micro_df = pd.DataFrame({"gene_symbol": micro_genes, "pearson_r": micro_r}).sort_values("pearson_r", ascending=False)
    print(micro_df.head(10).to_string(index=False), flush=True)

    # Check GWAS cross-scale alignment on ridge_nf_voladj as well
    gwas_df = pd.read_csv(GWAS_MERGED_CSV).set_index("gene_symbol").reindex(genes).reset_index()
    print("\n  --- GWAS Cross-Scale Alignment on ridge_nf_voladj (SNP-count adjusted, 5000 MSR nulls) ---", flush=True)
    for tkey in ["UKB_292_1_aphasia", "FG_R13_I9_SEQULAE", "FG_R13_I9_STR", "FG_R13_KRA_SPEECH"]:
        gz = pd.to_numeric(gwas_df[f"{tkey}_acat_z"], errors="coerce").to_numpy(dtype=np.float64)
        ns = pd.to_numeric(gwas_df[f"{tkey}_n_snps"], errors="coerce").to_numpy(dtype=np.float64)
        v = np.isfinite(gz) & np.isfinite(ns) & (ns > 0)
        C = np.log1p(ns[v])[:, None]
        g_res = zscore_1d(residualize_1d(gz[v], C))
        r_res = zscore_1d(residualize_1d(r_obs_rv[v], C))
        X_c = np.column_stack([np.ones(int(np.sum(v))), C])
        B_null, _, _, _ = np.linalg.lstsq(X_c, R_rel_rv[v, :], rcond=None)
        R_res = zscore_cols(R_rel_rv[v, :] - X_c @ B_null)
        obs_pr = float(np.mean(g_res * r_res))
        null_pr = np.mean(g_res[:, None] * R_res, axis=0)
        z_pr = (obs_pr - float(np.mean(null_pr))) / max(float(np.std(null_pr)), 1e-12)
        p_pr = float((1 + np.sum(np.abs(null_pr - np.mean(null_pr)) >= abs(obs_pr - np.mean(null_pr)))) / (n_perm + 1))
        print(f"    {tkey:22s} | partial_r={obs_pr:+.4f} | Z_sp={z_pr:+.2f} | P_sp={p_pr:.4f}", flush=True)

    run_multimodal_prediction(cohort, X_load_cov, jhu_df)
    print(f"\n[ALL DONE] Stress-test tables saved to: {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()