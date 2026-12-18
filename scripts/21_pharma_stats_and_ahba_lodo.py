import os
import glob
import time
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import kruskal, f as f_dist, t as t_dist, chi2_contingency
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

BASE_DIR = os.environ.get("PSA_PROJECT_DIR", ".")
OUT_V2_DIR = os.path.join(BASE_DIR, "outputs", "upgrade_v2")
OUT_V3_DIR = os.path.join(BASE_DIR, "outputs", "expansion_v3")
CONN_DIR = os.path.join(BASE_DIR, "ref_data", "connectome")

COHORT_CSV = os.path.join(BASE_DIR, "outputs", "lsm", "arc_qc_cohort.csv")
RLSM_ROI_CSV = os.path.join(BASE_DIR, "outputs", "lsm", "rlsm_lh100_results.csv")
RIDGE_CSV = os.path.join(BASE_DIR, "outputs", "diagnostics", "ridge_rlsm_lh89_maps.csv")
SPATIAL_NPZ = os.path.join(BASE_DIR, "outputs", "spatial_nulls", "lh100_spatial_null_basis.npz")
AHBA_LH_CSV = os.path.join(BASE_DIR, "outputs", "ahba_schaefer200_LH100.csv")
AHBA_COUNTS_CSV = os.path.join(BASE_DIR, "outputs", "ahba_schaefer200_sample_counts.csv")
CELLTYPE_CSV = os.path.join(BASE_DIR, "ref_data", "gene_sets", "celltypes_7class_AHBA15633.csv")
SCHAEFER_2MM_PATH = os.path.join(
    BASE_DIR, "ref_data", "atlas", "schaefer_2018",
    "Schaefer2018_200Parcels_7Networks_order_FSLMNI152_2mm.nii.gz"
)
SCHAEFER_INFO_CSV = os.path.join(BASE_DIR, "ref_data", "atlas", "schaefer200_info.csv")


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


def ancova_omnibus(y, group_series, cov_mat):
    """Nested OLS F-test (Type-III omnibus effect of group controlling for cov_mat)."""
    y = np.asarray(y, dtype=np.float64)
    dummies = pd.get_dummies(group_series, drop_first=True, dtype=float).to_numpy()
    n = len(y)
    X_red = np.column_stack([np.ones(n), cov_mat])
    X_full = np.column_stack([X_red, dummies])
    df1 = dummies.shape[1]
    df2 = n - X_full.shape[1]

    b_red, _, _, _ = np.linalg.lstsq(X_red, y, rcond=None)
    sse_red = float(np.sum((y - X_red @ b_red) ** 2))
    b_full, _, _, _ = np.linalg.lstsq(X_full, y, rcond=None)
    sse_full = float(np.sum((y - X_full @ b_full) ** 2))

    ss_grp = max(sse_red - sse_full, 0.0)
    f_val = (ss_grp / df1) / max(sse_full / df2, 1e-12)
    p_val = float(f_dist.sf(f_val, df1, df2))
    eta2_p = ss_grp / max(sse_red, 1e-12)
    return f_val, p_val, eta2_p, df1, df2


def ancova_binary_contrast(y, bin_x, cov_mat):
    """Exact covariate-adjusted contrast between bin_x==1 and bin_x==0."""
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(bin_x, dtype=np.float64)
    n = len(y)
    X = np.column_stack([np.ones(n), x, cov_mat])
    model = sm.OLS(y, X).fit()
    beta = float(model.params[1])
    t_val = float(model.tvalues[1])
    p_val = float(model.pvalues[1])
    df_r = int(model.df_resid)
    # Covariate-adjusted standardized mean difference (Cohen's d_adj)
    d_adj = beta / max(np.sqrt(model.mse_resid), 1e-12)
    partial_r = t_val / np.sqrt(t_val ** 2 + df_r)
    return beta, d_adj, partial_r, t_val, p_val


def step1_pharma_statistical_tests():
    print("\n================ [1/3] Covariate-Adjusted Statistical Tests: Pharmacotherapy Target Stratification ================", flush=True)
    cohort = pd.read_csv(COHORT_CSV)
    pharma = pd.read_csv(os.path.join(OUT_V3_DIR, "patient_pharmacotherapy_target_scores.csv"), index_col=0).reindex(cohort["participant_id"])

    drug_cols = [
        "Cholinergic (Donepezil/Galantamine)",
        "Serotonergic (Fluoxetine/Escitalopram)",
        "Noradrenergic (Atomoxetine/Amphetamine)",
        "Dopaminergic (Bromocriptine/Levodopa)",
        "Glutamatergic (Memantine)",
        "Neuro-Immune/Vascular Axis",
    ]
    five_drug_cols = drug_cols[:5]

    # Covariates: Volume + Age + Sex + log(Days)
    vol = pd.to_numeric(cohort["mni_lesion_ml"], errors="coerce").to_numpy(dtype=np.float64)
    age = pd.to_numeric(cohort["age_at_stroke"], errors="coerce")
    age = age.fillna(age.median()).to_numpy(dtype=np.float64)
    sex = cohort["sex"].astype(str).str.strip().str.upper().map({"M": 1.0, "F": 0.0}).fillna(1.0).to_numpy(dtype=np.float64)
    days = np.log1p(np.clip(pd.to_numeric(cohort["wab_days"], errors="coerce").fillna(cohort["wab_days"].median()), 0, None)).to_numpy(dtype=np.float64)
    C_full = np.column_stack([vol, age, sex, days])

    wab = pharma["wab_type"].astype(str).to_numpy()

    # 1A. Omnibus tests across 6 groups (5 subtypes + Non-Aphasic, N=217) & 5 aphasia subtypes only (N=189)
    mask_6 = np.isin(wab, ["Global", "Broca", "Conduction", "Wernicke", "Anomic", "Non-Aphasic"])
    mask_5 = np.isin(wab, ["Global", "Broca", "Conduction", "Wernicke", "Anomic"])

    omni_rows = []
    for col in drug_cols:
        y = pharma[col].to_numpy(dtype=np.float64)
        # Kruskal-Wallis (unadjusted, 6 groups)
        grp_vals_6 = [y[mask_6 & (wab == g)] for g in ["Global", "Broca", "Conduction", "Wernicke", "Anomic", "Non-Aphasic"]]
        h6, p_kw6 = kruskal(*grp_vals_6)
        # ANCOVA (Vol+Age+Sex+Days adjusted, 6 groups & 5 aphasia subtypes)
        f6, p6, e2_6, df1_6, df2_6 = ancova_omnibus(y[mask_6], wab[mask_6], C_full[mask_6])
        f5, p5, e2_5, df1_5, df2_5 = ancova_omnibus(y[mask_5], wab[mask_5], C_full[mask_5])
        omni_rows.append({
            "target_axis": col,
            "KW6_H": round(float(h6), 2),
            "KW6_P": p_kw6,
            "ANCOVA6_F": round(f6, 2),
            "ANCOVA6_eta2p": round(e2_6, 3),
            "ANCOVA6_P": p6,
            "ANCOVA5_F": round(f5, 2),
            "ANCOVA5_eta2p": round(e2_5, 3),
            "ANCOVA5_P": p5,
        })
    omni_df = pd.DataFrame(omni_rows)
    omni_df["KW6_FDR"] = multipletests(omni_df["KW6_P"], method="fdr_bh")[1]
    omni_df["ANCOVA6_FDR"] = multipletests(omni_df["ANCOVA6_P"], method="fdr_bh")[1]
    omni_df["ANCOVA5_FDR"] = multipletests(omni_df["ANCOVA5_P"], method="fdr_bh")[1]
    omni_df.to_csv(os.path.join(OUT_V3_DIR, "pharma_stratification_ancova_omnibus.csv"), index=False)

    disp_omni = omni_df.copy()
    for pc in ["KW6_P", "KW6_FDR", "ANCOVA6_P", "ANCOVA6_FDR", "ANCOVA5_P", "ANCOVA5_FDR"]:
        disp_omni[pc] = disp_omni[pc].apply(lambda x: f"{x:.2e}" if x < 0.001 else f"{x:.4f}")
    print("  --- [1A] Omnibus Stratification Tests (6 Groups N=217 & 5 Aphasia Subtypes N=189; Full Vol+Demo ANCOVA) ---", flush=True)
    print(disp_omni[["target_axis", "KW6_H", "KW6_FDR", "ANCOVA6_F", "ANCOVA6_eta2p", "ANCOVA6_FDR", "ANCOVA5_F", "ANCOVA5_eta2p", "ANCOVA5_FDR"]].to_string(index=False), flush=True)

    # 1B. Direct Planned Clinical Contrasts (All Vol+Age+Sex+Days Adjusted)
    contrasts = [
        ("All Non-Fluent (n=102) vs Fluent (n=90)", cohort["is_nonfluent"].notna().to_numpy(), cohort["is_nonfluent"].fillna(0).to_numpy()),
        ("Anterior NF (Broca+Global, n=99) vs Posterior Fl (Cond+Wern, n=32)", np.isin(wab, ["Broca", "Global", "Conduction", "Wernicke"]), np.isin(wab, ["Broca", "Global"]).astype(float)),
        ("Aphasic (n=192) vs Non-Aphasic Stroke (n=28)", np.ones(len(cohort), dtype=bool), cohort["is_nonfluent"].notna().astype(float).to_numpy()),
    ]
    con_rows = []
    for cname, m_sub, bx in contrasts:
        sub_p = []
        tmp = []
        for col in drug_cols:
            y = pharma[col].to_numpy(dtype=np.float64)
            beta, d_adj, pr, tv, pv = ancova_binary_contrast(y[m_sub], bx[m_sub], C_full[m_sub])
            sub_p.append(pv)
            tmp.append({"contrast": cname, "target_axis": col, "adj_diff_Z": round(beta, 2), "cohens_d_adj": round(d_adj, 2), "partial_r": round(pr, 3), "t_val": round(tv, 2), "p_val": pv})
        _, fdrs, _, _ = multipletests(sub_p, method="fdr_bh")
        for row, fv in zip(tmp, fdrs):
            row["fdr"] = fv
            con_rows.append(row)
    con_df = pd.DataFrame(con_rows)
    con_df.to_csv(os.path.join(OUT_V3_DIR, "pharma_stratification_planned_contrasts.csv"), index=False)

    print("\n  --- [1B] Covariate-Adjusted Planned Clinical Contrasts (Vol + Age + Sex + Days) ---", flush=True)
    for cname in con_df["contrast"].unique():
        sub = con_df[con_df["contrast"] == cname].copy()
        sub["p_str"] = sub["p_val"].apply(lambda x: f"{x:.2e}" if x < 0.001 else f"{x:.4f}")
        sub["fdr_str"] = sub["fdr"].apply(lambda x: f"{x:.2e}" if x < 0.001 else f"{x:.4f}")
        print(f"\n  >>> {cname} <<<", flush=True)
        print(sub[["target_axis", "adj_diff_Z", "cohens_d_adj", "partial_r", "t_val", "p_str", "fdr_str"]].to_string(index=False), flush=True)

    # 1C. Patient-Level Dominant Pharmacotherapy Target Assignment across Subtypes
    aph_df = pharma[mask_5].copy()
    aph_df["top_drug_target"] = aph_df[five_drug_cols].idxmax(axis=1)
    ct = pd.crosstab(aph_df["wab_type"], aph_df["top_drug_target"]).reindex(["Global", "Broca", "Conduction", "Wernicke", "Anomic"])
    chi2, p_chi, dof, _ = chi2_contingency(ct)
    ct_pct = (ct.div(ct.sum(axis=1), axis=0) * 100.0).round(1)
    ct_pct.to_csv(os.path.join(OUT_V3_DIR, "pharma_dominant_target_pct_by_subtype.csv"))
    print(f"\n  --- [1C] Dominant Individual Pharmacotherapy Axis (%) by Subtype (Chi2={chi2:.2f}, df={dof}, P={p_chi:.4f}) ---", flush=True)
    print(ct_pct.to_string(), flush=True)


def locate_ahba_donor_dirs():
    """Fast bounded search for cached abagen normalized_microarray_donor* directories."""
    roots = [
        BASE_DIR,
        os.path.join(os.path.expanduser("~"), "abagen-data"),
        os.path.join(os.path.expanduser("~"), ".cache"),
        os.path.join(os.path.expanduser("~"), "Downloads"),
        os.path.join(os.path.expanduser("~"), "Documents"),
    ]
    env_dir = os.environ.get("ABAGEN_DATA")
    if env_dir:
        roots.insert(0, env_dir)

    for rt in roots:
        if not rt or not os.path.isdir(rt):
            continue
        for pat in [
            "normalized_microarray_donor*",
            "*/normalized_microarray_donor*",
            "*/*/normalized_microarray_donor*",
            "*/*/*/normalized_microarray_donor*",
        ]:
            hits = sorted([d for d in glob.glob(os.path.join(rt, pat)) if os.path.isdir(d)])
            if len(hits) >= 2:
                return hits
    return []


def prepare_ahba_targets_and_masks():
    cohort = pd.read_csv(COHORT_CSV)
    lesion_200 = pd.read_csv(os.path.join(OUT_V2_DIR, "arc_schaefer200_lesion_load.csv"), index_col=0).reindex(cohort["participant_id"]).to_numpy(dtype=np.float64)
    d200 = pd.read_csv(os.path.join(OUT_V2_DIR, "wholebrain200_disconnectome_maps.csv"))
    fc_200 = np.load(os.path.join(CONN_DIR, "enigma_hcp_fc_schaefer200.npy"))
    fc_pos = np.maximum(fc_200, 0.0)
    np.fill_diagonal(fc_pos, 0.0)
    fc_norm = fc_pos / np.maximum(fc_pos.sum(axis=0, keepdims=True), 1e-8)
    fc_mca = lesion_200.mean(axis=0) @ fc_norm
    fc_sev_res_lh = residualize_1d(d200["FC_LNM_sev_fulladj (200)"].to_numpy(), fc_mca[:, None])[:100]

    roi_lh = pd.read_csv(RLSM_ROI_CSV).sort_values("id").reset_index(drop=True)
    cov_mask = roi_lh["sufficient_coverage"].astype(bool).to_numpy()
    valid_ids = roi_lh.loc[cov_mask, "id"].to_numpy(dtype=int)
    ridge_df = pd.read_csv(RIDGE_CSV).sort_values("id").reset_index(drop=True)
    ridge_vec = ridge_df["ridge_nf_voladj"].to_numpy(dtype=np.float64)

    sp = np.load(SPATIAL_NPZ)
    dist_lh100 = sp["dist_mm"].astype(np.float64)
    roi_ids_100 = sp["roi_ids"].astype(int)
    id_to_pos = {int(rid): i for i, rid in enumerate(roi_ids_100)}
    pos89 = np.array([id_to_pos[int(rid)] for rid in valid_ids], dtype=int)

    ct_df = pd.read_csv(CELLTYPE_CSV)
    ct_df = ct_df[ct_df["in_ahba_15633"].astype(bool)]
    micro_only = set(ct_df.loc[ct_df["cell_type"] == "Micro", "gene_symbol"]) - set(ct_df.loc[ct_df["cell_type"] == "Endo", "gene_symbol"])
    endo_only = set(ct_df.loc[ct_df["cell_type"] == "Endo", "gene_symbol"]) - set(ct_df.loc[ct_df["cell_type"] == "Micro", "gene_symbol"])
    return fc_sev_res_lh, ridge_vec, pos89, valid_ids, dist_lh100, micro_only, endo_only


def step2_donor_coverage_threshold_sensitivity():
    print("\n================ [2/3] AHBA Multi-Donor Parcel-Coverage Sensitivity (5,000 MSR Nulls) ================", flush=True)
    fc_sev_res_lh, ridge_vec, pos89, valid_ids, dist_lh100, micro_only, endo_only = prepare_ahba_targets_and_masks()

    ahba = pd.read_csv(AHBA_LH_CSV, index_col=0)
    ahba.index = ahba.index.astype(int)
    ahba = ahba.sort_index()
    X_full = ahba.to_numpy(dtype=np.float64)
    genes = list(ahba.columns)
    g2i = {g: i for i, g in enumerate(genes)}
    m_idx = [g2i[g] for g in micro_only if g in g2i]
    e_idx = [g2i[g] for g in endo_only if g in g2i]

    cnt_df = pd.read_csv(AHBA_COUNTS_CSV, index_col=0)
    cnt_df.index = cnt_df.index.astype(int)
    cnt_lh = cnt_df.reindex(range(1, 101)).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    n_donors_per_parcel = (cnt_lh > 0).sum(axis=1).to_numpy(dtype=int)
    print(f"  LH-100 donor coverage distribution (parcel count by # donors): {pd.Series(n_donors_per_parcel).value_counts().sort_index().to_dict()}", flush=True)

    rng = np.random.default_rng(2026)
    n_perm = 5000
    rows = []
    for min_d in [0, 2, 3, 4, 5]:
        # 1) PLS1 on FC_Sev_residMCA_LH100 subsetted to parcels with >= min_d donors
        sel100 = np.flatnonzero(n_donors_per_parcel >= min_d)
        X_s = zscore_cols(X_full[sel100, :])
        y_s = zscore_1d(fc_sev_res_lh[sel100])
        Yn_s = generate_msr_nulls(y_s, dist_lh100[np.ix_(sel100, sel100)], n_perm, rng)
        r_s = (X_s.T @ y_s) / float(len(sel100))
        Rn_s = (X_s.T @ Yn_s) / float(len(sel100))
        w_s = r_s / np.linalg.norm(r_s)
        pls1_r2 = float(np.corrcoef(zscore_1d(X_s @ w_s), y_s)[0, 1]) ** 2
        Wn_s = Rn_s / np.maximum(np.linalg.norm(Rn_s, axis=0, keepdims=True), 1e-12)
        T1n = zscore_cols(X_s @ Wn_s)
        r2n = (np.sum(T1n * Yn_s, axis=0) / float(len(sel100))) ** 2
        p_pls1 = float((1 + np.sum(r2n >= pls1_r2)) / (n_perm + 1))

        # 2) Micro & Endo exclusive enrichment on ridge_nf_voladj subsetted to >= min_d donors
        keep89 = np.flatnonzero(n_donors_per_parcel[pos89] >= min_d)
        sel89_orig = pos89[keep89]
        X_r = zscore_cols(X_full[sel89_orig, :])
        y_r = zscore_1d(ridge_vec[keep89])
        Yn_r = generate_msr_nulls(y_r, dist_lh100[np.ix_(sel89_orig, sel89_orig)], n_perm, rng)
        r_r = (X_r.T @ y_r) / float(len(keep89))
        Rn_r = (X_r.T @ Yn_r) / float(len(keep89))
        r_rel = r_r - float(np.mean(r_r))
        Rn_rel = Rn_r - np.mean(Rn_r, axis=0, keepdims=True)

        def czp(idxs):
            om = float(np.mean(r_rel[idxs]))
            nm = np.mean(Rn_rel[idxs, :], axis=0)
            mu, sd = float(np.mean(nm)), max(float(np.std(nm)), 1e-12)
            return (om - mu) / sd, float((1 + np.sum(np.abs(nm - mu) >= abs(om - mu))) / (n_perm + 1))

        mz, mp = czp(m_idx)
        ez, ep = czp(e_idx)
        rows.append({
            "min_donors": f">={min_d}" if min_d > 0 else "All (incl. interp)",
            "n_LH100": int(len(sel100)),
            "PLS1_R2%": round(pls1_r2 * 100, 1),
            "PLS1_P_sp": round(p_pls1, 4),
            "n_LH89": int(len(keep89)),
            "Micro_Z": round(mz, 2),
            "Micro_P": round(mp, 4),
            "Endo_Z": round(ez, 2),
            "Endo_P": round(ep, 4),
        })

    cov_df = pd.DataFrame(rows)
    cov_df.to_csv(os.path.join(OUT_V3_DIR, "ahba_donor_coverage_sensitivity.csv"), index=False)
    print(cov_df.to_string(index=False), flush=True)


def step3_true_lodo_if_cached():
    print("\n================ [3/3] AHBA 6-Donor True Leave-One-Donor-Out (LODO) Scan ================", flush=True)
    donor_dirs = locate_ahba_donor_dirs()
    if not donor_dirs:
        print("  [INFO] No cached raw 'normalized_microarray_donor*' folders found on disk (already covered by parcel donor-coverage sensitivity above).", flush=True)
        return

    print(f"  [FOUND] {len(donor_dirs)} cached AHBA donor folders in: {os.path.dirname(donor_dirs[0])}", flush=True)
    parent = os.path.dirname(donor_dirs[0])
    abagen_root = os.path.dirname(parent) if os.path.basename(parent).lower() == "microarray" else parent

    try:
        import abagen
        fc_sev_res_lh, ridge_vec, pos89, valid_ids, dist_lh100, micro_only, endo_only = prepare_ahba_targets_and_masks()
        print(f"  Running abagen.get_expression_data(return_donors=True, data_dir='{abagen_root}') ...", flush=True)
        donor_exprs = abagen.get_expression_data(
            SCHAEFER_2MM_PATH,
            atlas_info=SCHAEFER_INFO_CSV,
            data_dir=abagen_root,
            lr_mirror="bidirectional",
            missing="interpolate",
            return_donors=True,
            verbose=0,
        )
        donor_ids = sorted(donor_exprs.keys())
        common_genes = sorted(set.intersection(*[set(donor_exprs[d].columns) for d in donor_ids]))
        g2i = {g: i for i, g in enumerate(common_genes)}
        m_idx = [g2i[g] for g in micro_only if g in g2i]
        e_idx = [g2i[g] for g in endo_only if g in g2i]
        stack_lh = {d: donor_exprs[d].loc[range(1, 101), common_genes].to_numpy(dtype=np.float64) for d in donor_ids}

        rng = np.random.default_rng(2026)
        n_perm = 2000
        y_sev_z = zscore_1d(fc_sev_res_lh)
        Yn_sev = generate_msr_nulls(y_sev_z, dist_lh100, n_perm, rng)
        y_rid_z = zscore_1d(ridge_vec)
        Yn_rid = generate_msr_nulls(y_rid_z, dist_lh100[np.ix_(pos89, pos89)], n_perm, rng)

        lodo_rows = []
        for drop_d in ["None (All 6)"] + donor_ids:
            keep = [d for d in donor_ids if d != drop_d]
            mean_100 = np.nanmean(np.stack([stack_lh[d] for d in keep], axis=0), axis=0)
            X100 = zscore_cols(mean_100)
            X89 = zscore_cols(mean_100[pos89, :])

            r_s = (X100.T @ y_sev_z) / 100.0
            Rn_s = (X100.T @ Yn_sev) / 100.0
            w_s = r_s / np.linalg.norm(r_s)
            pls1_r2 = float(np.corrcoef(zscore_1d(X100 @ w_s), y_sev_z)[0, 1]) ** 2
            Wn_s = Rn_s / np.maximum(np.linalg.norm(Rn_s, axis=0, keepdims=True), 1e-12)
            T1n = zscore_cols(X100 @ Wn_s)
            r2n = (np.sum(T1n * Yn_sev, axis=0) / 100.0) ** 2
            p_pls1 = float((1 + np.sum(r2n >= pls1_r2)) / (n_perm + 1))

            r_r = (X89.T @ y_rid_z) / 89.0
            Rn_r = (X89.T @ Yn_rid) / 89.0
            r_rel = r_r - float(np.mean(r_r))
            Rn_rel = Rn_r - np.mean(Rn_r, axis=0, keepdims=True)

            def czp(idxs):
                om = float(np.mean(r_rel[idxs]))
                nm = np.mean(Rn_rel[idxs, :], axis=0)
                mu, sd = float(np.mean(nm)), max(float(np.std(nm)), 1e-12)
                return (om - mu) / sd, float((1 + np.sum(np.abs(nm - mu) >= abs(om - mu))) / (n_perm + 1))

            mz, mp = czp(m_idx)
            ez, ep = czp(e_idx)
            lodo_rows.append({
                "dropped_donor": drop_d,
                "PLS1_R2%": round(pls1_r2 * 100, 1),
                "PLS1_P_sp": round(p_pls1, 4),
                "Micro_Z": round(mz, 2),
                "Micro_P": round(mp, 4),
                "Endo_Z": round(ez, 2),
                "Endo_P": round(ep, 4),
            })

        lodo_df = pd.DataFrame(lodo_rows)
        lodo_df.to_csv(os.path.join(OUT_V3_DIR, "ahba_leave_one_donor_out_sensitivity.csv"), index=False)
        print(lodo_df.to_string(index=False), flush=True)
    except Exception as e:
        print(f"  [WARN] LODO execution skipped due to: {e}", flush=True)


if __name__ == "__main__":
    t0 = time.time()
    step1_pharma_statistical_tests()
    step2_donor_coverage_threshold_sensitivity()
    step3_true_lodo_if_cached()
    print(f"\n[ALL DONE] Script 21 completed in {time.time() - t0:.1f}s -> {OUT_V3_DIR}", flush=True)