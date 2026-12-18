import os
import json
import time
import argparse
import warnings
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.cross_decomposition import PLSRegression
from statsmodels.stats.multitest import multipletests

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

BASE_DIR = os.environ.get("PSA_PROJECT_DIR", ".")
LSM_ROI_CSV = os.path.join(BASE_DIR, "outputs", "lsm", "rlsm_lh100_results.csv")
LSM_SUMMARY_JSON = os.path.join(BASE_DIR, "outputs", "lsm", "lsm_run_summary.json")
AHBA_LH_CSV = os.path.join(BASE_DIR, "outputs", "ahba_schaefer200_LH100.csv")
SPATIAL_NPZ = os.path.join(BASE_DIR, "outputs", "spatial_nulls", "lh100_spatial_null_basis.npz")
CELLTYPE_CSV = os.path.join(BASE_DIR, "ref_data", "gene_sets", "celltypes_7class_AHBA15633.csv")
GENE_DIR = os.path.join(BASE_DIR, "ref_data", "gene_sets")
GMT_DIR = os.path.join(GENE_DIR, "gmt")
GWAS_MERGED_CSV = os.path.join(BASE_DIR, "outputs", "gwas_genes", "gwas_gene_scores_AHBA15633_merged.csv")
REG_LOG_CSV = os.path.join(BASE_DIR, "outputs", "registration_log.csv")
OUT_TX_DIR = os.path.join(BASE_DIR, "outputs", "transcriptomics")


def zscore_1d(arr):
    a = np.asarray(arr, dtype=np.float64)
    sd = np.std(a, ddof=0)
    if sd < 1e-12:
        return np.zeros_like(a)
    return (a - np.mean(a)) / sd


def zscore_cols(mat):
    m = np.asarray(mat, dtype=np.float64)
    mu = np.mean(m, axis=0, keepdims=True)
    sd = np.std(m, axis=0, ddof=0, keepdims=True)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (m - mu) / sd


def compute_morans_i(y_z, W_sub):
    """Moran's I for standardized vector y_z given symmetric zero-diag weight matrix W_sub."""
    n = len(y_z)
    w_sum = np.sum(W_sub)
    if w_sum <= 0:
        return np.nan
    num = float(y_z @ W_sub @ y_z)
    den = float(y_z @ y_z)
    if den <= 0:
        return np.nan
    return (n / w_sum) * (num / den)


def generate_msr_nulls(y_z, dist_sub, n_perm, rng):
    """
    Singleton Moran Spectral Randomization (Wagner & Dray, 2015).
    Preserves exact spatial autocorrelation power spectrum and Moran's I across all scales.
    """
    k = len(y_z)
    W = np.zeros((k, k), dtype=np.float64)
    off = ~np.eye(k, dtype=bool)
    W[off] = 1.0 / np.maximum(dist_sub[off], 1e-6)
    W = W / np.sum(W) * k

    H = np.eye(k) - np.ones((k, k)) / float(k)
    M = 0.5 * ((H @ W @ H) + (H @ W @ H).T)
    eigvals, eigvecs = np.linalg.eigh(M)

    # Project centered y_z onto MEM eigenvectors and apply random sign flips
    proj = eigvecs.T @ y_z  # (k,)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(k, n_perm))
    Y_null = eigvecs @ (proj[:, None] * signs)  # (k, n_perm)
    Y_null = zscore_cols(Y_null)

    obs_mi = compute_morans_i(y_z, W)
    null_mi = np.array([compute_morans_i(Y_null[:, j], W) for j in range(min(n_perm, 200))])
    return Y_null, obs_mi, float(np.mean(null_mi)), float(np.std(null_mi))


def pls1_analysis_and_bootstrap(X_z, y_z, Y_null, n_boot, rng):
    """
    Exact PLS1 regression with spatial-null permutation and ROI bootstrap.
    For 1D outcome y_z, PLS1 weight w1 is strictly proportional to X_z^T y_z.
    """
    k, n_genes = X_z.shape

    # Cross-check with sklearn PLSRegression(n_components=2)
    pls_sk = PLSRegression(n_components=2, scale=False)
    pls_sk.fit(X_z, y_z)
    t1_sk = pls_sk.x_scores_[:, 0]
    t2_sk = pls_sk.x_scores_[:, 1]
    r1_sk = float(np.corrcoef(t1_sk, y_z)[0, 1])
    r2_sk = float(np.corrcoef(t2_sk, y_z)[0, 1])
    r2_pls1_sk = r1_sk ** 2
    r2_pls2_sk = r2_sk ** 2

    # Vectorized exact PLS1 (sign aligned so corr(t1, y_z) > 0)
    r_obs = (X_z.T @ y_z) / float(k)  # Per-gene Pearson r with y_z
    w_obs = r_obs / np.linalg.norm(r_obs)
    t1_obs = X_z @ w_obs
    t1_z = zscore_1d(t1_obs)
    corr_t1_y = float(np.corrcoef(t1_z, y_z)[0, 1])
    r2_pls1 = corr_t1_y ** 2

    # Spatial-null permutation for PLS1 R^2 and per-gene Pearson r
    R_null = (X_z.T @ Y_null) / float(k)  # (n_genes, n_perm)
    norms = np.linalg.norm(R_null, axis=0, keepdims=True)
    W_null = R_null / np.maximum(norms, 1e-12)
    T1_null = X_z @ W_null  # (k, n_perm)
    T1_null_z = zscore_cols(T1_null)
    corr_null = np.sum(T1_null_z * Y_null, axis=0) / float(k)
    r2_null = corr_null ** 2

    p_pls1_spatial = float((1 + np.sum(r2_null >= r2_pls1)) / (len(r2_null) + 1))
    z_pls1_spatial = float((r2_pls1 - np.mean(r2_null)) / max(np.std(r2_null), 1e-12))

    # Two-sided per-gene spatial-null p-value and Z-score
    p_gene_spatial = (1.0 + np.sum(np.abs(R_null) >= np.abs(r_obs)[:, None], axis=1)) / float(R_null.shape[1] + 1)
    null_mean_g = np.mean(R_null, axis=1)
    null_sd_g = np.maximum(np.std(R_null, axis=1), 1e-12)
    z_gene_spatial = (r_obs - null_mean_g) / null_sd_g

    # ROI bootstrap for PLS1 weight stability Z-scores (streamed variance to stay low-RAM)
    w_sum = np.zeros(n_genes, dtype=np.float64)
    w_sq = np.zeros(n_genes, dtype=np.float64)
    for _ in range(n_boot):
        idx = rng.integers(0, k, size=k)
        Xb = zscore_cols(X_z[idx, :])
        yb = zscore_1d(y_z[idx])
        rb = (Xb.T @ yb) / float(k)
        nrm = np.linalg.norm(rb)
        if nrm > 1e-12:
            wb = rb / nrm
            if np.dot(wb, w_obs) < 0:
                wb = -wb
            w_sum += wb
            w_sq += wb * wb
    w_mean = w_sum / float(n_boot)
    w_var = np.maximum((w_sq / float(n_boot)) - w_mean * w_mean, 1e-16)
    w_sd = np.sqrt(w_var)
    boot_z = w_obs / w_sd

    return {
        "r2_pls1": r2_pls1,
        "r2_pls1_sklearn": r2_pls1_sk,
        "r2_pls2_sklearn": r2_pls2_sk,
        "corr_t1_y": corr_t1_y,
        "p_pls1_spatial": p_pls1_spatial,
        "z_pls1_spatial": z_pls1_spatial,
        "r2_null": r2_null,
        "t1_z": t1_z,
        "r_obs": r_obs,
        "w_obs": w_obs,
        "boot_z": boot_z,
        "z_gene_spatial": z_gene_spatial,
        "p_gene_spatial": p_gene_spatial,
        "R_null": R_null,
    }


def eval_gene_sets_spatial(gene_sets_dict, gene_to_idx, r_obs, R_null, rng, n_gene_perm=5000):
    """
    Evaluate enrichment of a dict of gene sets against BOTH:
    (1) Spatial autocorrelation-preserving nulls (R_null) [primary, Fulcher et al. 2021]
    (2) Random gene-label permutations [secondary reference]
    """
    n_genes = len(r_obs)
    n_perm = R_null.shape[1]
    names = []
    sizes = []
    rows_sp = []
    cols_sp = []
    vals_sp = []

    for r_i, (name, gset) in enumerate(gene_sets_dict.items()):
        idxs = [gene_to_idx[g] for g in gset if g in gene_to_idx]
        if len(idxs) < 5:
            continue
        names.append(name)
        sizes.append(len(idxs))
        w = 1.0 / float(len(idxs))
        rows_sp.extend([len(names) - 1] * len(idxs))
        cols_sp.extend(idxs)
        vals_sp.extend([w] * len(idxs))

    if not names:
        return pd.DataFrame()

    G = sparse.csr_matrix((vals_sp, (rows_sp, cols_sp)), shape=(len(names), n_genes), dtype=np.float64)
    obs_means = np.asarray(G @ r_obs).ravel()
    null_means = np.asarray(G @ R_null)  # (n_sets, n_perm)

    null_mu = np.mean(null_means, axis=1)
    null_sd = np.maximum(np.std(null_means, axis=1), 1e-12)
    z_sp = (obs_means - null_mu) / null_sd
    p_sp_pos = (1.0 + np.sum(null_means >= obs_means[:, None], axis=1)) / float(n_perm + 1)
    p_sp_neg = (1.0 + np.sum(null_means <= obs_means[:, None], axis=1)) / float(n_perm + 1)
    p_sp_two = (1.0 + np.sum(np.abs(null_means - null_mu[:, None]) >= np.abs(obs_means - null_mu)[:, None], axis=1)) / float(n_perm + 1)

    _, fdr_sp_two, _, _ = multipletests(p_sp_two, method="fdr_bh")

    # Optional gene-label permutation (used for small curated sets like cell types / HPO)
    z_gp = np.full(len(names), np.nan)
    p_gp_two = np.full(len(names), np.nan)
    if n_gene_perm > 0 and len(names) <= 30:
        for i, sz in enumerate(sizes):
            rand_idx = rng.integers(0, n_genes, size=(n_gene_perm, sz))
            rm = np.mean(r_obs[rand_idx], axis=1)
            mu_g = np.mean(rm)
            sd_g = max(np.std(rm), 1e-12)
            z_gp[i] = (obs_means[i] - mu_g) / sd_g
            p_gp_two[i] = (1.0 + np.sum(np.abs(rm - mu_g) >= abs(obs_means[i] - mu_g))) / float(n_gene_perm + 1)

    res = pd.DataFrame({
        "gene_set": names,
        "n_genes_ahba": sizes,
        "mean_r_obs": obs_means,
        "z_spatial": z_sp,
        "p_spatial_two": p_sp_two,
        "p_spatial_pos": p_sp_pos,
        "p_spatial_neg": p_sp_neg,
        "fdr_spatial_two": fdr_sp_two,
        "z_geneperm": z_gp,
        "p_geneperm_two": p_gp_two,
    })
    return res.sort_values("z_spatial", key=np.abs, ascending=False).reset_index(drop=True)


def load_gmt_filtered(gmt_path, ahba_set, min_size=15, max_size=500):
    sets = {}
    if not os.path.exists(gmt_path):
        return sets
    with open(gmt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            term = parts[0].strip()
            genes = {g.split(",")[0].strip() for g in parts[2:] if g.strip()} & ahba_set
            if min_size <= len(genes) <= max_size:
                sets[term] = genes
    return sets


def residualize_matrix(Y, C):
    """Regress out columns of C (including intercept) from 1D or 2D array Y."""
    X = np.column_stack([np.ones(len(Y)), C])
    beta, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)
    return Y - X @ beta


def eval_gwas_cross_scale(gwas_df, r_obs, R_null):
    """
    Test cross-scale alignment between cortical transcriptomic signature (r_obs & |r_obs|)
    and gene-level GWAS ACAT Z-scores across 4 traits, controlling for log1p(n_snps)
    and calibrated against MSR spatial nulls.
    """
    traits = [
        ("UKB_292_1_aphasia", "UKB Aphasia/Speech (PheCode 292.1)", None),
        ("FG_R13_I9_SEQULAE", "FinnGen Cerebrovascular Sequelae (I9_SEQULAE)", None),
        ("FG_R13_I9_SEQULAE_adj_STR", "FinnGen Sequelae | Adjusted for Stroke (I9_STR)", "FG_R13_I9_STR"),
        ("FG_R13_I9_STR", "FinnGen Stroke Control (I9_STR)", None),
        ("FG_R13_KRA_SPEECH", "FinnGen Dev/Psych Speech Control (KRA_SPEECH)", None),
    ]

    n_perm = R_null.shape[1]
    records = []

    for key, desc, adj_trait in traits:
        base_key = "FG_R13_I9_SEQULAE" if key == "FG_R13_I9_SEQULAE_adj_STR" else key
        z_col = f"{base_key}_acat_z"
        p_col = f"{base_key}_acat_p"
        n_col = f"{base_key}_n_snps"
        if z_col not in gwas_df.columns:
            continue

        gz = pd.to_numeric(gwas_df[z_col], errors="coerce").to_numpy(dtype=np.float64)
        gp = pd.to_numeric(gwas_df[p_col], errors="coerce").to_numpy(dtype=np.float64)
        ns = pd.to_numeric(gwas_df[n_col], errors="coerce").to_numpy(dtype=np.float64)
        valid = np.isfinite(gz) & np.isfinite(ns) & (ns > 0)

        if adj_trait is not None:
            gz_adj = pd.to_numeric(gwas_df[f"{adj_trait}_acat_z"], errors="coerce").to_numpy(dtype=np.float64)
            valid = valid & np.isfinite(gz_adj)
            C = np.column_stack([np.log1p(ns[valid]), gz_adj[valid]])
        else:
            C = np.log1p(ns[valid])[:, None]

        gz_v = gz[valid]
        gp_v = gp[valid]
        r_v = r_obs[valid]
        R_v = R_null[valid, :]

        # 1) Signed partial correlation: GWAS Z vs cortical transcriptomic r (controlling for gene SNP count)
        g_res = zscore_1d(residualize_matrix(gz_v, C))
        r_res = zscore_1d(residualize_matrix(r_v, C))
        R_res = zscore_cols(residualize_matrix(R_v, C))
        pr_signed_obs = float(np.mean(g_res * r_res))
        pr_signed_null = np.mean(g_res[:, None] * R_res, axis=0)
        z_signed_sp = float((pr_signed_obs - np.mean(pr_signed_null)) / max(np.std(pr_signed_null), 1e-12))
        p_signed_sp = float((1 + np.sum(np.abs(pr_signed_null - np.mean(pr_signed_null)) >= abs(pr_signed_obs - np.mean(pr_signed_null)))) / (n_perm + 1))

        # 2) Unsigned partial correlation: GWAS Z vs |cortical transcriptomic r| (tests magnitude convergence)
        ar_res = zscore_1d(residualize_matrix(np.abs(r_v), C))
        aR_res = zscore_cols(residualize_matrix(np.abs(R_v), C))
        pr_abs_obs = float(np.mean(g_res * ar_res))
        pr_abs_null = np.mean(g_res[:, None] * aR_res, axis=0)
        z_abs_sp = float((pr_abs_obs - np.mean(pr_abs_null)) / max(np.std(pr_abs_null), 1e-12))
        p_abs_sp = float((1 + np.sum(pr_abs_null >= pr_abs_obs)) / (n_perm + 1))

        # 3) Enrichment of nominal GWAS hits (ACAT p < 0.05) in cortical transcriptomic r
        sig_mask = gp_v < 0.05
        n_sig = int(np.sum(sig_mask))
        if n_sig >= 10:
            obs_hit_mean = float(np.mean(r_v[sig_mask]))
            null_hit_mean = np.mean(R_v[sig_mask, :], axis=0)
            z_hit_sp = float((obs_hit_mean - np.mean(null_hit_mean)) / max(np.std(null_hit_mean), 1e-12))
            p_hit_sp = float((1 + np.sum(np.abs(null_hit_mean - np.mean(null_hit_mean)) >= abs(obs_hit_mean - np.mean(null_hit_mean)))) / (n_perm + 1))
        else:
            obs_hit_mean, z_hit_sp, p_hit_sp = np.nan, np.nan, np.nan

        records.append({
            "trait_key": key,
            "description": desc,
            "n_genes_mapped": int(np.sum(valid)),
            "n_gwas_p05": n_sig,
            "partial_r_signed": pr_signed_obs,
            "z_spatial_signed": z_signed_sp,
            "p_spatial_signed": p_signed_sp,
            "partial_r_abs": pr_abs_obs,
            "z_spatial_abs": z_abs_sp,
            "p_spatial_abs_one_sided": p_abs_sp,
            "gwas_p05_mean_r": obs_hit_mean,
            "gwas_p05_z_spatial": z_hit_sp,
            "gwas_p05_p_spatial": p_hit_sp,
        })

    return pd.DataFrame(records)


def save_overview_plot(target_col, mode_tag, y_z, pls_res, cell_df, gobp_df, hpo_df, gwas_df, out_png):
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))

    # Panel A: PLS1 score vs RLSM t-stat
    ax = axes[0, 0]
    ax.scatter(pls_res["t1_z"], y_z, alpha=0.8, edgecolors="k", linewidths=0.5, color="steelblue")
    m, b = np.polyfit(pls_res["t1_z"], y_z, 1)
    xs = np.linspace(pls_res["t1_z"].min(), pls_res["t1_z"].max(), 50)
    ax.plot(xs, m * xs + b, color="crimson", lw=1.6)
    ax.set_xlabel("PLS1 Transcriptomic Score (Z)")
    ax.set_ylabel(f"Cortical RLSM Map: {target_col} (Z)")
    ax.set_title(
        f"A. PLS1 Coupling ({mode_tag})\n"
        f"R2={pls_res['r2_pls1']*100:.1f}%, r={pls_res['corr_t1_y']:.3f}, P_spatial={pls_res['p_pls1_spatial']:.4f}"
    )

    # Panel B: 7 Cell Types (Spatial-null Z)
    ax = axes[0, 1]
    cdf = cell_df.sort_values("z_spatial")
    colors = ["crimson" if z > 0 else "royalblue" for z in cdf["z_spatial"]]
    ax.barh(cdf["gene_set"], cdf["z_spatial"], color=colors, alpha=0.85)
    ax.axvline(0, color="black", lw=0.8)
    ax.axvline(1.96, color="gray", ls="--", lw=0.8)
    ax.axvline(-1.96, color="gray", ls="--", lw=0.8)
    ax.set_xlabel("Spatial-Null Calibrated Enrichment Z")
    ax.set_title("B. 7 Cortical Cell-Type Enrichment (MSR Spatial Null)")

    # Panel C: Top GO BP Pathways (Top 5 positive + Top 5 negative)
    ax = axes[1, 0]
    if len(gobp_df) > 0:
        top_pos = gobp_df.nlargest(5, "z_spatial")
        top_neg = gobp_df.nsmallest(5, "z_spatial")
        gshow = pd.concat([top_neg, top_pos], ignore_index=True).drop_duplicates("gene_set").sort_values("z_spatial")
        short_names = [s.split(" (GO:")[0][:42] for s in gshow["gene_set"]]
        cols = ["crimson" if z > 0 else "royalblue" for z in gshow["z_spatial"]]
        ax.barh(short_names, gshow["z_spatial"], color=cols, alpha=0.85)
        ax.axvline(0, color="black", lw=0.8)
        ax.axvline(1.96, color="gray", ls="--", lw=0.8)
        ax.axvline(-1.96, color="gray", ls="--", lw=0.8)
    ax.set_xlabel("Spatial-Null Calibrated Enrichment Z")
    ax.set_title("C. Top GO Biological Processes (MSR Spatial Null)")

    # Panel D: Cross-scale HPO & GWAS Alignment
    ax = axes[1, 1]
    labels_d, zvals_d = [], []
    if len(hpo_df) > 0:
        for _, r in hpo_df.iterrows():
            labels_d.append(f"HPO: {r['gene_set']}")
            zvals_d.append(r["z_spatial"])
    if len(gwas_df) > 0:
        for _, r in gwas_df.iterrows():
            labels_d.append(f"GWAS(signed): {r['trait_key']}")
            zvals_d.append(r["z_spatial_signed"])
    if labels_d:
        y_pos = np.arange(len(labels_d))
        cols = ["darkorange" if "HPO:" in lb else "teal" for lb in labels_d]
        ax.barh(y_pos, zvals_d, color=cols, alpha=0.85)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels_d, fontsize=8.5)
        ax.axvline(0, color="black", lw=0.8)
        ax.axvline(1.96, color="gray", ls="--", lw=0.8)
        ax.axvline(-1.96, color="gray", ls="--", lw=0.8)
    ax.set_xlabel("Spatial-Null Calibrated Z-score")
    ax.set_title("D. Prior HPO & Human GWAS Cross-Scale Validation")

    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def run_for_target(
    target_col, roi_df, ahba_df, dist_full, roi_ids_full,
    cell_sets, hpo_sets, gmt_libs, gwas_df,
    n_perm, n_boot, mode_tag, seed=42
):
    print(f"\n======================================================================", flush=True)
    print(f"  TARGET MAP: {target_col}  |  Mode: {mode_tag}", flush=True)
    print(f"======================================================================", flush=True)
    t0 = time.time()
    rng = np.random.default_rng(seed)

    out_sub = os.path.join(OUT_TX_DIR, target_col)
    os.makedirs(out_sub, exist_ok=True)

    # Filter to LH parcels passing lesion coverage and having finite t-stat
    valid_mask = roi_df["sufficient_coverage"].astype(bool) & np.isfinite(roi_df[target_col])
    sub_roi = roi_df.loc[valid_mask].copy().reset_index(drop=True)
    valid_ids = sub_roi["id"].to_numpy(dtype=np.int32)
    k = len(valid_ids)

    # Align distance submatrix and AHBA expression matrix strictly by ROI id
    id_to_pos = {int(rid): idx for idx, rid in enumerate(roi_ids_full)}
    pos_idx = [id_to_pos[int(rid)] for rid in valid_ids]
    dist_sub = dist_full[np.ix_(pos_idx, pos_idx)]

    X_raw = ahba_df.loc[valid_ids].to_numpy(dtype=np.float64)
    y_raw = sub_roi[target_col].to_numpy(dtype=np.float64)
    X_z = zscore_cols(X_raw)
    y_z = zscore_1d(y_raw)

    genes = list(ahba_df.columns)
    gene_to_idx = {g: i for i, g in enumerate(genes)}

    # 1) Spatial-autocorrelation-preserving Moran Spectral Randomization (MSR) nulls
    Y_null, obs_mi, null_mi_mu, null_mi_sd = generate_msr_nulls(y_z, dist_sub, n_perm, rng)
    print(f"  [1/5] Covered LH ROIs: {k}/100 | Moran's I: obs={obs_mi:.4f}, MSR nulls={null_mi_mu:.4f} +/- {null_mi_sd:.4f}", flush=True)

    # 2) PLS1 + Bootstrap + Per-gene spatial nulls
    pls_res = pls1_analysis_and_bootstrap(X_z, y_z, Y_null, n_boot, rng)
    print(
        f"  [2/5] PLS1 R2={pls_res['r2_pls1']*100:.2f}% (sklearn={pls_res['r2_pls1_sklearn']*100:.2f}%, PLS2={pls_res['r2_pls2_sklearn']*100:.2f}%) | "
        f"r(PLS1,y)={pls_res['corr_t1_y']:.3f} | Z_spatial={pls_res['z_pls1_spatial']:.2f} | P_spatial={pls_res['p_pls1_spatial']:.4f}",
        flush=True,
    )

    _, fdr_gene_sp, _, _ = multipletests(pls_res["p_gene_spatial"], method="fdr_bh")
    gene_tbl = pd.DataFrame({
        "gene_symbol": genes,
        "pearson_r": pls_res["r_obs"],
        "pls1_weight": pls_res["w_obs"],
        "pls1_boot_z": pls_res["boot_z"],
        "z_spatial": pls_res["z_gene_spatial"],
        "p_spatial_two": pls_res["p_gene_spatial"],
        "fdr_spatial": fdr_gene_sp,
    })
    gene_tbl.to_csv(os.path.join(out_sub, "gene_pls1_weights.csv"), index=False)

    roi_scores_df = sub_roi[["id", "label", "yeo7_network", "incidence_5pct", target_col]].copy()
    roi_scores_df["target_z"] = y_z
    roi_scores_df["pls1_score_z"] = pls_res["t1_z"]
    roi_scores_df.to_csv(os.path.join(out_sub, "roi_pls1_scores.csv"), index=False)

    n_boot_pos = int(np.sum(gene_tbl["pls1_boot_z"] >= 3.0))
    n_boot_neg = int(np.sum(gene_tbl["pls1_boot_z"] <= -3.0))
    n_sp05 = int(np.sum(gene_tbl["p_spatial_two"] < 0.05))
    print(f"        Genes |boot_Z|>=3: +{n_boot_pos} / -{n_boot_neg} | Nominal P_spatial<0.05: {n_sp05}", flush=True)

    # 3) 7 Cell-type enrichment
    cell_df = eval_gene_sets_spatial(cell_sets, gene_to_idx, pls_res["r_obs"], pls_res["R_null"], rng, n_gene_perm=5000)
    cell_df.to_csv(os.path.join(out_sub, "enrichment_celltypes_7class.csv"), index=False)
    print("  [3/5] 7 Cortical Cell-Type Enrichment (Spatial-Null Calibrated):", flush=True)
    print(cell_df[["gene_set", "n_genes_ahba", "mean_r_obs", "z_spatial", "p_spatial_two", "fdr_spatial_two", "z_geneperm"]].to_string(index=False), flush=True)

    # 4) HPO & Pathway (GO BP, GO CC, Reactome) enrichment
    hpo_df = eval_gene_sets_spatial(hpo_sets, gene_to_idx, pls_res["r_obs"], pls_res["R_null"], rng, n_gene_perm=5000)
    hpo_df.to_csv(os.path.join(out_sub, "enrichment_hpo_prior.csv"), index=False)
    print("  [4/5] Prior HPO Gene-Set Enrichment:", flush=True)
    print(hpo_df[["gene_set", "n_genes_ahba", "mean_r_obs", "z_spatial", "p_spatial_two", "z_geneperm"]].to_string(index=False), flush=True)

    gobp_df = pd.DataFrame()
    for lib_name, gdict in gmt_libs.items():
        pdf = eval_gene_sets_spatial(gdict, gene_to_idx, pls_res["r_obs"], pls_res["R_null"], rng, n_gene_perm=0)
        pdf.to_csv(os.path.join(out_sub, f"enrichment_{lib_name}.csv"), index=False)
        n_fdr05 = int((pdf["fdr_spatial_two"] < 0.05).sum()) if len(pdf) > 0 else 0
        n_p01 = int((pdf["p_spatial_two"] < 0.01).sum()) if len(pdf) > 0 else 0
        print(f"        Pathway [{lib_name}]: {len(pdf)} terms tested | P_spatial<0.01: {n_p01} | FDR<0.05: {n_fdr05}", flush=True)
        if len(pdf) > 0:
            top3 = pdf.head(3)[["gene_set", "n_genes_ahba", "z_spatial", "p_spatial_two", "fdr_spatial_two"]]
            for _, tr in top3.iterrows():
                print(f"          - {tr['gene_set'][:65]} (n={int(tr['n_genes_ahba'])}, Z_sp={tr['z_spatial']:+.2f}, P_sp={tr['p_spatial_two']:.4f}, FDR={tr['fdr_spatial_two']:.3f})", flush=True)
        if lib_name == "GO_BP":
            gobp_df = pdf

    # 5) Cross-scale GWAS alignment
    gwas_res = eval_gwas_cross_scale(gwas_df, pls_res["r_obs"], pls_res["R_null"])
    gwas_res.to_csv(os.path.join(out_sub, "validation_gwas_cross_scale.csv"), index=False)
    print("  [5/5] Cross-Scale Human GWAS Validation (SNP-count adjusted, MSR Spatial Null):", flush=True)
    print(
        gwas_res[[
            "trait_key", "n_genes_mapped", "partial_r_signed", "z_spatial_signed", "p_spatial_signed",
            "partial_r_abs", "z_spatial_abs", "p_spatial_abs_one_sided"
        ]].to_string(index=False),
        flush=True,
    )

    # Save overview figure & run summary JSON
    out_png = os.path.join(out_sub, f"overview_{target_col}.png")
    save_overview_plot(target_col, mode_tag, y_z, pls_res, cell_df, gobp_df, hpo_df, gwas_res, out_png)

    meta = {
        "target_col": target_col,
        "mode_tag": mode_tag,
        "n_rois_covered": int(k),
        "n_perm_msr": int(n_perm),
        "n_boot": int(n_boot),
        "morans_i_obs": round(obs_mi, 4),
        "morans_i_null_mean": round(null_mi_mu, 4),
        "pls1_r2": round(pls_res["r2_pls1"], 5),
        "pls2_r2": round(pls_res["r2_pls2_sklearn"], 5),
        "pls1_corr": round(pls_res["corr_t1_y"], 4),
        "pls1_z_spatial": round(pls_res["z_pls1_spatial"], 3),
        "pls1_p_spatial": round(pls_res["p_pls1_spatial"], 5),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(os.path.join(out_sub, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"  [DONE] {target_col} finished in {meta['elapsed_sec']}s -> {out_sub}", flush=True)
    return meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-perm", type=int, default=1000, help="Number of MSR spatial-null permutations (use 5000 for final run)")
    parser.add_argument("--n-boot", type=int, default=500, help="Number of ROI bootstrap iterations (use 1000 for final run)")
    parser.add_argument("--targets", nargs="+", default=["sev_t_fulladj", "sev_t_voladj", "nf_t_fulladj"], help="RLSM target columns to analyze")
    args = parser.parse_args()

    os.makedirs(OUT_TX_DIR, exist_ok=True)
    mode_tag = "UNKNOWN"
    if os.path.exists(LSM_SUMMARY_JSON):
        with open(LSM_SUMMARY_JSON, "r", encoding="utf-8") as f:
            mode_tag = json.load(f).get("mode", "UNKNOWN")

    print(f"Loading core matrices (Mode: {mode_tag}, n_perm={args.n_perm}, n_boot={args.n_boot}) ...", flush=True)
    roi_df = pd.read_csv(LSM_ROI_CSV).sort_values("id").reset_index(drop=True)
    ahba_df = pd.read_csv(AHBA_LH_CSV, index_col=0)
    ahba_df.index = ahba_df.index.astype(int)
    ahba_genes = list(ahba_df.columns)
    ahba_set = set(ahba_genes)

    sp_npz = np.load(SPATIAL_NPZ)
    roi_ids_full = sp_npz["roi_ids"].astype(int)
    dist_full = sp_npz["dist_mm"].astype(np.float64)

    # Load 7 cell-type marker sets
    ct_df = pd.read_csv(CELLTYPE_CSV)
    ct_df = ct_df[ct_df["in_ahba_15633"].astype(bool)]
    cell_sets = {ct: set(g["gene_symbol"]) for ct, g in ct_df.groupby("cell_type")}

    # Load HPO prior sets
    hpo_files = {
        "HP0002381_Aphasia": os.path.join(GENE_DIR, "hpo_HP0002381_aphasia_genes.csv"),
        "HP0002463_LanguageImp": os.path.join(GENE_DIR, "hpo_HP0002463_language_impairment_genes.csv"),
        "HP0001260_DysarthriaCtrl": os.path.join(GENE_DIR, "hpo_HP0001260_dysarthria_control_genes.csv"),
    }
    hpo_sets = {}
    for label, fp in hpo_files.items():
        if os.path.exists(fp):
            hd = pd.read_csv(fp)
            hpo_sets[label] = set(hd.loc[hd["in_ahba_15633"].astype(bool), "gene_symbol"])

    # Load offline GMT pathway libraries
    gmt_libs = {
        "GO_BP": load_gmt_filtered(os.path.join(GMT_DIR, "GO_Biological_Process_2023.gmt"), ahba_set),
        "GO_CC": load_gmt_filtered(os.path.join(GMT_DIR, "GO_Cellular_Component_2023.gmt"), ahba_set),
        "Reactome": load_gmt_filtered(os.path.join(GMT_DIR, "Reactome_2022.gmt"), ahba_set),
    }

    # Load merged GWAS gene scores aligned to AHBA gene order
    gwas_df = pd.read_csv(GWAS_MERGED_CSV).set_index("gene_symbol").reindex(ahba_genes).reset_index()

    all_meta = []
    for i, tcol in enumerate(args.targets):
        if tcol not in roi_df.columns:
            print(f"  [WARN] Target column not found in RLSM table: {tcol}", flush=True)
            continue
        m = run_for_target(
            tcol, roi_df, ahba_df, dist_full, roi_ids_full,
            cell_sets, hpo_sets, gmt_libs, gwas_df,
            args.n_perm, args.n_boot, mode_tag, seed=42 + i
        )
        all_meta.append(m)

    pd.DataFrame(all_meta).to_csv(os.path.join(OUT_TX_DIR, "all_targets_summary.csv"), index=False)
    print(f"\n================ Script 07 Completed ({len(all_meta)} targets) ================", flush=True)

    if os.path.exists(REG_LOG_CSV):
        rlog = pd.read_csv(REG_LOG_CSV)
        ok_df = rlog[rlog["status"] == "OK"]
        n_done = len(rlog)
        mean_sec = float(ok_df["elapsed_sec"].mean()) if len(ok_df) > 0 else 90.0
        rem_hrs = (228 - n_done) * mean_sec / 3600.0
        print(f"[ARC Reg Status] Done: {n_done}/228 | OK: {len(ok_df)} | Err: {n_done - len(ok_df)} | Avg: {mean_sec:.1f}s/sub | Est. remaining: {rem_hrs:.2f} h", flush=True)


if __name__ == "__main__":
    main()