import os
import itertools
import warnings
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import kruskal, mannwhitneyu, chi2_contingency, pearsonr
from sklearn.linear_model import RidgeCV
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

BASE_DIR = os.environ.get("PSA_PROJECT_DIR", ".")
OUT_V2_DIR = os.path.join(BASE_DIR, "outputs", "upgrade_v2")
OUT_FIN_DIR = os.path.join(BASE_DIR, "outputs", "final_tables")
os.makedirs(OUT_FIN_DIR, exist_ok=True)

COHORT_CSV = os.path.join(BASE_DIR, "outputs", "lsm", "arc_qc_cohort.csv")
LH_LOAD_CSV = os.path.join(BASE_DIR, "outputs", "lsm", "arc_lh100_lesion_load.csv")
RLSM_ROI_CSV = os.path.join(BASE_DIR, "outputs", "lsm", "rlsm_lh100_results.csv")
RIDGE_CSV = os.path.join(BASE_DIR, "outputs", "diagnostics", "ridge_rlsm_lh89_maps.csv")
LH_META_CSV = os.path.join(BASE_DIR, "outputs", "spatial_nulls", "schaefer200_LH100_metadata.csv")
SPATIAL_NPZ = os.path.join(BASE_DIR, "outputs", "spatial_nulls", "lh100_spatial_null_basis.npz")
AHBA_LH_CSV = os.path.join(BASE_DIR, "outputs", "ahba_schaefer200_LH100.csv")
AHBA_COUNTS_CSV = os.path.join(BASE_DIR, "outputs", "ahba_schaefer200_sample_counts.csv")
CELLTYPE_CSV = os.path.join(BASE_DIR, "ref_data", "gene_sets", "celltypes_7class_AHBA15633.csv")
GENE_DIR = os.path.join(BASE_DIR, "ref_data", "gene_sets")
GMT_DIR = os.path.join(GENE_DIR, "gmt")
GWAS_MERGED_CSV = os.path.join(BASE_DIR, "outputs", "gwas_genes", "gwas_gene_scores_AHBA15633_merged.csv")
CONN_DIR = os.path.join(BASE_DIR, "ref_data", "connectome")

REC_SYSTEM_MAP = {
    "Serotonin (5-HT)": ["5HT1a", "5HT1b", "5HT2a", "5HT4", "5HT6", "5HTT"],
    "Acetylcholine (ACh)": ["A4B2", "M1", "VAChT"],
    "Dopamine (DA)": ["D1", "D2", "DAT"],
    "Norepinephrine (NE)": ["NET"],
    "Glutamate (Glu)": ["NMDA", "mGluR5"],
    "GABA": ["GABAa"],
    "Cannabinoid (CB1)": ["CB1"],
    "Opioid (MOR)": ["MOR"],
    "Histamine (H3)": ["H3"],
}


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


def ols_r2(X, y):
    if X.shape[1] == 0:
        return 0.0
    Q, _ = np.linalg.qr(X)
    return float(np.sum((Q.T @ y) ** 2) / len(y))


def exact_group_dominance(X_z, y_z, group_indices):
    """Exact Shapley / Total Dominance across M=9 neurotransmitter systems (2^9 = 512 subsets)."""
    group_names = list(group_indices.keys())
    m = len(group_names)
    # Precompute R^2 for every subset bitmask (0 .. 2^m - 1)
    r2_cache = np.zeros(1 << m, dtype=np.float64)
    for mask in range(1, 1 << m):
        cols = []
        for b in range(m):
            if mask & (1 << b):
                cols.extend(group_indices[group_names[b]])
        r2_cache[mask] = ols_r2(X_z[:, cols], y_z)

    # Compute exact Shapley value (total dominance) for each system
    import math
    dom = np.zeros(m, dtype=np.float64)
    for i in range(m):
        bit_i = 1 << i
        for mask in range(1 << m):
            if mask & bit_i:
                continue
            s = bin(mask).count("1")
            weight = math.factorial(s) * math.factorial(m - s - 1) / math.factorial(m)
            dom[i] += weight * (r2_cache[mask | bit_i] - r2_cache[mask])

    total_r2 = r2_cache[(1 << m) - 1]
    rows = []
    for i, gname in enumerate(group_names):
        rows.append({
            "system": gname,
            "n_receptors": len(group_indices[gname]),
            "dominance_R2_pct": round(dom[i] * 100, 2),
            "rel_share_pct": round((dom[i] / max(total_r2, 1e-12)) * 100, 1),
        })
    return pd.DataFrame(rows).sort_values("dominance_R2_pct", ascending=False).reset_index(drop=True), total_r2


def mc_receptor_dominance(X_z, y_z, rec_names, n_perm=8000, seed=42):
    """Unbiased Monte Carlo Shapley dominance for all 19 individual receptors via Gram-Schmidt."""
    rng = np.random.default_rng(seed)
    n, p = X_z.shape
    contrib = np.zeros(p, dtype=np.float64)
    y_norm2 = float(y_z @ y_z)

    for _ in range(n_perm):
        order = rng.permutation(p)
        # Incremental orthogonalization (modified Gram-Schmidt)
        Q = np.zeros((n, p), dtype=np.float64)
        for step, j in enumerate(order):
            v = X_z[:, j].copy()
            if step > 0:
                proj = Q[:, :step].T @ v
                v -= Q[:, :step] @ proj
            nrm = np.linalg.norm(v)
            if nrm > 1e-10:
                q = v / nrm
                Q[:, step] = q
                c = float(q @ y_z)
                contrib[j] += (c * c) / y_norm2

    dom = contrib / float(n_perm)
    total_r2 = float(np.sum(dom))
    r_uni = (X_z.T @ y_z) / float(n)
    rows = []
    for j, nm in enumerate(rec_names):
        rows.append({
            "receptor": nm,
            "univariate_r": round(float(r_uni[j]), 3),
            "dominance_R2_pct": round(dom[j] * 100, 2),
            "rel_share_pct": round((dom[j] / max(total_r2, 1e-12)) * 100, 1),
        })
    return pd.DataFrame(rows).sort_values("dominance_R2_pct", ascending=False).reset_index(drop=True)


def step1_generate_table1():
    print("\n================ [1/4] Generating Publication-Ready Table 1 (ARC Clean Cohort, N=220) ================", flush=True)
    df = pd.read_csv(COHORT_CSV)
    # Assign mutually exclusive clinical group
    def assign_group(row):
        if row["is_nonfluent"] == 1.0:
            return "Non-Fluent Aphasia"
        if row["is_nonfluent"] == 0.0:
            return "Fluent Aphasia"
        return "Non-Aphasic Stroke"

    df["clinical_group"] = df.apply(assign_group, axis=1)
    df["sex_clean"] = df["sex"].astype(str).str.strip().str.upper()

    groups = ["All Patients", "Non-Fluent Aphasia", "Fluent Aphasia", "Non-Aphasic Stroke"]
    print("  Subgroup counts:", df["clinical_group"].value_counts().to_dict(), flush=True)
    print("  Detailed WAB types:", df["wab_type"].fillna("None/NA").value_counts().to_dict(), flush=True)

    def fmt_med_iqr(s):
        s = pd.to_numeric(s, errors="coerce").dropna()
        return f"{s.median():.1f} ({s.quantile(0.25):.1f}-{s.quantile(0.75):.1f})"

    def fmt_mean_sd(s):
        s = pd.to_numeric(s, errors="coerce").dropna()
        return f"{s.mean():.1f} +/- {s.std():.1f}"

    sub_dfs = {
        "All Patients": df,
        "Non-Fluent Aphasia": df[df["clinical_group"] == "Non-Fluent Aphasia"],
        "Fluent Aphasia": df[df["clinical_group"] == "Fluent Aphasia"],
        "Non-Aphasic Stroke": df[df["clinical_group"] == "Non-Aphasic Stroke"],
    }

    rows = []
    # N
    rows.append({"Characteristic": "Sample size, n (%)", **{g: f"{len(sub_dfs[g])} ({len(sub_dfs[g])/len(df)*100:.1f}%)" for g in groups}, "P_NF_vs_F": "-", "P_3group": "-"})

    # Continuous variables
    for col, label, use_mean in [
        ("age_at_stroke", "Age at stroke, years [Mean +/- SD]", True),
        ("wab_days", "Time post-stroke, days [Median (IQR)]", False),
        ("mni_lesion_ml", "MNI lesion volume, mL [Median (IQR)]", False),
        ("wab_aq", "WAB-R Aphasia Quotient [Median (IQR)]", False),
    ]:
        fn = fmt_mean_sd if use_mean else fmt_med_iqr
        nf_v = pd.to_numeric(sub_dfs["Non-Fluent Aphasia"][col], errors="coerce").dropna()
        fl_v = pd.to_numeric(sub_dfs["Fluent Aphasia"][col], errors="coerce").dropna()
        na_v = pd.to_numeric(sub_dfs["Non-Aphasic Stroke"][col], errors="coerce").dropna()
        _, p_nf_f = mannwhitneyu(nf_v, fl_v, alternative="two-sided")
        _, p_3g = kruskal(nf_v, fl_v, na_v)
        rows.append({
            "Characteristic": label,
            **{g: fn(sub_dfs[g][col]) for g in groups},
            "P_NF_vs_F": f"{p_nf_f:.2e}" if p_nf_f < 0.001 else f"{p_nf_f:.4f}",
            "P_3group": f"{p_3g:.2e}" if p_3g < 0.001 else f"{p_3g:.4f}",
        })

    # Sex (% Male)
    ct_2 = pd.crosstab(df[df["clinical_group"].isin(["Non-Fluent Aphasia", "Fluent Aphasia"])]["clinical_group"],
                       df[df["clinical_group"].isin(["Non-Fluent Aphasia", "Fluent Aphasia"])]["sex_clean"] == "M")
    ct_3 = pd.crosstab(df["clinical_group"], df["sex_clean"] == "M")
    _, p_sex_2, _, _ = chi2_contingency(ct_2)
    _, p_sex_3, _, _ = chi2_contingency(ct_3)
    rows.append({
        "Characteristic": "Sex, Male, n (%)",
        **{g: f"{int((sub_dfs[g]['sex_clean']=='M').sum())} ({(sub_dfs[g]['sex_clean']=='M').mean()*100:.1f}%)" for g in groups},
        "P_NF_vs_F": f"{p_sex_2:.4f}",
        "P_3group": f"{p_sex_3:.4f}",
    })

    t1 = pd.DataFrame(rows)
    t1.to_csv(os.path.join(OUT_FIN_DIR, "Table1_ARC_Cohort_Demographics.csv"), index=False)
    print(t1.to_string(index=False), flush=True)


def step2_receptor_dominance_analysis():
    print("\n================ [2/4] Neurotransmitter Receptor Dominance Analysis (Hansen Standard) ================", flush=True)
    rec_df = pd.read_csv(os.path.join(OUT_V2_DIR, "hansen19_receptors_schaefer200_aligned.csv"), index_col=0)
    rec_names = list(rec_df.columns)
    X_rec_200 = rec_df.to_numpy(dtype=np.float64)
    d200 = pd.read_csv(os.path.join(OUT_V2_DIR, "wholebrain200_disconnectome_maps.csv"))

    # Reconstruct FC-MCA control map
    cohort = pd.read_csv(COHORT_CSV)
    lesion_200 = pd.read_csv(os.path.join(OUT_V2_DIR, "arc_schaefer200_lesion_load.csv"), index_col=0).reindex(cohort["participant_id"]).to_numpy(dtype=np.float64)
    fc_200 = np.load(os.path.join(CONN_DIR, "enigma_hcp_fc_schaefer200.npy"))
    fc_pos = np.maximum(fc_200, 0.0)
    np.fill_diagonal(fc_pos, 0.0)
    fc_norm = fc_pos / np.maximum(fc_pos.sum(axis=0, keepdims=True), 1e-8)
    fc_mca = lesion_200.mean(axis=0) @ fc_norm

    fc_sev = d200["FC_LNM_sev_fulladj (200)"].to_numpy(dtype=np.float64)
    fc_nf = d200["FC_LNM_nf_fulladj (200)"].to_numpy(dtype=np.float64)
    fc_sev_resid = residualize_1d(fc_sev, fc_mca[:, None])
    fc_nf_resid = residualize_1d(fc_nf, fc_mca[:, None])

    name_to_idx = {nm: i for i, nm in enumerate(rec_names)}
    group_indices = {sys: [name_to_idx[r] for r in rlist if r in name_to_idx] for sys, rlist in REC_SYSTEM_MAP.items()}

    targets = [
        ("FC_Sev_residMCA_LH100", fc_sev_resid[:100], X_rec_200[:100]),
        ("FC_Sev_residMCA_RH100", fc_sev_resid[100:], X_rec_200[100:]),
        ("FC_Sev_residMCA_Bilateral200", fc_sev_resid, X_rec_200),
        ("FC_NF_residMCA_LH100", fc_nf_resid[:100], X_rec_200[:100]),
        ("FC_NF_residMCA_RH100", fc_nf_resid[100:], X_rec_200[100:]),
        ("FC_NF_residMCA_Bilateral200", fc_nf_resid, X_rec_200),
    ]

    for tag, yv, Xr in targets:
        Xz = zscore_cols(Xr)
        yz = zscore_1d(yv)
        sys_df, tot_r2 = exact_group_dominance(Xz, yz, group_indices)
        ind_df = mc_receptor_dominance(Xz, yz, rec_names, n_perm=8000, seed=42)
        sys_df.to_csv(os.path.join(OUT_FIN_DIR, f"dominance_systems_{tag}.csv"), index=False)
        ind_df.to_csv(os.path.join(OUT_FIN_DIR, f"dominance_receptors_{tag}.csv"), index=False)

        if "Bilateral" in tag or "LH100" in tag:
            print(f"\n  >>> {tag} (Total 19-Receptor R2 = {tot_r2*100:.1f}%) <<<", flush=True)
            print("  [9 Neurotransmitter Systems (Exact Shapley Dominance)]:", flush=True)
            print(sys_df.head(6).to_string(index=False), flush=True)
            print("  [Top 6 Individual Receptors (Shapley Dominance)]:", flush=True)
            print(ind_df.head(6).to_string(index=False), flush=True)

    return fc_sev_resid[:100], fc_nf_resid[:100]


def step3_decode_significant_ahba_pls1(fc_sev_resid_lh100):
    print("\n================ [3/4] Deep Decoding of Significant AHBA PLS1 (FC_Sev_residMCA_LH100, 5000 MSR) ================", flush=True)
    ahba = pd.read_csv(AHBA_LH_CSV, index_col=0)
    ahba.index = ahba.index.astype(int)
    ahba = ahba.sort_index()
    X_ahba = zscore_cols(ahba.to_numpy(dtype=np.float64))
    genes = list(ahba.columns)
    ahba_set = set(genes)
    gene_to_idx = {g: i for i, g in enumerate(genes)}

    sp = np.load(SPATIAL_NPZ)
    dist_lh = sp["dist_mm"].astype(np.float64)

    rng = np.random.default_rng(2026)
    n_perm = 5000
    n_boot = 1000

    y_z = zscore_1d(fc_sev_resid_lh100)
    Y_null = generate_msr_nulls(y_z, dist_lh, n_perm, rng)

    r_obs = (X_ahba.T @ y_z) / 100.0
    R_null = (X_ahba.T @ Y_null) / 100.0

    # PLS1 R2 + Spatial Null
    w_obs = r_obs / np.linalg.norm(r_obs)
    t1_z = zscore_1d(X_ahba @ w_obs)
    pls1_r2 = float(np.corrcoef(t1_z, y_z)[0, 1]) ** 2
    W_null = R_null / np.maximum(np.linalg.norm(R_null, axis=0, keepdims=True), 1e-12)
    T1_null_z = zscore_cols(X_ahba @ W_null)
    pls1_r2_null = (np.sum(T1_null_z * Y_null, axis=0) / 100.0) ** 2
    p_pls1 = float((1 + np.sum(pls1_r2_null >= pls1_r2)) / (n_perm + 1))
    z_pls1 = float((pls1_r2 - np.mean(pls1_r2_null)) / max(np.std(pls1_r2_null), 1e-12))

    # Bootstrap weights
    w_sum = np.zeros(len(genes))
    w_sq = np.zeros(len(genes))
    for _ in range(n_boot):
        idx = rng.integers(0, 100, size=100)
        Xb = zscore_cols(X_ahba[idx, :])
        yb = zscore_1d(y_z[idx])
        rb = (Xb.T @ yb) / 100.0
        nrm = np.linalg.norm(rb)
        if nrm > 1e-12:
            wb = rb / nrm
            if np.dot(wb, w_obs) < 0:
                wb = -wb
            w_sum += wb
            w_sq += wb * wb
    w_sd = np.sqrt(np.maximum((w_sq / n_boot) - (w_sum / n_boot) ** 2, 1e-16))
    boot_z = w_obs / w_sd

    p_g_sp = (1.0 + np.sum(np.abs(R_null) >= np.abs(r_obs)[:, None], axis=1)) / float(n_perm + 1)
    _, fdr_g_sp, _, _ = multipletests(p_g_sp, method="fdr_bh")

    gtbl = pd.DataFrame({
        "gene_symbol": genes,
        "pearson_r": r_obs,
        "pls1_boot_z": boot_z,
        "p_spatial": p_g_sp,
        "fdr_spatial": fdr_g_sp,
    })
    gtbl.to_csv(os.path.join(OUT_FIN_DIR, "FC_Sev_residMCA_LH100_AHBA_genes.csv"), index=False)

    print(f"  [CONFIRMED] FC_Sev_residMCA_LH100 PLS1: R2={pls1_r2*100:.2f}%, Z_sp={z_pls1:+.2f}, P_sp={p_pls1:.4f}", flush=True)
    print(f"  Genes |boot_Z|>=3: +{int((boot_z>=3).sum())} / -{int((boot_z<=-3).sum())} | Gene-level FDR<0.05: {int((fdr_g_sp<0.05).sum())}", flush=True)

    print("\n  --- Top 10 Positive & Top 10 Negative PLS1 Genes (by |boot_Z|) ---", flush=True)
    print("  [Positive]:\n" + gtbl.nlargest(10, "pls1_boot_z")[["gene_symbol", "pearson_r", "pls1_boot_z", "p_spatial"]].to_string(index=False), flush=True)
    print("  [Negative]:\n" + gtbl.nsmallest(10, "pls1_boot_z")[["gene_symbol", "pearson_r", "pls1_boot_z", "p_spatial"]].to_string(index=False), flush=True)

    # Check key neurotransmitter receptor-encoding genes directly in AHBA
    key_rec_genes = ["SLC6A4", "HTR2A", "HTR1A", "HTR1B", "HTR4", "SLC18A3", "CHRNA4", "CHRNB2", "CHRM1", "SLC6A2", "DRD1", "DRD2", "SLC6A3", "GABRA1", "GRIN2A", "GRM5", "OPRM1", "CNR1", "HRH3"]
    sub_rg = gtbl[gtbl["gene_symbol"].isin(key_rec_genes)].sort_values("pearson_r", key=np.abs, ascending=False)
    print("\n  --- Direct Receptor-Encoding Gene Expression vs FC_Sev_residMCA_LH100 ---", flush=True)
    print(sub_rg[["gene_symbol", "pearson_r", "pls1_boot_z", "p_spatial"]].head(12).to_string(index=False), flush=True)

    # Pathway enrichment (GO BP, GO CC, Reactome) with 5,000 MSR spatial nulls
    for lib_name, fname in [
        ("GO_BP", "GO_Biological_Process_2023.gmt"),
        ("GO_CC", "GO_Cellular_Component_2023.gmt"),
        ("Reactome", "Reactome_2022.gmt"),
    ]:
        fpath = os.path.join(GMT_DIR, fname)
        names, sizes, rows_sp, cols_sp, vals_sp = [], [], [], [], []
        with open(fpath, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 3:
                    continue
                term = parts[0].strip()
                gset = {g.split(",")[0].strip() for g in parts[2:] if g.strip()} & ahba_set
                if 15 <= len(gset) <= 500:
                    idxs = [gene_to_idx[g] for g in gset]
                    names.append(term)
                    sizes.append(len(idxs))
                    w = 1.0 / len(idxs)
                    rows_sp.extend([len(names) - 1] * len(idxs))
                    cols_sp.extend(idxs)
                    vals_sp.extend([w] * len(idxs))
        G = sparse.csr_matrix((vals_sp, (rows_sp, cols_sp)), shape=(len(names), len(genes)), dtype=np.float64)
        obs_m = np.asarray(G @ r_obs).ravel()
        null_m = np.asarray(G @ R_null)
        mu = np.mean(null_m, axis=1)
        sd = np.maximum(np.std(null_m, axis=1), 1e-12)
        z_sp = (obs_m - mu) / sd
        p_sp = (1.0 + np.sum(np.abs(null_m - mu[:, None]) >= np.abs(obs_m - mu)[:, None], axis=1)) / float(n_perm + 1)
        _, fdr_sp, _, _ = multipletests(p_sp, method="fdr_bh")
        pdf = pd.DataFrame({"pathway": names, "n_genes": sizes, "mean_r": obs_m, "z_sp": z_sp, "p_sp": p_sp, "fdr_sp": fdr_sp})
        pdf = pdf.sort_values("z_sp", key=np.abs, ascending=False).reset_index(drop=True)
        pdf.to_csv(os.path.join(OUT_FIN_DIR, f"FC_Sev_residMCA_LH100_enrichment_{lib_name}.csv"), index=False)
        print(f"\n  [Pathway {lib_name}] Tested: {len(pdf)} | FDR<0.05: {int((pdf['fdr_sp']<0.05).sum())} | FDR<0.10: {int((pdf['fdr_sp']<0.10).sum())} | P<0.005: {int((pdf['p_sp']<0.005).sum())}", flush=True)
        for _, pr in pdf.head(6).iterrows():
            print(f"    {pr['pathway'][:62]:62s} | n={int(pr['n_genes']):3d} | Z={pr['z_sp']:+.2f} | P={pr['p_sp']:.4f} | FDR={pr['fdr_sp']:.3f}", flush=True)

    # Check GWAS cross-scale alignment on FC_Sev_residMCA_LH100
    gwas_df = pd.read_csv(GWAS_MERGED_CSV).set_index("gene_symbol").reindex(genes).reset_index()
    print("\n  --- GWAS Cross-Scale Alignment on FC_Sev_residMCA_LH100 (SNP-count adjusted, 5000 MSR) ---", flush=True)
    for tkey in ["UKB_292_1_aphasia", "FG_R13_I9_SEQULAE", "FG_R13_I9_STR", "FG_R13_KRA_SPEECH"]:
        gz = pd.to_numeric(gwas_df[f"{tkey}_acat_z"], errors="coerce").to_numpy(dtype=np.float64)
        ns = pd.to_numeric(gwas_df[f"{tkey}_n_snps"], errors="coerce").to_numpy(dtype=np.float64)
        v = np.isfinite(gz) & np.isfinite(ns) & (ns > 0)
        C = np.log1p(ns[v])[:, None]
        g_res = zscore_1d(residualize_1d(gz[v], C))
        r_res = zscore_1d(residualize_1d(r_obs[v], C))
        Xc = np.column_stack([np.ones(int(v.sum())), C])
        Bn, _, _, _ = np.linalg.lstsq(Xc, R_null[v, :], rcond=None)
        R_res = zscore_cols(R_null[v, :] - Xc @ Bn)
        obs_pr = float(np.mean(g_res * r_res))
        null_pr = np.mean(g_res[:, None] * R_res, axis=0)
        z_pr = (obs_pr - float(np.mean(null_pr))) / max(float(np.std(null_pr)), 1e-12)
        p_pr = float((1 + np.sum(np.abs(null_pr - np.mean(null_pr)) >= abs(obs_pr - np.mean(null_pr)))) / (n_perm + 1))
        print(f"    {tkey:22s} | partial_r={obs_pr:+.4f} | Z_sp={z_pr:+.2f} | P_sp={p_pr:.4f}", flush=True)


def step4_micro_endo_independence_and_ridge_subgroups():
    print("\n================ [4/4] Microglia vs Endothelial Independence & Subgroup Ridge Replication (5000 MSR) ================", flush=True)
    cohort = pd.read_csv(COHORT_CSV)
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
    overlap = micro_set & endo_set
    print(f"  Marker sets: Micro={len(micro_set)}, Endo={len(endo_set)}, Overlap={len(overlap)}, Micro-only={len(micro_set-overlap)}, Endo-only={len(endo_set-overlap)}", flush=True)

    test_sets = {
        "Micro_all": [gene_to_idx[g] for g in micro_set if g in gene_to_idx],
        "Micro_exclusive": [gene_to_idx[g] for g in (micro_set - endo_set) if g in gene_to_idx],
        "Endo_all": [gene_to_idx[g] for g in endo_set if g in gene_to_idx],
        "Endo_exclusive": [gene_to_idx[g] for g in (endo_set - micro_set) if g in gene_to_idx],
    }

    # Build Ridge subgroup maps (Broca vs Anomic; NonFluent excl Global vs Fluent)
    X_load = lh_load[valid_labels].to_numpy(dtype=np.float64)
    vol = pd.to_numeric(cohort["mni_lesion_ml"], errors="coerce").to_numpy(dtype=np.float64)
    age = pd.to_numeric(cohort["age_at_stroke"], errors="coerce")
    age = age.fillna(age.median()).to_numpy(dtype=np.float64)
    sex = cohort["sex"].astype(str).str.strip().str.upper().map({"M": 1.0, "F": 0.0}).fillna(1.0).to_numpy(dtype=np.float64)
    days = np.log1p(np.clip(pd.to_numeric(cohort["wab_days"], errors="coerce").fillna(cohort["wab_days"].median()), 0, None)).to_numpy(dtype=np.float64)
    C_all = np.column_stack([age, sex, days, vol])

    alphas = np.logspace(-1, 5, 40)

    def fit_ridge_sub(mask_b, y_raw):
        y_res = zscore_1d(residualize_1d(y_raw, C_all[mask_b]))
        X_std = zscore_cols(X_load[mask_b])
        mdl = RidgeCV(alphas=alphas).fit(X_std, y_res)
        return mdl.coef_.copy()

    ng_mask = cohort["is_nonfluent"].notna().to_numpy() & (cohort["wab_type"] != "Global").to_numpy()
    ridge_ng = fit_ridge_sub(ng_mask, cohort.loc[ng_mask, "is_nonfluent"].to_numpy(dtype=float))

    ba_mask = cohort["wab_type"].isin(["Broca", "Anomic"]).to_numpy()
    ridge_ba = fit_ridge_sub(ba_mask, (cohort.loc[ba_mask, "wab_type"] == "Broca").to_numpy(dtype=float))

    # All-confounder residualized main ridge_nf_voladj
    df_c = pd.read_csv(AHBA_COUNTS_CSV, index_col=0)
    df_c.index = df_c.index.astype(int)
    ahba_cnt = np.log1p(df_c.apply(pd.to_numeric, errors="coerce").fillna(0.0).sum(axis=1).reindex(valid_ids).fillna(0.0).to_numpy())
    conf_mat = np.column_stack([sub_roi["incidence_5pct"].to_numpy(), sub_meta["mni_y"].to_numpy(), sub_meta["volume_ml"].to_numpy(), ahba_cnt])
    ridge_main = ridge_df["ridge_nf_voladj"].to_numpy(dtype=np.float64)
    ridge_main_resid = residualize_1d(ridge_main, conf_mat)

    rng = np.random.default_rng(999)
    n_perm = 5000
    rows = []
    for mname, vec in [
        ("ridge_nf_voladj (All NF vs F, N=192)", ridge_main),
        ("ridge_nf_voladj_residAllConf (N=192)", ridge_main_resid),
        ("ridge_nf_exclGlobal_voladj (N=178)", ridge_ng),
        ("ridge_Broca_vs_Anomic_voladj (N=146)", ridge_ba),
    ]:
        y_z = zscore_1d(vec)
        Y_null = generate_msr_nulls(y_z, dist_sub, n_perm, rng)
        r_obs = (X_ahba.T @ y_z) / float(len(valid_ids))
        R_null = (X_ahba.T @ Y_null) / float(len(valid_ids))
        r_rel = r_obs - float(np.mean(r_obs))
        R_rel = R_null - np.mean(R_null, axis=0, keepdims=True)

        row = {"map_name": mname}
        for sname, idxs in test_sets.items():
            obs_m = float(np.mean(r_rel[idxs]))
            null_m = np.mean(R_rel[idxs, :], axis=0)
            mu, sd = float(np.mean(null_m)), max(float(np.std(null_m)), 1e-12)
            z = (obs_m - mu) / sd
            p = float((1 + np.sum(np.abs(null_m - mu) >= abs(obs_m - mu))) / (n_perm + 1))
            row[f"{sname}_Z"] = round(z, 2)
            row[f"{sname}_P"] = round(p, 4)
        rows.append(row)

    res_df = pd.DataFrame(rows)
    res_df.to_csv(os.path.join(OUT_FIN_DIR, "micro_endo_independence_and_subgroups.csv"), index=False)
    print(res_df.to_string(index=False), flush=True)


if __name__ == "__main__":
    step1_generate_table1()
    fc_sev_resid_lh, fc_nf_resid_lh = step2_receptor_dominance_analysis()
    step3_decode_significant_ahba_pls1(fc_sev_resid_lh)
    step4_micro_endo_independence_and_ridge_subgroups()
    print(f"\n[ALL DONE] Final analytical tables saved to -> {OUT_FIN_DIR}", flush=True)