import os
import re
import time
import warnings
import requests
import numpy as np
import pandas as pd
import nibabel as nib
from scipy.stats import pearsonr, t as t_dist
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests
from nilearn import datasets
from nilearn.image import resample_to_img

warnings.filterwarnings("ignore")

BASE_DIR = os.environ.get("PSA_PROJECT_DIR", ".")
OUT_V2_DIR = os.path.join(BASE_DIR, "outputs", "upgrade_v2")
OUT_V3_DIR = os.path.join(BASE_DIR, "outputs", "expansion_v3")
CONN_DIR = os.path.join(BASE_DIR, "ref_data", "connectome")
MS_DIR = os.path.join(BASE_DIR, "ref_data", "multiscale_maps")
LESION_DIR = os.path.join(BASE_DIR, "outputs", "mni_lesions_schaefer2mm")
SCHAEFER_2MM_PATH = os.path.join(
    BASE_DIR, "ref_data", "atlas", "schaefer_2018",
    "Schaefer2018_200Parcels_7Networks_order_FSLMNI152_2mm.nii.gz"
)
SCHAEFER_INFO_CSV = os.path.join(BASE_DIR, "ref_data", "atlas", "schaefer200_info.csv")
COHORT_CSV = os.path.join(BASE_DIR, "outputs", "lsm", "arc_qc_cohort.csv")
RLSM_ROI_CSV = os.path.join(BASE_DIR, "outputs", "lsm", "rlsm_lh100_results.csv")
RIDGE_CSV = os.path.join(BASE_DIR, "outputs", "diagnostics", "ridge_rlsm_lh89_maps.csv")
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


def download_retry(url, dest, retries=4):
    if os.path.exists(dest) and os.path.getsize(dest) > 100:
        return True
    last_err = None
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=60)
            r.raise_for_status()
            with open(dest, "wb") as f:
                f.write(r.content)
            return True
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise last_err


def read_numeric_csv(path):
    df0 = pd.read_csv(path, header=None)
    test_col = min(1, df0.shape[1] - 1)
    try:
        float(df0.iloc[0, test_col])
        has_header = False
    except (ValueError, TypeError):
        has_header = True
    df = pd.read_csv(path) if has_header else df0
    num_df = df.apply(pd.to_numeric, errors="coerce")
    keep_cols = [c for c in df.columns if num_df[c].notna().mean() > 0.8]
    arr = num_df[keep_cols].to_numpy(dtype=np.float64)
    # Fill any stray NaNs with column mean
    if np.isnan(arr).any():
        col_m = np.nanmean(arr, axis=0)
        inds = np.where(np.isnan(arr))
        arr[inds] = np.take(col_m, inds[1])
    return arr, (list(keep_cols) if has_header else None)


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


def step1_bigbrain_and_rh_gradient():
    print("\n================ [1/4] BigBrain Histology & Bilateral (LH + RH) Cortical Hierarchy Replication ================", flush=True)
    sch_img = nib.load(SCHAEFER_2MM_PATH)
    sch_data = np.rint(sch_img.get_fdata()).astype(np.int32)
    info200 = pd.read_csv(SCHAEFER_INFO_CSV).sort_values("id").reset_index(drop=True)
    coords_200 = np.zeros((200, 3), dtype=np.float64)
    for i, r in info200.iterrows():
        ijk = np.argwhere(sch_data == int(r["id"]))
        coords_200[i, :] = nib.affines.apply_affine(sch_img.affine, ijk).mean(axis=0)
    dist_200 = np.sqrt(np.sum((coords_200[:, None, :] - coords_200[None, :, :]) ** 2, axis=-1))

    # Retry BigBrain Schaefer-200 gradient from MICA-MNI/ENIGMA
    bb_path = os.path.join(MS_DIR, "bb_gradient_schaefer_200.csv")
    bb_vec = None
    try:
        download_retry("https://raw.githubusercontent.com/MICA-MNI/ENIGMA/master/enigmatoolbox/histology/bb_gradient_schaefer_200.csv", bb_path)
        bb_arr, _ = read_numeric_csv(bb_path)
        if bb_arr.shape[0] != 200 and bb_arr.shape[1] == 200:
            bb_arr = bb_arr.T
        if bb_arr.shape[0] == 200:
            bb_vec = bb_arr[:, 0]
            print(f"  [OK] BigBrain histological gradient loaded: shape={bb_arr.shape}", flush=True)
    except Exception as e:
        print(f"  [WARN] BigBrain retry failed: {e}", flush=True)

    # Reconstruct HCP Functional Gradient G1 & FC-LNM maps
    fc_200 = np.load(os.path.join(CONN_DIR, "enigma_hcp_fc_schaefer200.npy"))
    fc_thr = fc_200.copy()
    for i in range(200):
        fc_thr[i, fc_thr[i, :] < np.percentile(fc_thr[i, :], 90)] = 0.0
    norms = np.maximum(np.linalg.norm(fc_thr, axis=1, keepdims=True), 1e-12)
    aff = np.clip((fc_thr @ fc_thr.T) / (norms @ norms.T), 0.0, 1.0)
    d_is = np.diag(1.0 / np.sqrt(np.maximum(aff.sum(axis=1), 1e-12)))
    evals, evecs = np.linalg.eigh(d_is @ aff @ d_is)
    fc_g1 = evecs[:, np.argsort(evals)[::-1][1]]
    if np.mean(fc_g1[info200["label"].str.contains("Default").to_numpy()]) < 0:
        fc_g1 = -fc_g1

    cohort = pd.read_csv(COHORT_CSV)
    lesion_200 = pd.read_csv(os.path.join(OUT_V2_DIR, "arc_schaefer200_lesion_load.csv"), index_col=0).reindex(cohort["participant_id"]).to_numpy(dtype=np.float64)
    d200 = pd.read_csv(os.path.join(OUT_V2_DIR, "wholebrain200_disconnectome_maps.csv"))
    fc_pos = np.maximum(fc_200, 0.0)
    np.fill_diagonal(fc_pos, 0.0)
    fc_norm = fc_pos / np.maximum(fc_pos.sum(axis=0, keepdims=True), 1e-8)
    fc_mca = lesion_200.mean(axis=0) @ fc_norm
    fc_sev_res = residualize_1d(d200["FC_LNM_sev_fulladj (200)"].to_numpy(), fc_mca[:, None])
    fc_nf_res = residualize_1d(d200["FC_LNM_nf_fulladj (200)"].to_numpy(), fc_mca[:, None])

    rng = np.random.default_rng(2026)
    n_perm = 5000
    rows = []
    axes_dict = {"HCP_FuncGrad_G1": fc_g1}
    if bb_vec is not None:
        axes_dict["BigBrain_Histology_G1"] = bb_vec

    for hemi, sl, dm in [("LH-100", slice(0, 100), dist_200[:100, :100]), ("RH-100", slice(100, 200), dist_200[100:, 100:])]:
        for tname, y200 in [("FC_MCA_NegCtrl", fc_mca), ("FC_Sev_residMCA", fc_sev_res), ("FC_NF_residMCA", fc_nf_res)]:
            yz = zscore_1d(y200[sl])
            Yn = generate_msr_nulls(yz, dm, n_perm, rng)
            for aname, a200 in axes_dict.items():
                az = zscore_1d(a200[sl])
                r_o = float(np.mean(yz * az))
                r_n = np.mean(Yn * az[:, None], axis=0)
                mu, sd = float(np.mean(r_n)), max(float(np.std(r_n)), 1e-12)
                z_s = (r_o - mu) / sd
                p_s = float((1 + np.sum(np.abs(r_n - mu) >= abs(r_o - mu))) / (n_perm + 1))
                rows.append({"hemi": hemi, "map": tname, "axis": aname, "r": round(r_o, 3), "z_sp": round(z_s, 2), "p_sp": round(p_s, 4)})

    df_hr = pd.DataFrame(rows)
    df_hr.to_csv(os.path.join(OUT_V3_DIR, "bilateral_G1_and_bigbrain_decoding.csv"), index=False)
    print(df_hr.to_string(index=False), flush=True)


def step2_meg_and_neurosynth_scale100():
    print("\n================ [2/4] MEG 6-Band Electrophysiology & Neurosynth 123-Term Decoding (Schaefer-100, 5000 MSR) ================", flush=True)
    # Download Hansen MEG (power_scale100.csv) & Neurosynth (ns_scale100.csv) + feature names
    base_h = "https://raw.githubusercontent.com/netneurolab/hansen_receptors/main/"
    meg_p = os.path.join(MS_DIR, "meg_power_scale100.csv")
    ns_p = os.path.join(MS_DIR, "neurosynth_scale100.csv")
    download_retry(base_h + "data/MEG/power_scale100.csv", meg_p)
    download_retry(base_h + "data/neurosynth/ns_scale100.csv", ns_p)

    # Fetch Neurosynth term names from hansen_receptors repo if available
    ns_terms = None
    try:
        r = requests.get("https://api.github.com/repos/netneurolab/hansen_receptors/contents/data/neurosynth?ref=main", headers=HEADERS, timeout=25)
        if r.status_code == 200:
            fnames = [x["name"] for x in r.json() if isinstance(x, dict)]
            print(f"  Neurosynth repo files: {fnames}", flush=True)
    except Exception:
        pass

    meg_arr, meg_cols = read_numeric_csv(meg_p)
    ns_arr, ns_cols = read_numeric_csv(ns_p)
    print(f"  [OK] MEG shape={meg_arr.shape}, cols={meg_cols} | Neurosynth shape={ns_arr.shape}, header_cols={len(ns_cols) if ns_cols else 0}", flush=True)

    # Standard Hansen 2022 MEG 6 power bands order: delta, theta, alpha, beta, gamma1 (low-gamma), gamma2 (high-gamma)
    meg_names = meg_cols if (meg_cols and len(meg_cols) == meg_arr.shape[1]) else ["Delta", "Theta", "Alpha", "Beta", "Low_Gamma", "High_Gamma"][:meg_arr.shape[1]]
    ns_names = ns_cols if (ns_cols and len(ns_cols) == ns_arr.shape[1]) else [f"NS_Term_{i+1:03d}" for i in range(ns_arr.shape[1])]

    # Fetch Schaefer-100 2mm atlas via nilearn & align to our Schaefer2mm lesion grid
    sch200_img = nib.load(SCHAEFER_2MM_PATH)
    s100_atlas = datasets.fetch_atlas_schaefer_2018(n_rois=100, yeo_networks=7, resolution_mm=2, data_dir=os.path.join(BASE_DIR, "ref_data", "atlas"))
    s100_img = resample_to_img(nib.load(s100_atlas["maps"]), sch200_img, interpolation="nearest")
    s100_data = np.rint(s100_img.get_fdata()).astype(np.int32)

    # Verify ordering against Schaefer_100_centres.txt from Hansen repo
    coords_100 = np.zeros((100, 3), dtype=np.float64)
    roi_vox_100 = []
    for rid in range(1, 101):
        ijk = np.argwhere(s100_data == rid)
        coords_100[rid - 1, :] = nib.affines.apply_affine(s100_img.affine, ijk).mean(axis=0)
        roi_vox_100.append(np.flatnonzero(s100_data.ravel() == rid))
    roi_sz_100 = np.array([len(v) for v in roi_vox_100], dtype=np.float64)

    c100_path = os.path.join(CONN_DIR, "coordinates", "Schaefer_100_centres.txt")
    if os.path.exists(c100_path):
        hc = []
        with open(c100_path, "r", encoding="utf-8") as f:
            for ln in f:
                nums = re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", ln)
                if len(nums) >= 3:
                    hc.append([float(nums[-3]), float(nums[-2]), float(nums[-1])])
        hc = np.array(hc, dtype=np.float64)
        if hc.shape == (100, 3):
            dists = np.linalg.norm(coords_100 - hc, axis=1)
            print(f"  [QC] Schaefer-100 vs Hansen centres median dist = {np.median(dists):.2f} mm", flush=True)

    # Extract 220 x 100 lesion load & compute 100-parcel HCP FC-LNM using cached Hansen fc_weighted.npy (100x100)
    cohort = pd.read_csv(COHORT_CSV)
    lesion_100 = np.zeros((len(cohort), 100), dtype=np.float64)
    for i, row in cohort.iterrows():
        lp = os.path.join(LESION_DIR, f"{row['participant_id']}_space-Schaefer2mm_lesion.nii.gz")
        arr = (np.asanyarray(nib.load(lp).dataobj) > 0.5).astype(np.float32).ravel()
        for j, idx_v in enumerate(roi_vox_100):
            if roi_sz_100[j] > 0:
                lesion_100[i, j] = float(arr[idx_v].sum()) / roi_sz_100[j]

    fc_100 = np.load(os.path.join(CONN_DIR, "fc_weighted.npy")).astype(np.float64)
    fc_100_pos = np.maximum(fc_100, 0.0)
    np.fill_diagonal(fc_100_pos, 0.0)
    fc_100_norm = fc_100_pos / np.maximum(fc_100_pos.sum(axis=0, keepdims=True), 1e-8)
    disc_fc_100 = lesion_100 @ fc_100_norm
    fc_mca_100 = lesion_100.mean(axis=0) @ fc_100_norm

    vol = pd.to_numeric(cohort["mni_lesion_ml"], errors="coerce").to_numpy(dtype=np.float64)
    age = pd.to_numeric(cohort["age_at_stroke"], errors="coerce")
    age = age.fillna(age.median()).to_numpy(dtype=np.float64)
    sex = cohort["sex"].astype(str).str.strip().str.upper().map({"M": 1.0, "F": 0.0}).fillna(1.0).to_numpy(dtype=np.float64)
    days = np.log1p(np.clip(pd.to_numeric(cohort["wab_days"], errors="coerce").fillna(cohort["wab_days"].median()), 0, None)).to_numpy(dtype=np.float64)
    C_full = np.column_stack([vol, age, sex, days])
    y_sev = cohort["aphasia_severity"].to_numpy(dtype=np.float64)
    nf_mask = cohort["is_nonfluent"].notna().to_numpy()
    y_nf = cohort.loc[nf_mask, "is_nonfluent"].to_numpy(dtype=np.float64)

    t_sev_100, _, _ = fit_ols_t_batch(disc_fc_100, y_sev, C_full)
    t_nf_100, _, _ = fit_ols_t_batch(disc_fc_100[nf_mask], y_nf, C_full[nf_mask])
    sev_res_100 = residualize_1d(t_sev_100, fc_mca_100[:, None])
    nf_res_100 = residualize_1d(t_nf_100, fc_mca_100[:, None])

    dist_100 = np.sqrt(np.sum((coords_100[:, None, :] - coords_100[None, :, :]) ** 2, axis=-1))
    dist_lh50 = dist_100[:50, :50]
    rng = np.random.default_rng(2026)
    n_perm = 5000

    # Decode MEG 6 bands on LH-50 (strict single hemisphere) & Bilateral-100
    meg_rows = []
    for hemi, sl, dm in [("LH-50", slice(0, 50), dist_lh50), ("Bilateral-100", slice(0, 100), dist_100)]:
        X_meg = zscore_cols(meg_arr[sl, :])
        for tname, vec in [("FC_MCA_NegCtrl", fc_mca_100), ("FC_Sev_residMCA", sev_res_100), ("FC_NF_residMCA", nf_res_100)]:
            yz = zscore_1d(vec[sl])
            Yn = generate_msr_nulls(yz, dm, n_perm, rng)
            k = len(yz)
            r_o = (X_meg.T @ yz) / float(k)
            R_n = (X_meg.T @ Yn) / float(k)
            mu = np.mean(R_n, axis=1)
            sd = np.maximum(np.std(R_n, axis=1), 1e-12)
            z_s = (r_o - mu) / sd
            p_s = (1.0 + np.sum(np.abs(R_n - mu[:, None]) >= np.abs(r_o - mu)[:, None], axis=1)) / float(n_perm + 1)
            _, fdr_s, _, _ = multipletests(p_s, method="fdr_bh")

            # Multivariate 6-band R2
            Q, _ = np.linalg.qr(X_meg)
            r2_o = float(np.sum((Q.T @ yz) ** 2) / float(k))
            r2_n = np.sum((Q.T @ Yn) ** 2, axis=0) / float(k)
            p_r2 = float((1 + np.sum(r2_n >= r2_o)) / (n_perm + 1))

            top_b = ", ".join([f"{meg_names[j]}({r_o[j]:+.2f},fdr={fdr_s[j]:.3f})" for j in np.argsort(np.abs(z_s))[::-1][:3]])
            meg_rows.append({
                "hemi": hemi, "map": tname, "MEG6_R2%": round(r2_o * 100, 1),
                "MEG6_P_sp": round(p_r2, 4), "n_band_FDR05": int((fdr_s < 0.05).sum()), "top3_bands": top_b
            })
            if hemi == "LH-50" and "residMCA" in tname:
                pd.DataFrame({"band": meg_names, "r": r_o, "z_sp": z_s, "p_sp": p_s, "fdr_sp": fdr_s}).to_csv(
                    os.path.join(OUT_V3_DIR, f"meg6_{tname}_LH50.csv"), index=False
                )

    meg_df = pd.DataFrame(meg_rows)
    meg_df.to_csv(os.path.join(OUT_V3_DIR, "meg6_electrophysiology_decoding.csv"), index=False)
    print("\n  --- MEG 6-Band Electrophysiology Decoding (5,000 MSR Spatial Nulls) ---", flush=True)
    print(meg_df.to_string(index=False), flush=True)

    # Neurosynth 123-Term Cognitive Decoding (LH-50, 5,000 MSR)
    X_ns = zscore_cols(ns_arr[:50, :])
    for tname, vec in [("FC_Sev_residMCA_LH50", sev_res_100[:50]), ("FC_NF_residMCA_LH50", nf_res_100[:50])]:
        yz = zscore_1d(vec)
        Yn = generate_msr_nulls(yz, dist_lh50, n_perm, rng)
        r_o = (X_ns.T @ yz) / 50.0
        R_n = (X_ns.T @ Yn) / 50.0
        mu = np.mean(R_n, axis=1)
        sd = np.maximum(np.std(R_n, axis=1), 1e-12)
        z_s = (r_o - mu) / sd
        p_s = (1.0 + np.sum(np.abs(R_n - mu[:, None]) >= np.abs(r_o - mu)[:, None], axis=1)) / float(n_perm + 1)
        _, fdr_s, _, _ = multipletests(p_s, method="fdr_bh")
        ndf = pd.DataFrame({"term": ns_names, "r": np.round(r_o, 3), "z_sp": np.round(z_s, 2), "p_sp": np.round(p_s, 4), "fdr_sp": np.round(fdr_s, 4)})
        ndf = ndf.sort_values("z_sp", key=np.abs, ascending=False).reset_index(drop=True)
        ndf.to_csv(os.path.join(OUT_V3_DIR, f"neurosynth123_{tname}.csv"), index=False)
        print(f"\n  --- Neurosynth Cognitive Decoding: {tname} (FDR<0.05: {int((ndf['fdr_sp']<0.05).sum())}/{len(ndf)}, P<0.01: {int((ndf['p_sp']<0.01).sum())}) ---", flush=True)
        print("  Top Positive Terms:\n" + ndf[ndf["r"] > 0].head(6).to_string(index=False), flush=True)
        print("  Top Negative Terms:\n" + ndf[ndf["r"] < 0].head(6).to_string(index=False), flush=True)


def step3_clinical_pharma_stratification_and_cv():
    print("\n================ [3/4] Clinical Aphasia Pharmacotherapy Stratification & Molecular CV Benchmark ================", flush=True)
    cohort = pd.read_csv(COHORT_CSV)
    mol_df = pd.read_csv(os.path.join(OUT_V3_DIR, "patient_level_molecular_biomarkers.csv"), index_col=0).reindex(cohort["participant_id"])
    xt_df = pd.read_csv(os.path.join(OUT_V2_DIR, "arc_xtract42_tract_load.csv"), index_col=0).reindex(cohort["participant_id"])
    lesion_200 = pd.read_csv(os.path.join(OUT_V2_DIR, "arc_schaefer200_lesion_load.csv"), index_col=0).reindex(cohort["participant_id"]).to_numpy(dtype=np.float64)
    roi_lh = pd.read_csv(RLSM_ROI_CSV).sort_values("id").reset_index(drop=True)

    # 5 Major Post-Stroke Aphasia Pharmacotherapy Classes mapped to patient-level PET receptor disconnectome vulnerability
    drug_classes = {
        "Cholinergic (Donepezil/Galantamine)": ["Pat_FC_VAChT", "Pat_FC_A4B2", "Pat_FC_M1"],
        "Serotonergic (Fluoxetine/Escitalopram)": ["Pat_FC_5HTT", "Pat_FC_5HT2a", "Pat_FC_5HT1b"],
        "Noradrenergic (Atomoxetine/Amphetamine)": ["Pat_FC_NET"],
        "Dopaminergic (Bromocriptine/Levodopa)": ["Pat_FC_D1", "Pat_FC_D2", "Pat_FC_DAT"],
        "Glutamatergic (Memantine)": ["Pat_FC_NMDA", "Pat_FC_mGluR5"],
        "Neuro-Immune/Vascular Axis": ["Pat_Lesion_Microglia", "Pat_Lesion_Endothelial"],
    }

    # Compute standardized composite vulnerability score per drug class for every patient (N=220)
    pat_drug = pd.DataFrame(index=cohort["participant_id"])
    for dname, cols in drug_classes.items():
        Z = zscore_cols(mol_df[cols].to_numpy(dtype=np.float64))
        pat_drug[dname] = zscore_1d(np.mean(Z, axis=1))
    pat_drug["wab_type"] = cohort["wab_type"].fillna("Non-Aphasic").replace({"None": "Non-Aphasic"}).values
    pat_drug["is_nonfluent"] = cohort["is_nonfluent"].values
    pat_drug.to_csv(os.path.join(OUT_V3_DIR, "patient_pharmacotherapy_target_scores.csv"))

    # Mean Z-profile across the 5 clinical subtypes + Non-Aphasic
    sub_order = ["Global", "Broca", "Conduction", "Wernicke", "Anomic", "Non-Aphasic"]
    prof = pat_drug[pat_drug["wab_type"].isin(sub_order)].groupby("wab_type")[list(drug_classes.keys())].mean().reindex(sub_order)
    prof.to_csv(os.path.join(OUT_V3_DIR, "subtype_pharmacotherapy_vulnerability_matrix.csv"))
    print("  --- Mean Pharmacotherapy Target Vulnerability (Z-Score) by Clinical Aphasia Subtype ---", flush=True)
    print(prof.round(2).to_string(), flush=True)

    # Check 10-Fold CV AUC when adding patient-level molecular biomarkers alone & combined with XTRACT
    vol = pd.to_numeric(cohort["mni_lesion_ml"], errors="coerce").to_numpy(dtype=np.float64)
    age = pd.to_numeric(cohort["age_at_stroke"], errors="coerce")
    age = age.fillna(age.median()).to_numpy(dtype=np.float64)
    sex = cohort["sex"].astype(str).str.strip().str.upper().map({"M": 1.0, "F": 0.0}).fillna(1.0).to_numpy(dtype=np.float64)
    days = np.log1p(np.clip(pd.to_numeric(cohort["wab_days"], errors="coerce").fillna(cohort["wab_days"].median()), 0, None)).to_numpy(dtype=np.float64)
    C_full = np.column_stack([vol, age, sex, days])
    nf_mask = cohort["is_nonfluent"].notna().to_numpy()
    y_nf = cohort.loc[nf_mask, "is_nonfluent"].to_numpy(dtype=int)

    lh_xt_cols = [c for c in xt_df.columns if c.endswith(" L") and (xt_df[c] >= 0.05).sum() >= 11]
    X_xt = xt_df[lh_xt_cols].to_numpy(dtype=np.float64)
    cov_mask = roi_lh["sufficient_coverage"].astype(bool).to_numpy()
    X_cort = lesion_200[:, :100][:, cov_mask]
    X_mol = mol_df.to_numpy(dtype=np.float64)

    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    clf = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=np.logspace(-3, 2, 20), cv=5, max_iter=1000, scoring="roc_auc"))
    p_base = cross_val_predict(clf, C_full[nf_mask], y_nf, cv=skf, method="predict_proba")[:, 1]
    p_mol = cross_val_predict(clf, np.column_stack([C_full, X_mol])[nf_mask], y_nf, cv=skf, method="predict_proba")[:, 1]
    p_xt_mol = cross_val_predict(clf, np.column_stack([C_full, X_xt, X_mol])[nf_mask], y_nf, cv=skf, method="predict_proba")[:, 1]
    p_all = cross_val_predict(clf, np.column_stack([C_full, X_xt, X_cort, X_mol])[nf_mask], y_nf, cv=skf, method="predict_proba")[:, 1]

    for lbl, pr in [
        ("Demo+Vol [Baseline]", p_base),
        ("Demo+Vol + 21 Patient Molecular", p_mol),
        ("Demo+Vol + XTRACT + Molecular", p_xt_mol),
        ("Demo+Vol + XTRACT + Cort + Mol", p_all),
    ]:
        auc_v = roc_auc_score(y_nf, pr)
        if lbl.startswith("Demo+Vol ["):
            print(f"  [CV] {lbl:34s} | AUC={auc_v:.3f} (ref)", flush=True)
        else:
            d, pv = paired_perm_test(y_nf, p_base, pr, roc_auc_score, n_perm=5000)
            print(f"  [CV] {lbl:34s} | AUC={auc_v:.3f} | dAUC={d:+.3f}, P_perm={pv:.4f}", flush=True)


def step4_ahba_leave_one_donor_out():
    print("\n================ [4/4] AHBA 6-Donor Leave-One-Donor-Out (LODO) Sensitivity Check ================", flush=True)
    # Locate cached abagen/AHBA donor directories locally
    import glob
    donor_dirs = []
    for root_cand in [
        os.path.join(BASE_DIR, "ref_data", "ahba"),
        os.path.join(os.path.expanduser("~"), "abagen-data", "microarray"),
        os.path.join(BASE_DIR, "abagen-data", "microarray"),
    ]:
        if os.path.isdir(root_cand):
            found = sorted(glob.glob(os.path.join(root_cand, "normalized_microarray_donor*")))
            if found:
                donor_dirs = found
                break

    if not donor_dirs:
        print("  [INFO] Local raw abagen donor folders not found in default paths; skipping LODO re-parcellation.", flush=True)
        return

    print(f"  Found {len(donor_dirs)} AHBA donor folders: {[os.path.basename(d) for d in donor_dirs]}", flush=True)
    try:
        import abagen
    except ImportError:
        print("  [INFO] abagen package not installed in this venv; skipping LODO.", flush=True)
        return

    # Load target maps: (1) FC_Sev_residMCA_LH100 for PLS1; (2) ridge_nf_voladj (LH-89) for Micro/Endo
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

    sp = np.load(os.path.join(BASE_DIR, "outputs", "spatial_nulls", "lh100_spatial_null_basis.npz"))
    dist_lh100 = sp["dist_mm"].astype(np.float64)
    roi_ids_100 = sp["roi_ids"].astype(int)
    id_to_pos = {int(rid): i for i, rid in enumerate(roi_ids_100)}
    pos89 = [id_to_pos[int(rid)] for rid in valid_ids]
    dist_lh89 = dist_lh100[np.ix_(pos89, pos89)]

    ct_df = pd.read_csv(CELLTYPE_CSV)
    ct_df = ct_df[ct_df["in_ahba_15633"].astype(bool)]
    micro_only = set(ct_df.loc[ct_df["cell_type"] == "Micro", "gene_symbol"]) - set(ct_df.loc[ct_df["cell_type"] == "Endo", "gene_symbol"])
    endo_only = set(ct_df.loc[ct_df["cell_type"] == "Endo", "gene_symbol"]) - set(ct_df.loc[ct_df["cell_type"] == "Micro", "gene_symbol"])

    # Pre-generate 2,000 MSR nulls for fast consistent LODO evaluation
    rng = np.random.default_rng(2026)
    n_perm = 2000
    y_sev_z = zscore_1d(fc_sev_res_lh)
    Yn_sev = generate_msr_nulls(y_sev_z, dist_lh100, n_perm, rng)
    y_rid_z = zscore_1d(ridge_vec)
    Yn_rid = generate_msr_nulls(y_rid_z, dist_lh89, n_perm, rng)

    # Fetch per-donor expression matrices in one call via abagen (return_donors=True)
    data_dir = os.path.dirname(donor_dirs[0])
    print(f"  Extracting per-donor Schaefer-200 expression via abagen (data_dir={data_dir}) ...", flush=True)
    donor_exprs = abagen.get_expression_data(
        SCHAEFER_2MM_PATH,
        atlas_info=SCHAEFER_INFO_CSV,
        data_dir=data_dir,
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

    # Stack LH-100 arrays per donor
    stack_lh = {d: donor_exprs[d].loc[range(1, 101), common_genes].to_numpy(dtype=np.float64) for d in donor_ids}

    lodo_rows = []
    for drop_d in ["None (All 6)"] + donor_ids:
        keep = [d for d in donor_ids if d != drop_d]
        mean_100 = np.mean([stack_lh[d] for d in keep], axis=0)
        X100 = zscore_cols(mean_100)
        X89 = zscore_cols(mean_100[pos89, :])

        # 1) PLS1 on FC_Sev_residMCA_LH100
        r_s = (X100.T @ y_sev_z) / 100.0
        Rn_s = (X100.T @ Yn_sev) / 100.0
        w_s = r_s / np.linalg.norm(r_s)
        pls1_r2 = float(np.corrcoef(zscore_1d(X100 @ w_s), y_sev_z)[0, 1]) ** 2
        Wn_s = Rn_s / np.maximum(np.linalg.norm(Rn_s, axis=0, keepdims=True), 1e-12)
        T1n = zscore_cols(X100 @ Wn_s)
        r2n = (np.sum(T1n * Yn_sev, axis=0) / 100.0) ** 2
        p_pls1 = float((1 + np.sum(r2n >= pls1_r2)) / (n_perm + 1))

        # 2) Micro & Endo exclusive enrichment on ridge_nf_voladj (LH-89)
        r_r = (X89.T @ y_rid_z) / 89.0
        Rn_r = (X89.T @ Yn_rid) / 89.0
        r_rel = r_r - float(np.mean(r_r))
        Rn_rel = Rn_r - np.mean(Rn_r, axis=0, keepdims=True)

        def cell_zp(idxs):
            om = float(np.mean(r_rel[idxs]))
            nm = np.mean(Rn_rel[idxs, :], axis=0)
            mu, sd = float(np.mean(nm)), max(float(np.std(nm)), 1e-12)
            return (om - mu) / sd, float((1 + np.sum(np.abs(nm - mu) >= abs(om - mu))) / (n_perm + 1))

        mz, mp = cell_zp(m_idx)
        ez, ep = cell_zp(e_idx)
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


if __name__ == "__main__":
    t0 = time.time()
    step1_bigbrain_and_rh_gradient()
    step2_meg_and_neurosynth_scale100()
    step3_clinical_pharma_stratification_and_cv()
    step4_ahba_leave_one_donor_out()
    print(f"\n[ALL DONE] Script 20 completed in {time.time() - t0:.1f}s -> {OUT_V3_DIR}", flush=True)