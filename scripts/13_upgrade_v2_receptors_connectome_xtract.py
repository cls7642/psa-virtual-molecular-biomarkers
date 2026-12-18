import os
import re
import json
import time
import warnings
import xml.etree.ElementTree as ET
import requests
import numpy as np
import pandas as pd
import nibabel as nib
import statsmodels.api as sm
from scipy.io import loadmat
from scipy.stats import pearsonr, spearmanr
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV, LogisticRegressionCV
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, r2_score
from statsmodels.stats.multitest import multipletests
from nilearn.image import resample_to_img

warnings.filterwarnings("ignore")

BASE_DIR = os.environ.get("PSA_PROJECT_DIR", ".")
HANSEN_DIR = os.path.join(BASE_DIR, "ref_data", "hansen_receptors")
CONN_DIR = os.path.join(BASE_DIR, "ref_data", "connectome")
XTRACT_DIR = os.path.join(BASE_DIR, "ref_data", "tracts_xtract")
SCHAEFER_2MM_PATH = os.path.join(
    BASE_DIR, "ref_data", "atlas", "schaefer_2018",
    "Schaefer2018_200Parcels_7Networks_order_FSLMNI152_2mm.nii.gz"
)
SCHAEFER_INFO_CSV = os.path.join(BASE_DIR, "ref_data", "atlas", "schaefer200_info.csv")

COHORT_CSV = os.path.join(BASE_DIR, "outputs", "lsm", "arc_qc_cohort.csv")
LH_LOAD_CSV = os.path.join(BASE_DIR, "outputs", "lsm", "arc_lh100_lesion_load.csv")
JHU_LOAD_CSV = os.path.join(BASE_DIR, "outputs", "lsm", "arc_jhu20_tract_load.csv")
RLSM_ROI_CSV = os.path.join(BASE_DIR, "outputs", "lsm", "rlsm_lh100_results.csv")
RIDGE_CSV = os.path.join(BASE_DIR, "outputs", "diagnostics", "ridge_rlsm_lh89_maps.csv")
LESION_DIR = os.path.join(BASE_DIR, "outputs", "mni_lesions_schaefer2mm")

OUT_V2_DIR = os.path.join(BASE_DIR, "outputs", "upgrade_v2")
os.makedirs(XTRACT_DIR, exist_ok=True)
os.makedirs(OUT_V2_DIR, exist_ok=True)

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


def download_file(url, dest, check_gzip=False):
    if os.path.exists(dest) and os.path.getsize(dest) > 500:
        if not check_gzip:
            return True
        with open(dest, "rb") as f:
            if f.read(2) == b"\x1f\x8b":
                return True
    r = requests.get(url, headers=HEADERS, stream=True, timeout=180, allow_redirects=True)
    r.raise_for_status()
    tmp = dest + ".part"
    with open(tmp, "wb") as f:
        for chunk in r.iter_content(chunk_size=1024 * 512):
            if chunk:
                f.write(chunk)
    if check_gzip:
        with open(tmp, "rb") as f:
            if f.read(2) != b"\x1f\x8b":
                os.remove(tmp)
                raise ValueError(f"Not a valid gzip file (possible LFS pointer): {url}")
    os.replace(tmp, dest)
    return True


def step1_build_schaefer200_coords_and_align_receptors():
    print("\n================ [1/5] Building Full Schaefer-200 Geometry & Verifying 19 PET Receptors ================", flush=True)
    sch_img = nib.load(SCHAEFER_2MM_PATH)
    sch_data = np.rint(sch_img.get_fdata()).astype(np.int32)
    info = pd.read_csv(SCHAEFER_INFO_CSV).sort_values("id").reset_index(drop=True)

    coords_200 = np.zeros((200, 3), dtype=np.float64)
    for i, r in info.iterrows():
        rid = int(r["id"])
        ijk = np.argwhere(sch_data == rid)
        xyz = nib.affines.apply_affine(sch_img.affine, ijk)
        coords_200[i, :] = xyz.mean(axis=0)

    # Load Hansen 19 PET receptors and verify ordering against Schaefer_200_centres.txt
    rec_raw = pd.read_csv(os.path.join(HANSEN_DIR, "receptor_data_scale200.csv"), header=None).to_numpy(dtype=np.float64)
    rec_names = [str(x) for x in np.load(os.path.join(HANSEN_DIR, "receptor_names_pet.npy"), allow_pickle=True)]

    centres_path = os.path.join(CONN_DIR, "coordinates", "Schaefer_200_centres.txt")
    if os.path.exists(centres_path):
        # Parse text file robustly (may have label + x y z or just x y z)
        h_coords = []
        with open(centres_path, "r", encoding="utf-8") as f:
            for line in f:
                nums = re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", line)
                if len(nums) >= 3:
                    h_coords.append([float(nums[-3]), float(nums[-2]), float(nums[-1])])
        h_coords = np.array(h_coords, dtype=np.float64)
        if h_coords.shape == (200, 3):
            dists_direct = np.linalg.norm(coords_200 - h_coords, axis=1)
            rx = float(np.corrcoef(coords_200[:, 0], h_coords[:, 0])[0, 1])
            ry = float(np.corrcoef(coords_200[:, 1], h_coords[:, 1])[0, 1])
            rz = float(np.corrcoef(coords_200[:, 2], h_coords[:, 2])[0, 1])
            print(f"  [QC] Schaefer200 vs Hansen centres: r=(x:{rx:.4f}, y:{ry:.4f}, z:{rz:.4f}) | median dist={np.median(dists_direct):.2f} mm", flush=True)
            if np.median(dists_direct) > 10.0:
                # Re-align by nearest centroid if ordering differs
                from scipy.optimize import linear_sum_assignment
                dmat = np.linalg.norm(coords_200[:, None, :] - h_coords[None, :, :], axis=-1)
                row_ind, col_ind = linear_sum_assignment(dmat)
                rec_raw = rec_raw[col_ind, :]
                print(f"  [ALIGN] Re-ordered Hansen receptors via optimal centroid matching (new median dist={np.median(dmat[row_ind, col_ind]):.2f} mm)", flush=True)

    rec_df = pd.DataFrame(rec_raw, index=info["id"].astype(int), columns=rec_names)
    rec_df.to_csv(os.path.join(OUT_V2_DIR, "hansen19_receptors_schaefer200_aligned.csv"))

    diff = coords_200[:, None, :] - coords_200[None, :, :]
    dist_200 = np.sqrt(np.sum(diff ** 2, axis=-1))
    print(f"  [OK] Aligned 19 PET receptors (200x19) & 200x200 Euclidean distance matrix ready.", flush=True)
    return sch_img, sch_data, info, coords_200, dist_200, rec_df


def step2_fetch_schaefer200_connectome():
    print("\n================ [2/5] Fetching Schaefer-200 HCP Consensus SC & FC (MICA-MNI/ENIGMA) ================", flush=True)
    fc_cache = os.path.join(CONN_DIR, "enigma_hcp_fc_schaefer200.npy")
    sc_cache = os.path.join(CONN_DIR, "enigma_hcp_sc_schaefer200.npy")

    if os.path.exists(fc_cache) and os.path.exists(sc_cache):
        fc = np.load(fc_cache)
        sc = np.load(sc_cache)
        print(f"  [SKIP] Cached Schaefer-200 HCP SC {sc.shape} & FC {fc.shape} loaded.", flush=True)
        return sc, fc

    # Query GitHub tree of MICA-MNI/ENIGMA to locate exact Schaefer-200 SC & FC files
    tree_url = "https://api.github.com/repos/MICA-MNI/ENIGMA/git/trees/master?recursive=1"
    r = requests.get(tree_url, headers=HEADERS, timeout=45)
    r.raise_for_status()
    tree = r.json().get("tree", [])

    candidates = [
        item["path"] for item in tree
        if "schaefer_200" in item["path"].lower()
        and any(k in item["path"].lower() for k in ["func", "struc", "fc", "sc"])
        and item["path"].endswith((".mat", ".csv"))
        and "with_sctx" not in item["path"].lower()
    ]
    print(f"  Found {len(candidates)} Schaefer-200 connectivity files in MICA-MNI/ENIGMA:", flush=True)
    for p in candidates[:12]:
        print(f"    - {p}", flush=True)

    fc_mat, sc_mat = None, None
    for path in candidates:
        low = path.lower()
        raw_url = f"https://raw.githubusercontent.com/MICA-MNI/ENIGMA/master/{path}"
        local_p = os.path.join(CONN_DIR, os.path.basename(path))

        if fc_mat is None and ("func" in low or "/fc" in low) and low.endswith(".mat"):
            try:
                download_file(raw_url, local_p)
                md = loadmat(local_p)
                if "fc" in md:
                    fc_mat = np.asarray(md["fc"][0, 0]["funcMatrix_ctx"], dtype=np.float64)
                else:
                    for k, v in md.items():
                        if isinstance(v, np.ndarray) and v.shape == (200, 200):
                            fc_mat = v.astype(np.float64)
                            break
                if fc_mat is not None and fc_mat.shape == (200, 200):
                    print(f"  [OK] Loaded HCP FC (200x200) from {path}", flush=True)
            except Exception as e:
                print(f"  [WARN] Failed parsing {path}: {e}", flush=True)

        if sc_mat is None and ("struc" in low or "/sc" in low) and low.endswith(".mat"):
            try:
                download_file(raw_url, local_p)
                md = loadmat(local_p)
                if "sc" in md:
                    sc_mat = np.asarray(md["sc"][0, 0]["strucMatrix_ctx"], dtype=np.float64)
                else:
                    for k, v in md.items():
                        if isinstance(v, np.ndarray) and v.shape == (200, 200):
                            sc_mat = v.astype(np.float64)
                            break
                if sc_mat is not None and sc_mat.shape == (200, 200):
                    print(f"  [OK] Loaded HCP SC (200x200) from {path}", flush=True)
            except Exception as e:
                print(f"  [WARN] Failed parsing {path}: {e}", flush=True)

    # Fallback: check CSV files if .mat parsing didn't yield 200x200
    if fc_mat is None or sc_mat is None:
        for path in candidates:
            low = path.lower()
            if not low.endswith(".csv"):
                continue
            raw_url = f"https://raw.githubusercontent.com/MICA-MNI/ENIGMA/master/{path}"
            local_p = os.path.join(CONN_DIR, os.path.basename(path))
            try:
                download_file(raw_url, local_p)
                arr = pd.read_csv(local_p, header=None).to_numpy(dtype=np.float64)
                if arr.shape == (200, 200):
                    if fc_mat is None and ("func" in low or "fc" in low):
                        fc_mat = arr
                        print(f"  [OK] Loaded HCP FC CSV (200x200) from {path}", flush=True)
                    elif sc_mat is None and ("struc" in low or "sc" in low):
                        sc_mat = arr
                        print(f"  [OK] Loaded HCP SC CSV (200x200) from {path}", flush=True)
            except Exception:
                pass

    if fc_mat is not None:
        np.fill_diagonal(fc_mat, 0.0)
        np.save(fc_cache, fc_mat)
    if sc_mat is not None:
        sc_mat = np.maximum(sc_mat, 0.0)
        np.fill_diagonal(sc_mat, 0.0)
        np.save(sc_cache, sc_mat)

    print(f"  [STATUS] SC ready: {sc_mat is not None} | FC ready: {fc_mat is not None}", flush=True)
    return sc_mat, fc_mat


def step3_fetch_xtract_42_tracts(sch_img):
    print("\n================ [3/5] Fetching FSL XTRACT 42 Fine-Grained White-Matter Tracts ================", flush=True)
    prob_2mm_path = os.path.join(XTRACT_DIR, "xtract_prob_2mm_schaefergrid.nii.gz")
    labels_csv = os.path.join(XTRACT_DIR, "xtract_labels.csv")

    if os.path.exists(prob_2mm_path) and os.path.exists(labels_csv):
        img = nib.load(prob_2mm_path)
        ldf = pd.read_csv(labels_csv)
        print(f"  [SKIP] Cached XTRACT 2mm atlas loaded: shape={img.shape}, tracts={len(ldf)}", flush=True)
        return img.get_fdata().astype(np.float32), ldf["tract_name"].tolist()

    try:
        api_url = "https://git.fmrib.ox.ac.uk/api/v4/projects/fsl%2Fdata_atlases_xtract/repository/tree?recursive=true&per_page=100"
        r = requests.get(api_url, headers=HEADERS, timeout=45)
        r.raise_for_status()
        items = r.json()
        paths = [it["path"] for it in items if isinstance(it, dict)]
        print(f"  FSL data_atlases_xtract files found: {len(paths)}", flush=True)

        prob_rel = next((p for p in paths if "xtract-tract-atlases-prob-1mm.nii.gz" in p), None)
        xml_rel = next((p for p in paths if p.lower().endswith(".xml") and "mac" not in p.lower() and "neo" not in p.lower()), None)
        if not prob_rel:
            raise ValueError(f"Could not locate adult XTRACT prob atlas in {paths[:15]}")

        prob_1mm_local = os.path.join(XTRACT_DIR, os.path.basename(prob_rel))
        base_raw = "https://git.fmrib.ox.ac.uk/fsl/data_atlases_xtract/-/raw/master/"
        print(f"  [DOWN] {prob_rel} ...", flush=True)
        download_file(base_raw + prob_rel, prob_1mm_local, check_gzip=True)

        tract_names = []
        if xml_rel:
            xml_local = os.path.join(XTRACT_DIR, os.path.basename(xml_rel))
            download_file(base_raw + xml_rel, xml_local, check_gzip=False)
            root = ET.parse(xml_local).getroot()
            rows = []
            for lab in root.findall(".//label"):
                idx = int(lab.attrib.get("index", -1))
                nm = (lab.text or "").strip()
                rows.append({"tract_index_0based": idx, "tract_name": nm})
            ldf = pd.DataFrame(rows).sort_values("tract_index_0based").reset_index(drop=True)
            ldf.to_csv(labels_csv, index=False)
            tract_names = ldf["tract_name"].tolist()

        print("  [RESAMPLE] Resampling XTRACT 1mm (42 tracts) -> Schaefer 2mm grid ...", flush=True)
        img_1mm = nib.load(prob_1mm_local)
        img_2mm = resample_to_img(img_1mm, sch_img, interpolation="continuous")
        data_2mm = np.clip(img_2mm.get_fdata().astype(np.float32), 0.0, None)
        nib.save(nib.Nifti1Image(data_2mm, sch_img.affine), prob_2mm_path)

        if not tract_names:
            tract_names = [f"XTRACT_{i+1:02d}" for i in range(data_2mm.shape[3])]
            pd.DataFrame({"tract_index_0based": range(len(tract_names)), "tract_name": tract_names}).to_csv(labels_csv, index=False)

        print(f"  [OK] XTRACT 2mm ready: shape={data_2mm.shape} | {len(tract_names)} tracts (e.g., {tract_names[:6]})", flush=True)
        return data_2mm, tract_names
    except Exception as e:
        print(f"  [WARN] XTRACT download/resample failed ({e}); continuing without XTRACT.", flush=True)
        return None, []


def fit_ols_t_batch(Y_mat, x_target, cov_mat):
    """
    Fast vectorized OLS t-stat for outcome x_target ~ 1 + Y_mat[:, j] + cov_mat across all j,
    OR equivalently Y_mat[:, j] ~ 1 + x_target + cov_mat (exact same partial correlation t-stat!).
    """
    # Using Frisch-Waugh-Lovell theorem: partial t-stat between x_target and Y_mat[:, j]
    # controlling for cov_mat is symmetric and exact!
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
    from scipy.stats import t as t_dist
    p_vals = 2.0 * t_dist.sf(np.abs(t_vals), df=df_resid)
    return t_vals, p_vals, r


def decode_against_receptors(map_name, y_vec, X_rec, dist_sub, rec_names, n_perm, rng):
    """
    Decode brain map y_vec against 19 PET receptors using:
    (1) Individual receptor Pearson r calibrated against 5,000 MSR spatial nulls + FDR
    (2) Multivariate OLS R^2 (and adjusted R^2) of all 19 receptors calibrated against MSR spatial nulls
    """
    k = len(y_vec)
    y_z = zscore_1d(y_vec)
    X_z = zscore_cols(X_rec)
    Y_null, mi = generate_msr_nulls(y_z, dist_sub, n_perm, rng)

    # 1) Univariate receptor correlations
    r_obs = (X_z.T @ y_z) / float(k)
    R_null = (X_z.T @ Y_null) / float(k)
    mu = np.mean(R_null, axis=1)
    sd = np.maximum(np.std(R_null, axis=1), 1e-12)
    z_sp = (r_obs - mu) / sd
    p_sp = (1.0 + np.sum(np.abs(R_null - mu[:, None]) >= np.abs(r_obs - mu)[:, None], axis=1)) / float(n_perm + 1)
    _, fdr_sp, _, _ = multipletests(p_sp, method="fdr_bh")

    # 2) Multivariate 19-receptor R^2 via exact projection matrix P = Q Q^T
    Q, _ = np.linalg.qr(X_z)
    proj_obs = Q.T @ y_z
    r2_obs = float(np.sum(proj_obs ** 2) / float(k))
    proj_null = Q.T @ Y_null
    r2_null = np.sum(proj_null ** 2, axis=0) / float(k)
    p_r2_sp = float((1 + np.sum(r2_null >= r2_obs)) / (n_perm + 1))
    z_r2_sp = float((r2_obs - np.mean(r2_null)) / max(np.std(r2_null), 1e-12))

    # Also test PLS1 of 19 receptors
    w_obs = r_obs / max(np.linalg.norm(r_obs), 1e-12)
    t1_z = zscore_1d(X_z @ w_obs)
    pls1_r2 = float(np.corrcoef(t1_z, y_z)[0, 1]) ** 2
    W_null = R_null / np.maximum(np.linalg.norm(R_null, axis=0, keepdims=True), 1e-12)
    T1_null_z = zscore_cols(X_z @ W_null)
    pls1_r2_null = (np.sum(T1_null_z * Y_null, axis=0) / float(k)) ** 2
    p_pls1_sp = float((1 + np.sum(pls1_r2_null >= pls1_r2)) / (n_perm + 1))

    rec_tbl = pd.DataFrame({
        "receptor": rec_names,
        "r_obs": r_obs,
        "z_spatial": z_sp,
        "p_spatial": p_sp,
        "fdr_spatial": fdr_sp,
    }).sort_values("z_spatial", key=np.abs, ascending=False).reset_index(drop=True)

    sig_recs = rec_tbl[rec_tbl["fdr_spatial"] < 0.05]
    top_str = ", ".join([f"{r['receptor']}({r['r_obs']:+.2f},fdr={r['fdr_spatial']:.3f})" for _, r in rec_tbl.head(3).iterrows()])

    summary = {
        "map_name": map_name,
        "n_rois": k,
        "morans_I": round(mi, 3),
        "MultiRec_R2%": round(r2_obs * 100, 1),
        "MultiRec_Z_sp": round(z_r2_sp, 2),
        "MultiRec_P_sp": round(p_r2_sp, 4),
        "PLS1_R2%": round(pls1_r2 * 100, 1),
        "PLS1_P_sp": round(p_pls1_sp, 4),
        "n_rec_FDR05": int(len(sig_recs)),
        "top3_receptors": top_str,
    }
    return summary, rec_tbl


def paired_perm_test_metric(y_true, pred_base, pred_new, metric_fn, n_perm=5000, seed=42):
    rng = np.random.default_rng(seed)
    obs_diff = float(metric_fn(y_true, pred_new) - metric_fn(y_true, pred_base))
    n = len(y_true)
    ge = 0
    for _ in range(n_perm):
        swap = rng.random(n) < 0.5
        p1 = np.where(swap, pred_new, pred_base)
        p2 = np.where(swap, pred_base, pred_new)
        diff = float(metric_fn(y_true, p2) - metric_fn(y_true, p1))
        if diff >= obs_diff:
            ge += 1
    p_one = (1 + ge) / float(n_perm + 1)
    return obs_diff, p_one


def main():
    t_start = time.time()
    sch_img, sch_data, info200, coords_200, dist_200, rec_df = step1_build_schaefer200_coords_and_align_receptors()
    sc_200, fc_200 = step2_fetch_schaefer200_connectome()
    xtract_data, xtract_names = step3_fetch_xtract_42_tracts(sch_img)

    print("\n================ [4/5] Computing Whole-Brain SC/FC Disconnectomes, XTRACT-42 & Strict Pipeline CV ================", flush=True)
    cohort = pd.read_csv(COHORT_CSV)
    jhu_df = pd.read_csv(JHU_LOAD_CSV, index_col=0).reindex(cohort["participant_id"])
    roi_lh = pd.read_csv(RLSM_ROI_CSV).sort_values("id").reset_index(drop=True)
    ridge_df = pd.read_csv(RIDGE_CSV).sort_values("id").reset_index(drop=True)

    # Extract full 200-parcel bilateral lesion load + XTRACT-42 loads across all 220 QC-pass subjects
    n_sub = len(cohort)
    ids_200 = info200["id"].to_numpy(dtype=np.int32)
    labels_200 = info200["label"].tolist()
    roi_vox_200 = [np.flatnonzero(sch_data.ravel() == rid) for rid in ids_200]
    roi_sz_200 = np.array([len(v) for v in roi_vox_200], dtype=np.float64)

    lesion_200 = np.zeros((n_sub, 200), dtype=np.float64)
    has_xtract = xtract_data is not None
    if has_xtract:
        n_xt = xtract_data.shape[3]
        xt_flat = xtract_data.reshape(-1, n_xt)
        xt_denoms = np.maximum(xt_flat.sum(axis=0).astype(np.float64), 1e-8)
        xtract_load = np.zeros((n_sub, n_xt), dtype=np.float64)

    for i, row in cohort.iterrows():
        lp = os.path.join(LESION_DIR, f"{row['participant_id']}_space-Schaefer2mm_lesion.nii.gz")
        arr = (np.asanyarray(nib.load(lp).dataobj) > 0.5).astype(np.float32).ravel()
        for j, idx_v in enumerate(roi_vox_200):
            if roi_sz_200[j] > 0:
                lesion_200[i, j] = float(arr[idx_v].sum()) / roi_sz_200[j]
        if has_xtract:
            xtract_load[i, :] = (arr @ xt_flat) / xt_denoms

    pd.DataFrame(lesion_200, index=cohort["participant_id"], columns=labels_200).to_csv(
        os.path.join(OUT_V2_DIR, "arc_schaefer200_lesion_load.csv")
    )

    # Build covariates matrix
    vol = pd.to_numeric(cohort["mni_lesion_ml"], errors="coerce").to_numpy(dtype=np.float64)
    age = pd.to_numeric(cohort["age_at_stroke"], errors="coerce")
    age = age.fillna(age.median()).to_numpy(dtype=np.float64)
    sex = cohort["sex"].astype(str).str.strip().str.upper().map({"M": 1.0, "F": 0.0}).fillna(1.0).to_numpy(dtype=np.float64)
    days = np.log1p(np.clip(pd.to_numeric(cohort["wab_days"], errors="coerce").fillna(cohort["wab_days"].median()), 0, None)).to_numpy(dtype=np.float64)
    C_full = np.column_stack([vol, age, sex, days])
    C_demo = np.column_stack([age, sex, days])

    y_sev = cohort["aphasia_severity"].to_numpy(dtype=np.float64)
    nf_mask = cohort["is_nonfluent"].notna().to_numpy()
    y_nf = cohort.loc[nf_mask, "is_nonfluent"].to_numpy(dtype=np.float64)

    # XTRACT Tract-Symptom Mapping
    if has_xtract:
        xt_df = pd.DataFrame(xtract_load, index=cohort["participant_id"], columns=xtract_names)
        xt_df.to_csv(os.path.join(OUT_V2_DIR, "arc_xtract42_tract_load.csv"))
        lh_xt_idx = [i for i, nm in enumerate(xtract_names) if ("left" in nm.lower() or nm.endswith("_l") or " l" in nm.lower() or nm.lower().endswith("l"))]
        # Keep non-zero variance tracts
        lh_xt_idx = [i for i in lh_xt_idx if np.std(xtract_load[:, i]) > 1e-6]
        if len(lh_xt_idx) < 5:
            lh_xt_idx = [i for i in range(len(xtract_names)) if np.mean(xtract_load[:, i]) > 0.005]
        t_s_u, p_s_u, _ = fit_ols_t_batch(xtract_load[:, lh_xt_idx], y_sev, C_demo)
        t_s_f, p_s_f, _ = fit_ols_t_batch(xtract_load[:, lh_xt_idx], y_sev, C_full)
        t_n_f, p_n_f, _ = fit_ols_t_batch(xtract_load[nf_mask][:, lh_xt_idx], y_nf, C_full[nf_mask])
        _, fdr_s_f, _, _ = multipletests(p_s_f, method="fdr_bh")
        _, fdr_n_f, _, _ = multipletests(p_n_f, method="fdr_bh")

        xt_res = pd.DataFrame({
            "tract": [xtract_names[i] for i in lh_xt_idx],
            "mean_load": [round(float(np.mean(xtract_load[:, i])), 4) for i in lh_xt_idx],
            "sev_t_demo": np.round(t_s_u, 2),
            "sev_t_fulladj": np.round(t_s_f, 2),
            "sev_fdr": np.round(fdr_s_f, 4),
            "nf_t_fulladj": np.round(t_n_f, 2),
            "nf_fdr": np.round(fdr_n_f, 4),
        })
        xt_res.to_csv(os.path.join(OUT_V2_DIR, "rlsm_xtract_lh_results.csv"), index=False)
        print(f"\n  --- Top 10 XTRACT Fine White-Matter Tracts (Full-Adj, FDR<0.05: Sev={int((fdr_s_f<0.05).sum())}, NF={int((fdr_n_f<0.05).sum())}) ---", flush=True)
        print(xt_res.sort_values("nf_t_fulladj", key=np.abs, ascending=False).head(10).to_string(index=False), flush=True)

    # Whole-Brain SC & FC Disconnectome Calculation (220 x 200)
    disc_maps_200 = {}
    disc_sc, disc_fc = None, None
    if sc_200 is not None:
        # Row-normalized SC: fraction of each target node's structural connectivity coming from lesioned cortex
        sc_norm = sc_200 / np.maximum(sc_200.sum(axis=0, keepdims=True), 1e-8)
        disc_sc = lesion_200 @ sc_norm  # (220, 200)
        pd.DataFrame(disc_sc, index=cohort["participant_id"], columns=labels_200).to_csv(
            os.path.join(OUT_V2_DIR, "arc_schaefer200_SC_disconnectome.csv")
        )
        t_sc_sev, p_sc_sev, _ = fit_ols_t_batch(disc_sc, y_sev, C_full)
        t_sc_sev_d, _, _ = fit_ols_t_batch(disc_sc, y_sev, C_demo)
        t_sc_nf, p_sc_nf, _ = fit_ols_t_batch(disc_sc[nf_mask], y_nf, C_full[nf_mask])
        t_sc_nf_d, _, _ = fit_ols_t_batch(disc_sc[nf_mask], y_nf, C_demo[nf_mask])
        _, fdr_sc_sev, _, _ = multipletests(p_sc_sev, method="fdr_bh")
        _, fdr_sc_nf, _, _ = multipletests(p_sc_nf, method="fdr_bh")
        disc_maps_200["SC_disc_sev_demo (200)"] = t_sc_sev_d
        disc_maps_200["SC_disc_sev_fulladj (200)"] = t_sc_sev
        disc_maps_200["SC_disc_nf_demo (200)"] = t_sc_nf_d
        disc_maps_200["SC_disc_nf_fulladj (200)"] = t_sc_nf
        print(
            f"\n  [SC Disconnectome 200] Full-Adj FDR<0.05 -> Sev: {int((fdr_sc_sev<0.05).sum())}/200 (RH: {int((fdr_sc_sev[100:]<0.05).sum())}) | "
            f"NF vs F: {int((fdr_sc_nf<0.05).sum())}/200 (RH: {int((fdr_sc_nf[100:]<0.05).sum())})",
            flush=True,
        )

    if fc_200 is not None:
        fc_pos = np.maximum(fc_200, 0.0)
        fc_norm = fc_pos / np.maximum(fc_pos.sum(axis=0, keepdims=True), 1e-8)
        disc_fc = lesion_200 @ fc_norm  # (220, 200)
        pd.DataFrame(disc_fc, index=cohort["participant_id"], columns=labels_200).to_csv(
            os.path.join(OUT_V2_DIR, "arc_schaefer200_FC_lnm.csv")
        )
        t_fc_sev, p_fc_sev, _ = fit_ols_t_batch(disc_fc, y_sev, C_full)
        t_fc_sev_d, _, _ = fit_ols_t_batch(disc_fc, y_sev, C_demo)
        t_fc_nf, p_fc_nf, _ = fit_ols_t_batch(disc_fc[nf_mask], y_nf, C_full[nf_mask])
        t_fc_nf_d, _, _ = fit_ols_t_batch(disc_fc[nf_mask], y_nf, C_demo[nf_mask])
        _, fdr_fc_sev, _, _ = multipletests(p_fc_sev, method="fdr_bh")
        _, fdr_fc_nf, _, _ = multipletests(p_fc_nf, method="fdr_bh")
        disc_maps_200["FC_LNM_sev_demo (200)"] = t_fc_sev_d
        disc_maps_200["FC_LNM_sev_fulladj (200)"] = t_fc_sev
        disc_maps_200["FC_LNM_nf_demo (200)"] = t_fc_nf_d
        disc_maps_200["FC_LNM_nf_fulladj (200)"] = t_fc_nf
        print(
            f"  [FC Lesion Network 200] Full-Adj FDR<0.05 -> Sev: {int((fdr_fc_sev<0.05).sum())}/200 (RH: {int((fdr_fc_sev[100:]<0.05).sum())}) | "
            f"NF vs F: {int((fdr_fc_nf<0.05).sum())}/200 (RH: {int((fdr_fc_nf[100:]<0.05).sum())})",
            flush=True,
        )

    # Save whole-brain 200-parcel disconnectome symptom maps
    if disc_maps_200:
        d200_df = info200[["id", "label", "hemisphere"]].copy()
        for k_nm, v_arr in disc_maps_200.items():
            d200_df[k_nm] = v_arr
        d200_df.to_csv(os.path.join(OUT_V2_DIR, "wholebrain200_disconnectome_maps.csv"), index=False)

    # Strict Leak-Free Pipeline 10-Fold CV Benchmark + Paired Permutation P-values vs Volume Baseline
    print("\n  --- Strict Leak-Free 10-Fold Pipeline CV (with Permutation P vs Demo+Volume Baseline) ---", flush=True)
    lh_jhu = jhu_df[[c for c in jhu_df.columns if c.endswith(" L")]].to_numpy(dtype=np.float64)
    cov_mask = roi_lh["sufficient_coverage"].astype(bool).to_numpy()
    X_cort = lesion_200[:, :100][:, cov_mask]

    models_spec = [
        ("1. Demo + Total Volume [Baseline]", C_full),
        ("2. Demo + Vol + JHU-9 Tracts", np.column_stack([C_full, lh_jhu])),
    ]
    if has_xtract:
        X_xt_lh = xtract_load[:, lh_xt_idx]
        models_spec.append((f"3. Demo + Vol + XTRACT-{len(lh_xt_idx)} Fine Tracts", np.column_stack([C_full, X_xt_lh])))
    models_spec.append(("4. Demo + Vol + LH-89 Cortical", np.column_stack([C_full, X_cort])))
    if disc_sc is not None and disc_fc is not None:
        models_spec.append(("5. Demo + Vol + SC+FC Disconnectome", np.column_stack([C_full, disc_sc, disc_fc])))
    all_parts = [C_full, X_cort, lh_jhu]
    if has_xtract:
        all_parts.append(xtract_load[:, lh_xt_idx])
    if disc_sc is not None:
        all_parts.append(disc_sc)
    if disc_fc is not None:
        all_parts.append(disc_fc)
    models_spec.append(("6. Full Multimodal Integration", np.column_stack(all_parts)))

    kf = KFold(n_splits=10, shuffle=True, random_state=42)
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    alphas = np.logspace(-1, 5, 40)

    print("  [Task A: Aphasia Severity (100 - WAB_AQ, N=220)]", flush=True)
    base_pred_sev = None
    for nm, Xm in models_spec:
        pipe = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
        preds = cross_val_predict(pipe, Xm, y_sev, cv=kf)
        r_v, _ = pearsonr(y_sev, preds)
        r2_v = r2_score(y_sev, preds)
        if base_pred_sev is None:
            base_pred_sev = preds
            p_str = "(ref)"
        else:
            diff, p_perm = paired_perm_test_metric(y_sev, base_pred_sev, preds, r2_score, n_perm=5000)
            p_str = f"dR2={diff*100:+.1f}%, P_perm={p_perm:.4f}"
        print(f"    {nm:38s} | k={Xm.shape[1]:3d} | OOF r={r_v:.3f} | OOF R2={r2_v*100:5.1f}% | {p_str}", flush=True)

    print(f"\n  [Task B: Non-Fluent vs Fluent Classification (N={len(y_nf)})]", flush=True)
    y_nf_int = y_nf.astype(int)
    base_prob_nf = None
    for nm, Xm in models_spec:
        pipe = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=np.logspace(-3, 2, 20), cv=5, max_iter=1000, scoring="roc_auc"))
        probs = cross_val_predict(pipe, Xm[nf_mask], y_nf_int, cv=skf, method="predict_proba")[:, 1]
        auc_v = roc_auc_score(y_nf_int, probs)
        acc_v = float(np.mean((probs >= 0.5).astype(int) == y_nf_int))
        if base_prob_nf is None:
            base_prob_nf = probs
            p_str = "(ref)"
        else:
            diff, p_perm = paired_perm_test_metric(y_nf_int, base_prob_nf, probs, roc_auc_score, n_perm=5000)
            p_str = f"dAUC={diff:+.3f}, P_perm={p_perm:.4f}"
        print(f"    {nm:38s} | k={Xm.shape[1]:3d} | OOF AUC={auc_v:.3f} | Acc={acc_v*100:5.1f}% | {p_str}", flush=True)

    print("\n================ [5/5] Hansen 19 PET Receptor Neurobiological Decoding (5000 MSR Spatial Nulls) ================", flush=True)
    rng = np.random.default_rng(2026)
    n_perm = 5000
    rec_names = list(rec_df.columns)
    X_rec_200 = rec_df.to_numpy(dtype=np.float64)

    # Prepare LH-89 local maps
    cov_idx_0 = np.flatnonzero(cov_mask)  # 0-based indices into 0..99
    dist_lh89 = dist_200[np.ix_(cov_idx_0, cov_idx_0)]
    X_rec_lh89 = X_rec_200[cov_idx_0, :]

    local_targets = [
        ("Local_incidence_MCA [NegCtrl]", roi_lh.loc[cov_mask, "incidence_5pct"].to_numpy(dtype=np.float64)),
        ("Local_sev_t_fulladj (LH-89)", roi_lh.loc[cov_mask, "sev_t_fulladj"].to_numpy(dtype=np.float64)),
        ("Local_nf_t_fulladj (LH-89)", roi_lh.loc[cov_mask, "nf_t_fulladj"].to_numpy(dtype=np.float64)),
        ("Local_ridge_nf_voladj (LH-89)", ridge_df["ridge_nf_voladj"].to_numpy(dtype=np.float64)),
    ]

    dec_summaries = []
    for mname, vec in local_targets:
        s, tbl = decode_against_receptors(mname, vec, X_rec_lh89, dist_lh89, rec_names, n_perm, rng)
        dec_summaries.append(s)
        safe_nm = re.sub(r"[^A-Za-z0-9_]+", "_", mname)
        tbl.to_csv(os.path.join(OUT_V2_DIR, f"receptors_{safe_nm}.csv"), index=False)

    # Decode whole-brain 200-parcel SC & FC disconnectome symptom maps
    for mname, vec in disc_maps_200.items():
        s, tbl = decode_against_receptors(mname, vec, X_rec_200, dist_200, rec_names, n_perm, rng)
        dec_summaries.append(s)
        safe_nm = re.sub(r"[^A-Za-z0-9_]+", "_", mname)
        tbl.to_csv(os.path.join(OUT_V2_DIR, f"receptors_{safe_nm}.csv"), index=False)

    dec_df = pd.DataFrame(dec_summaries)
    dec_df.to_csv(os.path.join(OUT_V2_DIR, "hansen19_receptor_decoding_summary.csv"), index=False)
    print(dec_df.to_string(index=False), flush=True)
    print(f"\n[ALL DONE] Script 13 completed in {time.time() - t_start:.1f}s -> {OUT_V2_DIR}", flush=True)


if __name__ == "__main__":
    main()