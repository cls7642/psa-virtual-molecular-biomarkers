import os
import json
import warnings
import numpy as np
import pandas as pd
import nibabel as nib
import statsmodels.api as sm
from scipy.stats import spearmanr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

BASE_DIR = os.environ.get("PSA_PROJECT_DIR", ".")
MANIFEST_CSV = os.path.join(BASE_DIR, "outputs", "arc_manifest.csv")
REG_LOG_CSV = os.path.join(BASE_DIR, "outputs", "registration_log.csv")
LESION_DIR = os.path.join(BASE_DIR, "outputs", "mni_lesions_schaefer2mm")
LH_META_CSV = os.path.join(BASE_DIR, "outputs", "spatial_nulls", "schaefer200_LH100_metadata.csv")
SCHAEFER_2MM_PATH = os.path.join(
    BASE_DIR, "ref_data", "atlas", "schaefer_2018",
    "Schaefer2018_200Parcels_7Networks_order_FSLMNI152_2mm.nii.gz"
)
JHU_PROB_PATH = os.path.join(BASE_DIR, "ref_data", "tracts", "JHU-ICBM-tracts-prob-2mm.nii.gz")
JHU_LABELS_CSV = os.path.join(BASE_DIR, "ref_data", "tracts", "jhu_tracts_labels.csv")

OUT_LSM_DIR = os.path.join(BASE_DIR, "outputs", "lsm")
os.makedirs(OUT_LSM_DIR, exist_ok=True)


def fit_ols_tstat(y, x_lesion, cov_df=None):
    """Fit OLS: y ~ 1 + x_lesion (+ covariates). Return (beta, se, tval, pval, n_used)."""
    df_m = pd.DataFrame({"y": y, "x": x_lesion})
    if cov_df is not None and len(cov_df.columns) > 0:
        for c in cov_df.columns:
            df_m[c] = cov_df[c].values
    df_m = df_m.dropna()
    n_used = len(df_m)
    if n_used < 10 or df_m["x"].std() < 1e-8 or df_m["y"].std() < 1e-8:
        return np.nan, np.nan, np.nan, np.nan, n_used

    X = sm.add_constant(df_m.drop(columns=["y"]), has_constant="add")
    # Drop zero-variance covariate columns if any
    keep_cols = ["const", "x"] + [c for c in X.columns if c not in ("const", "x") and X[c].std() > 1e-8]
    X = X[keep_cols]
    if n_used <= X.shape[1] + 2:
        return np.nan, np.nan, np.nan, np.nan, n_used

    try:
        res = sm.OLS(df_m["y"].astype(float), X.astype(float)).fit()
        return (
            float(res.params["x"]),
            float(res.bse["x"]),
            float(res.tvalues["x"]),
            float(res.pvalues["x"]),
            n_used,
        )
    except Exception:
        return np.nan, np.nan, np.nan, np.nan, n_used


def build_covariates(cohort_df):
    """Auto-detect standard ARC demographic/clinical covariates cleanly."""
    covs = pd.DataFrame(index=cohort_df.index)
    covs["lesion_vol_ml"] = pd.to_numeric(cohort_df["mni_lesion_ml"], errors="coerce")

    detected = ["lesion_vol_ml"]
    # Age column
    for cand in ["age_at_stroke", "age", "age_at_scan"]:
        if cand in cohort_df.columns:
            vals = pd.to_numeric(cohort_df[cand], errors="coerce")
            if vals.notna().mean() >= 0.7:
                covs["age"] = vals.fillna(vals.median())
                detected.append(f"age({cand})")
                break

    # Sex column
    for cand in ["sex", "gender"]:
        if cand in cohort_df.columns:
            raw = cohort_df[cand].astype(str).str.strip().str.upper()
            sex_num = raw.map({"M": 1.0, "MALE": 1.0, "1": 1.0, "F": 0.0, "FEMALE": 0.0, "2": 0.0, "0": 0.0})
            if sex_num.notna().mean() >= 0.7:
                covs["sex_male"] = sex_num.fillna(sex_num.mode().iloc[0])
                detected.append(f"sex({cand})")
                break

    # Time post-stroke (log1p transformed to reduce right-skew)
    for cand in ["wab_days", "days_post_stroke", "mpo", "months_post_onset"]:
        if cand in cohort_df.columns:
            vals = pd.to_numeric(cohort_df[cand], errors="coerce")
            if vals.notna().mean() >= 0.7:
                vals_clean = np.clip(vals.fillna(vals.median()), 0, None)
                covs["log_time_post_stroke"] = np.log1p(vals_clean)
                detected.append(f"time({cand})")
                break

    return covs, detected


def main():
    print("\n================ [1/4] Auditing Registered ARC Cohort & Phenotype Columns ================", flush=True)
    manifest = pd.read_csv(MANIFEST_CSV)
    reg_log = pd.read_csv(REG_LOG_CSV)
    lh_meta = pd.read_csv(LH_META_CSV).sort_values("id").reset_index(drop=True)
    jhu_labels = pd.read_csv(JHU_LABELS_CSV).sort_values("tract_index_0based").reset_index(drop=True)

    print(f"  Manifest columns ({len(manifest.columns)}): {list(manifest.columns)}", flush=True)

    # Merge manifest with completed registrations
    df = pd.merge(manifest, reg_log, on="participant_id", how="inner")
    df["mni_lesion_path"] = df["participant_id"].apply(
        lambda sid: os.path.join(LESION_DIR, f"{sid}_space-Schaefer2mm_lesion.nii.gz")
    )
    df["file_exists"] = df["mni_lesion_path"].apply(lambda p: os.path.exists(p) and os.path.getsize(p) > 0)

    # Strict QC criteria
    df["vol_ratio"] = df["mni_lesion_ml"] / np.maximum(df["native_lesion_ml"], 0.1)
    qc_pass = (
        (df["status"] == "OK")
        & df["file_exists"]
        & df["wab_aq"].notna()
        & (df["mni_lesion_ml"] > 0.05)
        & (df["lh_fraction"] >= 0.80)
        & (df["vol_ratio"] >= 0.35)
        & (df["vol_ratio"] <= 2.50)
    )
    n_total_reg = len(df)
    n_pass = int(qc_pass.sum())
    n_fail = n_total_reg - n_pass
    is_full = n_total_reg >= 220

    print(f"  Registered subjects found: {n_total_reg}/228 | QC pass: {n_pass} | QC flagged: {n_fail}", flush=True)
    if n_fail > 0:
        flagged = df.loc[~qc_pass, ["participant_id", "status", "native_lesion_ml", "mni_lesion_ml", "vol_ratio", "lh_fraction"]]
        print("  [QC FLAGGED SUBJECTS]:\n" + flagged.to_string(index=False), flush=True)
    mode_tag = "FULL COHORT" if is_full else f"DRY-RUN (N={n_pass})"
    print(f"  >>> Running mode: {mode_tag} <<<", flush=True)

    cohort = df.loc[qc_pass].sort_values("participant_id").reset_index(drop=True)
    # Define aphasia severity (higher = more severe) and fluency grouping
    cohort["aphasia_severity"] = 100.0 - pd.to_numeric(cohort["wab_aq"], errors="coerce")
    nonfluent_types = {"Broca", "Global", "TranscorticalMotor"}
    fluent_types = {"Anomic", "Conduction", "Wernicke", "TranscorticalSensory"}

    def map_fluency(val):
        s = str(val).strip()
        if s in nonfluent_types:
            return 1.0  # Non-fluent (dorsal-predominant)
        if s in fluent_types:
            return 0.0  # Fluent (ventral/posterior-predominant)
        return np.nan   # Non-aphasic / missing

    cohort["is_nonfluent"] = cohort["wab_type"].apply(map_fluency)
    cohort["is_aphasic"] = (pd.to_numeric(cohort["wab_aq"], errors="coerce") < 93.8).astype(float)

    print(
        f"  WAB-AQ range: {cohort['wab_aq'].min():.1f} - {cohort['wab_aq'].max():.1f} | "
        f"Non-fluent: {int((cohort['is_nonfluent'] == 1).sum())} | "
        f"Fluent: {int((cohort['is_nonfluent'] == 0).sum())} | "
        f"Non-aphasic (AQ>=93.8): {int((cohort['is_aphasic'] == 0).sum())}",
        flush=True,
    )

    print("\n================ [2/4] Extracting LH-100 Cortical & JHU-20 Tract Lesion Loads ================", flush=True)
    sch_img = nib.load(SCHAEFER_2MM_PATH)
    sch_data = np.rint(sch_img.get_fdata()).astype(np.int32)
    jhu_img = nib.load(JHU_PROB_PATH)
    jhu_data = jhu_img.get_fdata().astype(np.float32)  # (91, 109, 91, 20)

    # Precompute voxel index arrays for each of the 100 LH Schaefer parcels
    lh_ids = lh_meta["id"].to_numpy(dtype=np.int32)
    lh_labels = lh_meta["label"].tolist()
    roi_vox_indices = [np.flatnonzero(sch_data.ravel() == rid) for rid in lh_ids]
    roi_sizes = np.array([len(v) for v in roi_vox_indices], dtype=np.float64)

    # Precompute JHU probability matrix (n_vox x 20) and denominators
    n_tracts = jhu_data.shape[3]
    jhu_flat = jhu_data.reshape(-1, n_tracts)
    jhu_denoms = np.maximum(jhu_flat.sum(axis=0).astype(np.float64), 1e-8)
    tract_names = jhu_labels["tract_name"].tolist()

    n_sub = len(cohort)
    lh_load = np.zeros((n_sub, len(lh_ids)), dtype=np.float64)
    jhu_load = np.zeros((n_sub, n_tracts), dtype=np.float64)
    lesion_sum_3d = np.zeros(sch_data.shape, dtype=np.float32)

    for i, row in cohort.iterrows():
        img = nib.load(row["mni_lesion_path"])
        if img.shape[:3] != sch_data.shape:
            raise ValueError(f"Grid mismatch for {row['participant_id']}: {img.shape} vs {sch_data.shape}")
        arr = (np.asanyarray(img.dataobj) > 0.5).astype(np.float32)
        lesion_sum_3d += arr
        flat = arr.ravel()

        # Cortical LH-100 parcel damage fraction (0 to 1)
        for j, idx_v in enumerate(roi_vox_indices):
            if roi_sizes[j] > 0:
                lh_load[i, j] = float(flat[idx_v].sum()) / roi_sizes[j]

        # White-matter JHU-20 probability-weighted tract damage fraction (0 to 1)
        jhu_load[i, :] = (flat @ jhu_flat) / jhu_denoms

    # Save group lesion incidence NIfTI map (proportion 0..1)
    inc_nii = os.path.join(OUT_LSM_DIR, "arc_lesion_incidence_MNI2mm.nii.gz")
    nib.save(nib.Nifti1Image(lesion_sum_3d / float(n_sub), sch_img.affine), inc_nii)

    lh_load_df = pd.DataFrame(lh_load, index=cohort["participant_id"], columns=lh_labels)
    jhu_load_df = pd.DataFrame(jhu_load, index=cohort["participant_id"], columns=tract_names)
    lh_load_csv = os.path.join(OUT_LSM_DIR, "arc_lh100_lesion_load.csv")
    jhu_load_csv = os.path.join(OUT_LSM_DIR, "arc_jhu20_tract_load.csv")
    cohort_csv = os.path.join(OUT_LSM_DIR, "arc_qc_cohort.csv")

    lh_load_df.to_csv(lh_load_csv)
    jhu_load_df.to_csv(jhu_load_csv)
    cohort.to_csv(cohort_csv, index=False, encoding="utf-8-sig")

    print(f"  [OK] Cortical load matrix: {lh_load_df.shape} -> {lh_load_csv}", flush=True)
    print(f"  [OK] White-matter tract load matrix: {jhu_load_df.shape} -> {jhu_load_csv}", flush=True)
    print(f"  [OK] Lesion overlap NIfTI saved -> {inc_nii}", flush=True)

    print("\n================ [3/4] Running Region-Based Lesion-Symptom Mapping (RLSM) ================", flush=True)
    cov_full, cov_names = build_covariates(cohort)
    cov_vol = cov_full[["lesion_vol_ml"]].copy()
    print(f"  Auto-detected covariates for full model: {cov_names}", flush=True)

    y_sev = cohort["aphasia_severity"].to_numpy(dtype=np.float64)
    y_nf = cohort["is_nonfluent"].to_numpy(dtype=np.float64)

    # Coverage thresholds: at least 5% of cohort (or >=3 in dry-run) with >5% parcel damage
    min_n_cov = max(3, int(np.ceil(0.05 * n_sub)))

    roi_rows = []
    for j in range(len(lh_ids)):
        x = lh_load[:, j]
        n_damaged_5pct = int(np.sum(x >= 0.05))
        n_damaged_any = int(np.sum(x > 0.0))
        mean_load = float(np.mean(x))
        suff_cov = n_damaged_5pct >= min_n_cov

        # Model A: Global aphasia severity (100 - WAB_AQ)
        b_u, _, t_u, p_u, nu = fit_ols_tstat(y_sev, x, cov_df=None)
        b_v, _, t_v, p_v, nv = fit_ols_tstat(y_sev, x, cov_df=cov_vol)
        b_f, _, t_f, p_f, nf = fit_ols_tstat(y_sev, x, cov_df=cov_full)

        # Model B: Non-fluent (1) vs Fluent (0) dissociation
        _, _, t_nf_u, p_nf_u, nnfu = fit_ols_tstat(y_nf, x, cov_df=None)
        _, _, t_nf_v, p_nf_v, nnfv = fit_ols_tstat(y_nf, x, cov_df=cov_vol)
        _, _, t_nf_f, p_nf_f, nnff = fit_ols_tstat(y_nf, x, cov_df=cov_full)

        roi_rows.append({
            "id": int(lh_ids[j]),
            "label": lh_labels[j],
            "yeo7_network": lh_meta.loc[j, "yeo7_network"],
            "n_damaged_any": n_damaged_any,
            "n_damaged_5pct": n_damaged_5pct,
            "incidence_5pct": round(n_damaged_5pct / float(n_sub), 4),
            "mean_lesion_load": round(mean_load, 5),
            "sufficient_coverage": bool(suff_cov),
            "sev_beta_unadj": b_u,
            "sev_t_unadj": t_u,
            "sev_p_unadj": p_u,
            "sev_beta_voladj": b_v,
            "sev_t_voladj": t_v,
            "sev_p_voladj": p_v,
            "sev_beta_fulladj": b_f,
            "sev_t_fulladj": t_f,
            "sev_p_fulladj": p_f,
            "nf_t_unadj": t_nf_u,
            "nf_p_unadj": p_nf_u,
            "nf_t_voladj": t_nf_v,
            "nf_p_voladj": p_nf_v,
            "nf_t_fulladj": t_nf_f,
            "nf_p_fulladj": p_nf_f,
        })

    lsm_roi_df = pd.DataFrame(roi_rows)
    lsm_roi_csv = os.path.join(OUT_LSM_DIR, "rlsm_lh100_results.csv")
    lsm_roi_df.to_csv(lsm_roi_csv, index=False)

    # Tract-level disconnection-symptom mapping (JHU-20)
    tract_rows = []
    for k, tname in enumerate(tract_names):
        x = jhu_load[:, k]
        n_dam = int(np.sum(x >= 0.05))
        _, _, t_su, p_su, _ = fit_ols_tstat(y_sev, x, cov_df=None)
        _, _, t_sv, p_sv, _ = fit_ols_tstat(y_sev, x, cov_df=cov_vol)
        _, _, t_sf, p_sf, _ = fit_ols_tstat(y_sev, x, cov_df=cov_full)
        _, _, t_nfu, p_nfu, _ = fit_ols_tstat(y_nf, x, cov_df=None)
        _, _, t_nfv, p_nfv, _ = fit_ols_tstat(y_nf, x, cov_df=cov_vol)
        _, _, t_nff, p_nff, _ = fit_ols_tstat(y_nf, x, cov_df=cov_full)
        tract_rows.append({
            "tract_name": tname,
            "mean_tract_load": round(float(np.mean(x)), 5),
            "n_damaged_5pct": n_dam,
            "sev_t_unadj": t_su,
            "sev_p_unadj": p_su,
            "sev_t_voladj": t_sv,
            "sev_p_voladj": p_sv,
            "sev_t_fulladj": t_sf,
            "sev_p_fulladj": p_sf,
            "nf_t_unadj": t_nfu,
            "nf_p_unadj": p_nfu,
            "nf_t_voladj": t_nfv,
            "nf_p_voladj": p_nfv,
            "nf_t_fulladj": t_nff,
            "nf_p_fulladj": p_nff,
        })

    lsm_tract_df = pd.DataFrame(tract_rows)
    lsm_tract_csv = os.path.join(OUT_LSM_DIR, "rlsm_jhu20_tracts_results.csv")
    lsm_tract_df.to_csv(lsm_tract_csv, index=False)

    # Print quick diagnostic summaries
    n_cov = int(lsm_roi_df["sufficient_coverage"].sum())
    vol_r, vol_p = spearmanr(cohort["mni_lesion_ml"], cohort["aphasia_severity"], nan_policy="omit")
    print(f"  Total lesion volume vs aphasia severity: Spearman r = {vol_r:.3f}, p = {vol_p:.2e}", flush=True)
    print(f"  LH-100 parcels passing coverage threshold (>={min_n_cov} subjects with >=5% load): {n_cov}/100", flush=True)

    cov_sub = lsm_roi_df[lsm_roi_df["sufficient_coverage"]].copy()
    print("\n  Top 5 LH parcels associated with Aphasia Severity (full covariate-adjusted t):")
    print(cov_sub.nlargest(5, "sev_t_fulladj")[["id", "label", "incidence_5pct", "sev_t_voladj", "sev_t_fulladj", "sev_p_fulladj"]].to_string(index=False))

    print("\n  Top 5 LH Tracts associated with Aphasia Severity (volume-adjusted t):")
    lh_tracts = lsm_tract_df[lsm_tract_df["tract_name"].str.contains(" L$", regex=True)]
    print(lh_tracts.nlargest(5, "sev_t_voladj")[["tract_name", "mean_tract_load", "sev_t_unadj", "sev_t_voladj", "nf_t_voladj"]].to_string(index=False))

    print("\n================ [4/4] Saving Diagnostic Summary Figure & Run Metadata ================", flush=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    valid_p = cov_sub.dropna(subset=["sev_t_fulladj"])
    axes[0].scatter(valid_p["incidence_5pct"] * 100, valid_p["sev_t_fulladj"], alpha=0.75, edgecolors="k", linewidths=0.4)
    axes[0].axhline(0, color="gray", ls="--", lw=0.8)
    axes[0].set_xlabel("Parcel Lesion Incidence (% of subjects >=5% load)")
    axes[0].set_ylabel("Aphasia Severity RLSM t-stat (Full-Adj)")
    axes[0].set_title(f"LH-100 Incidence vs RLSM t ({mode_tag})")

    lh_plot = lh_tracts.dropna(subset=["sev_t_voladj"]).sort_values("sev_t_voladj")
    axes[1].barh(lh_plot["tract_name"], lh_plot["sev_t_voladj"], color="steelblue")
    axes[1].axvline(0, color="gray", ls="--", lw=0.8)
    axes[1].set_xlabel("Volume-Adjusted t-stat (Aphasia Severity)")
    axes[1].set_title(f"Left-Hemisphere JHU Tract Disconnection ({mode_tag})")

    fig.tight_layout()
    fig_path = os.path.join(OUT_LSM_DIR, "rlsm_diagnostic_overview.png")
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    summary = {
        "mode": mode_tag,
        "is_full_cohort": bool(is_full),
        "n_registered_found": int(n_total_reg),
        "n_qc_pass": int(n_pass),
        "n_qc_flagged": int(n_fail),
        "n_lh100_covered": int(n_cov),
        "min_n_coverage_threshold": int(min_n_cov),
        "covariates_used": cov_names,
        "vol_severity_spearman_r": round(float(vol_r), 4),
        "vol_severity_spearman_p": float(vol_p),
    }
    with open(os.path.join(OUT_LSM_DIR, "lsm_run_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"  [ALL DONE] Saved RLSM tables & diagnostic plot -> {OUT_LSM_DIR}", flush=True)


if __name__ == "__main__":
    main()