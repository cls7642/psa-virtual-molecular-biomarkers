import os
import requests
import numpy as np
import pandas as pd
import nibabel as nib

BASE_DIR = os.environ.get("PSA_PROJECT_DIR", ".")
ATLAS_DIR = os.path.join(BASE_DIR, "ref_data", "atlas")
TRACT_DIR = os.path.join(BASE_DIR, "ref_data", "tracts")
GENE_DIR = os.path.join(BASE_DIR, "ref_data", "gene_sets")
GMT_DIR = os.path.join(GENE_DIR, "gmt")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
NULL_DIR = os.path.join(OUT_DIR, "spatial_nulls")

SCHAEFER_2MM_PATH = os.path.join(
    ATLAS_DIR, "schaefer_2018",
    "Schaefer2018_200Parcels_7Networks_order_FSLMNI152_2mm.nii.gz"
)
SCHAEFER_INFO_CSV = os.path.join(ATLAS_DIR, "schaefer200_info.csv")
JHU_PROB_PATH = os.path.join(TRACT_DIR, "JHU-ICBM-tracts-prob-2mm.nii.gz")
CELLTYPE_RAW_CSV = os.path.join(GENE_DIR, "celltypes_PSP.csv")
AHBA_LH_CSV = os.path.join(OUT_DIR, "ahba_schaefer200_LH100.csv")
REG_LOG_CSV = os.path.join(OUT_DIR, "registration_log.csv")

os.makedirs(GMT_DIR, exist_ok=True)
os.makedirs(NULL_DIR, exist_ok=True)


def step1_build_schaefer_lh_geometry():
    print("\n================ [1/3] Building LH-100 Geometry, Affine QC & Spatial Null Basis ================", flush=True)
    sch_img = nib.load(SCHAEFER_2MM_PATH)
    sch_data = np.rint(sch_img.get_fdata()).astype(np.int32)
    jhu_img = nib.load(JHU_PROB_PATH)

    # Verify exact spatial grid alignment between Schaefer 2mm and JHU 2mm
    shape_match = (sch_img.shape[:3] == jhu_img.shape[:3])
    aff_diff = float(np.max(np.abs(sch_img.affine - jhu_img.affine)))
    print(f"  [QC] Schaefer vs JHU 2mm grid match: shape_equal={shape_match}, max_affine_diff={aff_diff:.2e}", flush=True)

    info_df = pd.read_csv(SCHAEFER_INFO_CSV)
    lh_info = info_df[info_df["hemisphere"] == "L"].sort_values("id").reset_index(drop=True)
    vox_vol_ml = float(np.prod(sch_img.header.get_zooms()[:3])) / 1000.0

    rows = []
    coords = []
    for _, r in lh_info.iterrows():
        rid = int(r["id"])
        label = str(r["label"])
        parts = label.split("_")
        # Format: 7Networks_LH_<Network>_<Subregion>_<Index>
        yeo_net = parts[2] if len(parts) >= 3 else "Unknown"
        ijk = np.argwhere(sch_data == rid)
        n_vox = int(len(ijk))
        if n_vox > 0:
            xyz = nib.affines.apply_affine(sch_img.affine, ijk)
            cx, cy, cz = xyz.mean(axis=0).tolist()
        else:
            cx, cy, cz = np.nan, np.nan, np.nan
        coords.append([cx, cy, cz])
        rows.append({
            "id": rid,
            "label": label,
            "yeo7_network": yeo_net,
            "n_voxels_2mm": n_vox,
            "volume_ml": round(n_vox * vox_vol_ml, 3),
            "mni_x": round(cx, 2),
            "mni_y": round(cy, 2),
            "mni_z": round(cz, 2),
        })

    meta_df = pd.DataFrame(rows)
    meta_csv = os.path.join(NULL_DIR, "schaefer200_LH100_metadata.csv")
    meta_df.to_csv(meta_csv, index=False)

    # Pairwise Euclidean distance matrix (100 x 100, in mm)
    C = np.array(coords, dtype=np.float64)
    diff = C[:, None, :] - C[None, :, :]
    dist_mm = np.sqrt(np.sum(diff ** 2, axis=-1))

    # Inverse-distance spatial weight matrix W and doubly-centered Moran's Eigenvector Maps (MEM)
    n = len(meta_df)
    W = np.zeros((n, n), dtype=np.float64)
    off = ~np.eye(n, dtype=bool)
    W[off] = 1.0 / np.maximum(dist_mm[off], 1e-6)
    W = W / np.sum(W) * n  # Normalize total weight scale

    H = np.eye(n) - np.ones((n, n)) / float(n)
    M = H @ W @ H
    M = 0.5 * (M + M.T)
    eigvals, eigvecs = np.linalg.eigh(M)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    npz_path = os.path.join(NULL_DIR, "lh100_spatial_null_basis.npz")
    np.savez(
        npz_path,
        roi_ids=meta_df["id"].to_numpy(dtype=np.int32),
        coords_mni=C,
        dist_mm=dist_mm,
        weight_W=W,
        mem_eigvals=eigvals,
        mem_eigvecs=eigvecs,
    )

    print(f"  [OK] LH-100 metadata saved: {meta_csv}", flush=True)
    print("  Yeo 7-Network parcel counts in LH-100:", meta_df["yeo7_network"].value_counts().to_dict(), flush=True)
    print(f"  [OK] Spatial null basis saved: {npz_path} | Distance range (off-diag): {dist_mm[off].min():.1f} - {dist_mm[off].max():.1f} mm", flush=True)
    print(f"  [OK] Positive MEM eigenvectors (spatial autocorrelation modes): {int(np.sum(eigvals > 1e-6))}/{n}", flush=True)


def step2_audit_celltypes(ahba_set):
    print("\n================ [2/3] Auditing 7 Cortical Cell-Type Marker Gene Sets ================", flush=True)
    df = pd.read_csv(CELLTYPE_RAW_CSV)
    print(f"  Raw columns: {list(df.columns)} | Rows: {len(df)}", flush=True)

    cols_low = {c.lower(): c for c in df.columns}
    gene_col = cols_low.get("gene") or cols_low.get("symbol") or cols_low.get("gene_symbol") or df.columns[0]
    cls_col = cols_low.get("class") or cols_low.get("celltype") or cols_low.get("cell_type") or df.columns[1]

    clean = df[[gene_col, cls_col]].dropna().copy()
    clean.columns = ["gene_symbol", "cell_type"]
    clean["gene_symbol"] = clean["gene_symbol"].astype(str).str.strip()
    clean["cell_type"] = clean["cell_type"].astype(str).str.strip()
    clean = clean.drop_duplicates(subset=["gene_symbol", "cell_type"])
    clean["in_ahba_15633"] = clean["gene_symbol"].isin(ahba_set)

    out_csv = os.path.join(GENE_DIR, "celltypes_7class_AHBA15633.csv")
    clean.to_csv(out_csv, index=False)

    summary = clean.groupby("cell_type").agg(
        total_markers=("gene_symbol", "count"),
        in_ahba=("in_ahba_15633", "sum"),
    )
    print(summary.to_string(), flush=True)
    print(f"  [OK] Clean cell-type table saved: {out_csv}", flush=True)


def step3_download_pathway_gmts(ahba_set):
    print("\n================ [3/3] Downloading Offline Enrichr Pathway Libraries (GMT) ================", flush=True)
    libs = [
        ("GO_Biological_Process_2023", "GO_Biological_Process_2023.gmt"),
        ("GO_Cellular_Component_2023", "GO_Cellular_Component_2023.gmt"),
        ("Reactome_2022", "Reactome_2022.gmt"),
    ]
    for lib_name, fname in libs:
        dest = os.path.join(GMT_DIR, fname)
        if not (os.path.exists(dest) and os.path.getsize(dest) > 5000):
            url = f"https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName={lib_name}"
            try:
                print(f"  [DOWN] {lib_name} ...", flush=True)
                r = requests.get(url, timeout=120, headers={"User-Agent": "Mozilla/5.0"})
                r.raise_for_status()
                text = r.text
                if len(text.splitlines()) < 50:
                    print(f"  [WARN] Unexpected short response for {lib_name} ({len(text.splitlines())} lines)", flush=True)
                    continue
                with open(dest, "w", encoding="utf-8") as f:
                    f.write(text)
            except Exception as e:
                print(f"  [WARN] Failed to download {lib_name}: {e}", flush=True)
                continue
        else:
            print(f"  [SKIP] Exists: {fname}", flush=True)

        # Quick audit of pathway counts and overlap with AHBA 15,633
        n_terms = 0
        n_valid_15_500 = 0
        covered_genes = set()
        with open(dest, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 3:
                    continue
                n_terms += 1
                genes = {g.split(",")[0].strip() for g in parts[2:] if g.strip()}
                ov = genes & ahba_set
                if 15 <= len(ov) <= 500:
                    n_valid_15_500 += 1
                    covered_genes.update(ov)
        print(f"  [OK] {fname} | Total terms: {n_terms} | Terms with 15-500 AHBA genes: {n_valid_15_500} | Unique AHBA genes covered: {len(covered_genes)}", flush=True)


if __name__ == "__main__":
    ahba_genes = list(pd.read_csv(AHBA_LH_CSV, nrows=1, index_col=0).columns)
    ahba_set = set(ahba_genes)
    step1_build_schaefer_lh_geometry()
    step2_audit_celltypes(ahba_set)
    step3_download_pathway_gmts(ahba_set)

    if os.path.exists(REG_LOG_CSV):
        rlog = pd.read_csv(REG_LOG_CSV)
        ok_df = rlog[rlog["status"] == "OK"]
        n_done = len(rlog)
        mean_sec = float(ok_df["elapsed_sec"].mean()) if len(ok_df) > 0 else 75.0
        rem_hrs = (228 - n_done) * mean_sec / 3600.0
        print(f"\n[ARC Reg Status] Done: {n_done}/228 | OK: {len(ok_df)} | Err: {n_done - len(ok_df)} | Avg: {mean_sec:.1f}s/sub | Est. remaining: {rem_hrs:.2f} h", flush=True)