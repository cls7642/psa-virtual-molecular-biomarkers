import os
import re
import glob
import requests
import pandas as pd
import numpy as np
from nilearn import datasets
import abagen

# Compatibility patches for abagen 0.1.3 on pandas 2.0+ / numpy 1.26+
if not hasattr(np, "float"):
    np.float = float
if not hasattr(np, "int"):
    np.int = int
if not hasattr(np, "bool"):
    np.bool = bool
if not hasattr(pd.DataFrame, "append"):
    pd.DataFrame.append = lambda self, other, ignore_index=False, verify_integrity=False, sort=False: pd.concat(
        [self, other], ignore_index=ignore_index, verify_integrity=verify_integrity, sort=sort
    )
if not hasattr(pd.Series, "append"):
    pd.Series.append = lambda self, to_append, ignore_index=False, verify_integrity=False: pd.concat(
        [self, to_append], ignore_index=ignore_index, verify_integrity=verify_integrity
    )
if not hasattr(pd.DataFrame, "iteritems"):
    pd.DataFrame.iteritems = pd.DataFrame.items
if not hasattr(pd.Series, "iteritems"):
    pd.Series.iteritems = pd.Series.items

_orig_read_csv = pd.read_csv
def _compat_read_csv(*args, **kwargs):
    squeeze = kwargs.pop("squeeze", False)
    res = _orig_read_csv(*args, **kwargs)
    if squeeze and isinstance(res, pd.DataFrame) and res.shape[1] == 1:
        return res.iloc[:, 0]
    return res
pd.read_csv = _compat_read_csv

BASE_DIR = os.environ.get("PSA_PROJECT_DIR", ".")
ARC_DIR = os.path.join(BASE_DIR, "ARC_ds004884")
ATLAS_DIR = os.path.join(BASE_DIR, "ref_data", "atlas")
TPL_DIR = os.path.join(BASE_DIR, "ref_data", "template")
AHBA_DIR = os.path.join(BASE_DIR, "ref_data", "ahba")
GENE_DIR = os.path.join(BASE_DIR, "ref_data", "gene_sets")
OUT_DIR = os.path.join(BASE_DIR, "outputs")


def download_file(url, dest_path):
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 0:
        print(f"  [SKIP] Already exists: {os.path.basename(dest_path)}")
        return True
    print(f"  [DOWN] Downloading: {os.path.basename(dest_path)} ...")
    r = requests.get(url, stream=True, timeout=120)
    r.raise_for_status()
    with open(dest_path, "wb") as f:
        for chunk in r.iter_content(chunk_size=1024 * 256):
            if chunk:
                f.write(chunk)
    print(f"  [DONE] Saved to: {dest_path}")
    return True


def step1_arc_qc_and_manifest():
    print("\n================ [1/4] ARC QC & Lesion-T2w Matching ================")
    pheno_path = os.path.join(ARC_DIR, "participants.tsv")
    pheno = pd.read_csv(pheno_path, sep="\t", na_values=["n/a", "NA", ""])

    mask_files = sorted(glob.glob(os.path.join(ARC_DIR, "derivatives", "lesion_masks", "**", "*.nii.gz"), recursive=True))
    records = []
    for mf in mask_files:
        fname = os.path.basename(mf)
        m_sub = re.search(r"(sub-M\d+)", mf)
        m_ses = re.search(r"(ses-\d+)", mf)
        sub_id = m_sub.group(1) if m_sub else ""
        ses_id = m_ses.group(1) if m_ses else ""

        anat_dir = os.path.join(ARC_DIR, sub_id, ses_id, "anat")
        exact_t2 = os.path.join(anat_dir, fname.replace("_desc-lesion_mask.nii.gz", ".nii.gz"))
        if os.path.exists(exact_t2):
            t2_path = exact_t2
            match_type = "exact"
        else:
            cand = sorted(glob.glob(os.path.join(anat_dir, "*T2w.nii.gz")))
            t2_path = cand[0] if cand else ""
            match_type = "fallback_t2" if t2_path else "missing"

        cand_t1 = sorted(glob.glob(os.path.join(anat_dir, "*T1w.nii.gz")))
        t1_path = cand_t1[0] if cand_t1 else ""

        records.append({
            "participant_id": sub_id,
            "session_id": ses_id,
            "mask_path": mf,
            "t2w_path": t2_path,
            "t1w_path": t1_path,
            "t2w_match": match_type,
        })

    mask_df = pd.DataFrame(records)
    merged = pd.merge(pheno, mask_df, on="participant_id", how="outer")
    manifest_csv = os.path.join(OUT_DIR, "arc_manifest.csv")
    merged.to_csv(manifest_csv, index=False, encoding="utf-8-sig")

    valid_both = merged[merged["mask_path"].notna() & merged["wab_aq"].notna()]
    print(f"Phenotype rows: {len(pheno)} | Local lesion masks: {len(mask_df)}")
    print(f"T2w match -> exact: {(mask_df['t2w_match'] == 'exact').sum()} | fallback: {(mask_df['t2w_match'] == 'fallback_t2').sum()} | missing: {(mask_df['t2w_match'] == 'missing').sum()}")
    print(f"Subjects with BOTH lesion mask and WAB-AQ: {len(valid_both)}")
    print("\nWAB Aphasia Subtype Counts:")
    print(valid_both["wab_type"].fillna("Missing/None").value_counts(dropna=False))
    print(f"\nManifest saved to: {manifest_csv}")


def step2_download_templates_and_genesets():
    print("\n================ [2/4] Downloading MNI152 2mm T2w Template & Cell Markers ================")
    files = [
        ("https://templateflow.s3.amazonaws.com/tpl-MNI152NLin2009cAsym/tpl-MNI152NLin2009cAsym_res-02_T2w.nii.gz",
         os.path.join(TPL_DIR, "tpl-MNI152NLin2009cAsym_res-02_T2w.nii.gz")),
        ("https://templateflow.s3.amazonaws.com/tpl-MNI152NLin2009cAsym/tpl-MNI152NLin2009cAsym_res-02_desc-brain_mask.nii.gz",
         os.path.join(TPL_DIR, "tpl-MNI152NLin2009cAsym_res-02_desc-brain_mask.nii.gz")),
        ("https://raw.githubusercontent.com/jms290/PolySyn_MSNs/master/Data/AHBA/celltypes_PSP.csv",
         os.path.join(GENE_DIR, "celltypes_PSP.csv")),
    ]
    for url, path in files:
        try:
            download_file(url, path)
        except Exception as e:
            print(f"  [WARN] Failed to download {os.path.basename(path)}: {e}")


def step3_fetch_schaefer200():
    print("\n================ [3/4] Fetching Schaefer 200 Atlas (1mm & 2mm) ================")
    sch_1mm = datasets.fetch_atlas_schaefer_2018(n_rois=200, yeo_networks=7, resolution_mm=1, data_dir=ATLAS_DIR)
    sch_2mm = datasets.fetch_atlas_schaefer_2018(n_rois=200, yeo_networks=7, resolution_mm=2, data_dir=ATLAS_DIR)

    raw_labels = [lb.decode("utf-8") if isinstance(lb, bytes) else str(lb) for lb in sch_1mm.labels]
    if len(raw_labels) == 201 and raw_labels[0].lower() == "background":
        raw_labels = raw_labels[1:]

    info_df = pd.DataFrame({
        "id": range(1, len(raw_labels) + 1),
        "label": raw_labels,
        "hemisphere": ["L" if "_LH_" in lb else "R" for lb in raw_labels],
        "structure": ["cortex"] * len(raw_labels),
    })
    info_csv = os.path.join(ATLAS_DIR, "schaefer200_info.csv")
    info_df.to_csv(info_csv, index=False)
    print(f"1mm atlas: {sch_1mm.maps}")
    print(f"2mm atlas: {sch_2mm.maps}")
    print(f"Atlas info saved: {info_csv} (Total ROIs: {len(info_df)}, LH: {(info_df['hemisphere']=='L').sum()})")
    return sch_1mm.maps, info_csv, info_df


def step4_build_ahba_matrix(atlas_1mm_path, info_csv, info_df):
    print("\n================ [4/4] Fetching AHBA via abagen & Building Expression Matrix ================")
    print("Note: First run downloads 6 human donors (~4 GB) to $PSA_PROJECT_DIR\\ref_data\\ahba. Re-run resumes if interrupted.")

    expr_all, counts, report = abagen.get_expression_data(
        atlas=atlas_1mm_path,
        atlas_info=info_csv,
        ibf_threshold=0.5,
        probe_selection="diff_stability",
        donor_probes="aggregate",
        lr_mirror=None,
        missing="centroids",
        sample_norm="srs",
        gene_norm="srs",
        region_agg="donors",
        data_dir=AHBA_DIR,
        return_counts=True,
        return_report=True,
        verbose=1,
        n_proc=1,
    )

    lh_ids = info_df.loc[info_df["hemisphere"] == "L", "id"].tolist()
    expr_lh = expr_all.loc[lh_ids]

    all_csv = os.path.join(OUT_DIR, "ahba_schaefer200_all.csv")
    lh_csv = os.path.join(OUT_DIR, "ahba_schaefer200_LH100.csv")
    cnt_csv = os.path.join(OUT_DIR, "ahba_schaefer200_sample_counts.csv")
    rep_txt = os.path.join(OUT_DIR, "abagen_methods_report.txt")

    expr_all.to_csv(all_csv)
    expr_lh.to_csv(lh_csv)
    counts.to_csv(cnt_csv)
    with open(rep_txt, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"\n[ALL DONE] Full-brain matrix: {expr_all.shape} -> {all_csv}")
    print(f"[CORE MATRIX] Left-hemisphere matrix: {expr_lh.shape} (NaNs: {int(expr_lh.isna().sum().sum())}) -> {lh_csv}")
    print(f"[COUNTS] {cnt_csv}")
    print(f"[METHODS REPORT] {rep_txt}")


if __name__ == "__main__":
    step1_arc_qc_and_manifest()
    step2_download_templates_and_genesets()
    atlas_1mm, info_csv, info_df = step3_fetch_schaefer200()
    step4_build_ahba_matrix(atlas_1mm, info_csv, info_df)