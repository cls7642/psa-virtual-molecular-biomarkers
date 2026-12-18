"""
35_run_batch79_dl_lesion_pipeline.py
------------------------------------
Full 79-patient Chinese external validation cohort automated 3D stroke lesion
segmentation, lesion-protected CFM-SyN registration to the exact ARC main-study
MNI152 2mm grid (91x109x91), automated QC tiering, paired _post T1w subacute
fogging rescue comparison, and multi-page PDF QC report generation.

Features:
  - Uses official DKFZ ATLAS v2.0 nnU-Net v2 3d_fullres `fold_all` (655 cases),
    with automatic fallback to `fold_0` if `fold_all` download fails.
  - Pure CPU (12 threads), TTA=OFF, sequential execution, gc.collect() per case
    to stay safely within 15.5 GB RAM.
  - Per-case checkpoint/resume support & live CSV persistence after every case.
"""

from __future__ import annotations

import gc
import os
import shutil
import time
from pathlib import Path

# Set threading & nnUNet env vars BEFORE importing ants / torch / nnunetv2
os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "12"
os.environ["OMP_NUM_THREADS"] = "12"
os.environ["MKL_NUM_THREADS"] = "12"
os.environ["nnUNet_n_proc_DA"] = "4"

import ants
import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from nilearn import datasets, image
from safetensors import safe_open
from scipy import ndimage

torch.set_num_threads(12)

from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor


# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(os.environ.get("PSA_PROJECT_DIR", "."))
T1_PRE_DIR = PROJECT_ROOT / "data" / "chinese_ext" / "t1_pre_nii"
T1_POST_SRC_ROOT = Path(os.environ.get("EXTERNAL_DATA_DIR", "./external_data")) / "T1Img"
CLINICAL_CSV = PROJECT_ROOT / "outputs" / "chinese_ext" / "chinese_ext_79_clinical.csv"
SCHAEFER_2MM_REF = (
    PROJECT_ROOT
    / "ref_data"
    / "atlas"
    / "schaefer_2018"
    / "Schaefer2018_200Parcels_7Networks_order_FSLMNI152_2mm.nii.gz"
)

HF_REPO_ID = "MIC-DKFZ/nnUNet_atlas2022-stroke"
HF_BASE_SUBDIR = "Dataset207_Atlas22/nnUNetTrainer__nnUNetPlans__3d_fullres"
MODEL_LOCAL_ROOT = PROJECT_ROOT / "models" / "nnunet_atlas2022"
MODEL_DIR = MODEL_LOCAL_ROOT / HF_BASE_SUBDIR

OUT_ROOT = PROJECT_ROOT / "outputs" / "chinese_ext" / "batch79_dl_seg"
DIR_MNI1_IN = OUT_ROOT / "tmp_mni1mm_inputs"
DIR_MNI1_MASK = OUT_ROOT / "masks_mni1mm_affine"
DIR_NATIVE_MASK = OUT_ROOT / "masks_native"
DIR_SYN_MASK = OUT_ROOT / "masks_mni2mm_syn"
DIR_SYN_T1 = OUT_ROOT / "warped_t1_mni2mm"
DIR_RESCUE = OUT_ROOT / "post_fogging_rescue"

SUMMARY_CSV = OUT_ROOT / "batch79_dl_seg_summary.csv"
RESCUE_CSV = DIR_RESCUE / "post_fogging_rescue_summary.csv"
QC_PDF = OUT_ROOT / "Batch79_DL_QC_Report.pdf"
RESCUE_PDF = OUT_ROOT / "Post_Fogging_Rescue_Comparison.pdf"

Z_SLICES_MM = [-10, 0, 10, 20, 30, 40]

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# ---------------------------------------------------------------------------
# Model Preparation (fold_all with automatic fallback to fold_0)
# ---------------------------------------------------------------------------
def convert_safetensors_to_pth(sf_path: Path, pth_path: Path) -> Path:
    """Convert HF nnU-Net v2 safetensors checkpoint to .pth restoring PyTorch shared-module aliases."""
    with safe_open(str(sf_path), framework="pt", device="cpu") as f:
        raw_weights = {k: f.get_tensor(k) for k in f.keys() if k != "__nnunet_checkpoint_state__"}

    weights = dict(raw_weights)
    for k, v in list(raw_weights.items()):
        if ".conv." in k:
            weights[k.replace(".conv.", ".all_modules.0.")] = v
        elif ".norm." in k:
            weights[k.replace(".norm.", ".all_modules.1.")] = v
    for k, v in list(weights.items()):
        if k.startswith("encoder."):
            weights["decoder." + k] = v

    ckpt = {
        "trainer_name": "nnUNetTrainer",
        "init_args": {"configuration": "3d_fullres"},
        "inference_allowed_mirroring_axes": (0, 1, 2),
        "network_weights": weights,
    }
    torch.save(ckpt, str(pth_path))
    return pth_path


def prepare_model_fold() -> tuple[str | int, Path]:
    """Download/convert fold_all; fall back to fold_0 if download fails."""
    fold_all_dir = MODEL_DIR / "fold_all"
    fold_all_pth = fold_all_dir / "checkpoint_final.pth"
    fold_all_sf = fold_all_dir / "checkpoint_final.safetensors"

    if fold_all_pth.exists():
        print(f"  Using cached fold_all checkpoint: {fold_all_pth}")
        return "all", fold_all_pth

    try:
        if not fold_all_sf.exists():
            print("  Downloading fold_all/checkpoint_final.safetensors from HuggingFace ...")
            hf_hub_download(
                repo_id=HF_REPO_ID,
                filename=f"{HF_BASE_SUBDIR}/fold_all/checkpoint_final.safetensors",
                local_dir=str(MODEL_LOCAL_ROOT),
            )
        print("  Converting fold_all/checkpoint_final.safetensors -> checkpoint_final.pth ...")
        convert_safetensors_to_pth(fold_all_sf, fold_all_pth)
        print(f"  [READY] fold_all checkpoint ({fold_all_pth.stat().st_size / 1e6:.2f} MB)")
        return "all", fold_all_pth
    except Exception as exc:
        print(f"  [WARN] fold_all setup failed ({exc}); falling back to fold_0.")
        fold0_pth = MODEL_DIR / "fold_0" / "checkpoint_final.pth"
        fold0_sf = MODEL_DIR / "fold_0" / "checkpoint_final.safetensors"
        if not fold0_pth.exists():
            convert_safetensors_to_pth(fold0_sf, fold0_pth)
        return 0, fold0_pth


# ---------------------------------------------------------------------------
# Templates (MNI152 1mm for nnU-Net + ARC-aligned FSL MNI152 2mm 91x109x91)
# ---------------------------------------------------------------------------
def prepare_templates() -> dict:
    mni1_path = OUT_ROOT / "mni152_1mm_template.nii.gz"
    mni2_fsl_path = OUT_ROOT / "mni152_2mm_fslgrid_T1.nii.gz"
    mni2_bm_path = OUT_ROOT / "mni152_2mm_fslgrid_brainmask.nii.gz"

    mni1_img = datasets.load_mni152_template(resolution=1)
    if not mni1_path.exists():
        nib.save(mni1_img, str(mni1_path))

    schaefer_ref = nib.load(str(SCHAEFER_2MM_REF))
    if not mni2_fsl_path.exists():
        mni2_fsl_img = image.resample_to_img(mni1_img, schaefer_ref, interpolation="continuous")
        nib.save(mni2_fsl_img, str(mni2_fsl_path))
    else:
        mni2_fsl_img = nib.load(str(mni2_fsl_path))

    if not mni2_bm_path.exists():
        bm1 = datasets.load_mni152_brain_mask(resolution=1)
        bm2 = image.resample_to_img(bm1, schaefer_ref, interpolation="nearest")
        nib.save(bm2, str(mni2_bm_path))
    else:
        bm2 = nib.load(str(mni2_bm_path))

    aff2 = mni2_fsl_img.affine
    sh2 = mni2_fsl_img.shape
    ix, iy, iz = np.meshgrid(np.arange(sh2[0]), np.arange(sh2[1]), np.arange(sh2[2]), indexing="ij")
    x_mm = aff2[0, 0] * ix + aff2[0, 3]
    y_mm = aff2[1, 1] * iy + aff2[1, 3]
    z_mm = aff2[2, 2] * iz + aff2[2, 3]

    return {
        "mni1_ants": ants.image_read(str(mni1_path)),
        "mni2_ants": ants.image_read(str(mni2_fsl_path)),
        "mni2_affine": aff2,
        "mni2_header": mni2_fsl_img.header,
        "mni2_bm": bm2.get_fdata() > 0.5,
        "x_mm": x_mm,
        "y_mm": y_mm,
        "z_mm": z_mm,
    }


# ---------------------------------------------------------------------------
# Core 2-Stage Per-Subject Processing
# ---------------------------------------------------------------------------
def run_two_stage_case(
    t1_path: Path,
    stem: str,
    predictor: nnUNetPredictor,
    tpl: dict,
    out_mni1_in: Path,
    out_mni1_mask: Path,
    out_nat_mask: Path,
    out_syn_full: Path,
    out_syn_lh: Path,
    out_syn_t1: Path,
) -> dict:
    """Run Stage A (Affine 1mm + nnU-Net DL + inv to native) and Stage B (CFM-SyN -> MNI 2mm)."""
    t0 = time.time()

    # --- Stage A: Affine -> MNI152 1mm + nnU-Net v2 3d_fullres ---
    t_aff0 = time.time()
    t1_nat_ants = ants.image_read(str(t1_path))
    reg_aff = ants.registration(
        fixed=tpl["mni1_ants"],
        moving=t1_nat_ants,
        type_of_transform="Affine",
        verbose=False,
    )
    t1_mni1_ants = reg_aff["warpedmovout"]
    dt_aff = time.time() - t_aff0

    t_dl0 = time.time()
    if not out_mni1_mask.exists():
        ants.image_write(t1_mni1_ants, str(out_mni1_in))
        predictor.predict_from_files(
            [[str(out_mni1_in)]],
            [str(out_mni1_mask)],
            save_probabilities=False,
            overwrite=True,
            num_processes_preprocessing=1,
            num_processes_segmentation_export=1,
            folder_with_segs_from_prev_stage=None,
            num_parts=1,
            part_id=0,
        )
    dt_dl = time.time() - t_dl0

    # Inverse Affine mask -> Native T1w space
    mask_mni1_ants = ants.image_read(str(out_mni1_mask))
    mask_nat_ants = ants.apply_transforms(
        fixed=t1_nat_ants,
        moving=mask_mni1_ants,
        transformlist=reg_aff["invtransforms"],
        interpolator="nearestNeighbor",
    )
    ants.image_write(mask_nat_ants, str(out_nat_mask))
    mask_nat_nib = nib.load(str(out_nat_mask))
    mask_nat_arr = (mask_nat_nib.get_fdata() > 0.5).astype(np.uint8)
    nib.save(nib.Nifti1Image(mask_nat_arr, mask_nat_nib.affine, mask_nat_nib.header), str(out_nat_mask))

    t1_nat_nib = nib.load(str(t1_path))
    nat_vox_vol_ml = float(np.prod(t1_nat_nib.header.get_zooms()[:3])) / 1000.0
    native_vol_ml = float(mask_nat_arr.sum()) * nat_vox_vol_ml

    # --- Stage B: Lesion-Protected CFM-SyNOnly from MNI1mm Affine -> ARC MNI152 2mm (91x109x91) ---
    t_syn0 = time.time()
    mask_mni1_bin = (mask_mni1_ants.numpy() > 0.5)
    if mask_mni1_bin.sum() > 0:
        # Dilate lesion mask by 2mm (2 voxels in 1mm MNI space) and invert for cost-function masking
        dilated_mni1 = ndimage.binary_dilation(mask_mni1_bin, iterations=2)
        inv_mask_ants = ants.from_numpy(
            (~dilated_mni1).astype(np.float32),
            origin=t1_mni1_ants.origin,
            spacing=t1_mni1_ants.spacing,
            direction=t1_mni1_ants.direction,
        )
        reg_syn = ants.registration(
            fixed=tpl["mni2_ants"],
            moving=t1_mni1_ants,
            type_of_transform="SyNOnly",
            moving_mask=inv_mask_ants,
            verbose=False,
        )
    else:
        reg_syn = ants.registration(
            fixed=tpl["mni2_ants"],
            moving=t1_mni1_ants,
            type_of_transform="SyNOnly",
            verbose=False,
        )

    # Save CFM-SyN warped T1w in ARC MNI2mm grid for QC PDF
    ants.image_write(reg_syn["warpedmovout"], str(out_syn_t1))

    # Warp MNI1mm DL binary mask via CFM-SyNOnly forward transforms and write via ants.image_write
    mask_syn_ants = ants.apply_transforms(
        fixed=tpl["mni2_ants"],
        moving=mask_mni1_ants,
        transformlist=reg_syn["fwdtransforms"],
        interpolator="nearestNeighbor",
    )
    dt_syn = time.time() - t_syn0

    ants.image_write(mask_syn_ants, str(out_syn_full))
    syn_full_nib = nib.load(str(out_syn_full))
    mask_full = (syn_full_nib.get_fdata() > 0.5).astype(np.uint8)
    lh_bool = tpl["x_mm"] < 0.0
    rh_bool = tpl["x_mm"] > 0.0
    mask_lh = (mask_full & lh_bool.astype(np.uint8)).astype(np.uint8)
    mask_rh = (mask_full & rh_bool.astype(np.uint8)).astype(np.uint8)

    nib.save(nib.Nifti1Image(mask_full, syn_full_nib.affine, syn_full_nib.header), str(out_syn_full))
    nib.save(nib.Nifti1Image(mask_lh, syn_full_nib.affine, syn_full_nib.header), str(out_syn_lh))

    # Remove large temporary 1mm input to keep disk tidy
    if out_mni1_in.exists():
        out_mni1_in.unlink(missing_ok=True)

    full_vol_ml = float(mask_full.sum()) * 0.008
    lh_vol_ml = float(mask_lh.sum()) * 0.008
    rh_vol_ml = float(mask_rh.sum()) * 0.008
    lh_frac = (lh_vol_ml / full_vol_ml) if full_vol_ml > 0 else 0.0

    # Centroid (prefer LH mask; fallback to full mask)
    cmask = mask_lh > 0 if mask_lh.any() else (mask_full > 0)
    if cmask.any():
        cx = float(tpl["x_mm"][cmask].mean())
        cy = float(tpl["y_mm"][cmask].mean())
        cz = float(tpl["z_mm"][cmask].mean())
    else:
        cx = cy = cz = np.nan

    if lh_vol_ml >= 1.0 and rh_vol_ml < 1.0:
        qc_tier = "Pass_Unilateral_LH"
    elif lh_vol_ml >= 1.0 and rh_vol_ml >= 1.0:
        qc_tier = "Pass_Bilateral_Flag"
    else:
        qc_tier = "Flag_Small_or_Fogging"

    dt_total = time.time() - t0

    # Free memory explicitly
    del t1_nat_ants, reg_aff, t1_mni1_ants, mask_mni1_ants, mask_nat_ants, reg_syn, mask_syn_ants
    gc.collect()

    return {
        "Native_Vol_mL": round(native_vol_ml, 2),
        "Full_Vol_MNI2mm_mL": round(full_vol_ml, 2),
        "LH_Vol_MNI2mm_mL": round(lh_vol_ml, 2),
        "RH_Vol_MNI2mm_mL": round(rh_vol_ml, 2),
        "LH_Fraction": round(lh_frac, 4),
        "Centroid_X": round(cx, 1) if np.isfinite(cx) else np.nan,
        "Centroid_Y": round(cy, 1) if np.isfinite(cy) else np.nan,
        "Centroid_Z": round(cz, 1) if np.isfinite(cz) else np.nan,
        "QC_Tier": qc_tier,
        "Affine1mm_Sec": round(dt_aff, 1),
        "DL_Infer_Sec": round(dt_dl, 1),
        "CFM_SyN2mm_Sec": round(dt_syn, 1),
        "Total_Sec": round(dt_total, 1),
    }


def select_canonical_post_t1(subject_key: str) -> Path | None:
    sess_dir = T1_POST_SRC_ROOT / f"{subject_key}_post"
    if not sess_dir.is_dir():
        return None
    niis = sorted(
        p for p in sess_dir.iterdir()
        if p.is_file() and (p.name.endswith(".nii") or p.name.endswith(".nii.gz"))
    )
    if not niis:
        return None
    clean = [p for p in niis if "(" not in p.name and ")" not in p.name]
    return clean[0] if clean else niis[0]


# ---------------------------------------------------------------------------
# PDF QC Report Generators (6 standard axial slices: z = -10..+40 mm)
# ---------------------------------------------------------------------------
def _to_neuro_axial(vol_3d: np.ndarray, iz: int, affine: np.ndarray) -> np.ndarray:
    """Return 2D axial slice in neurological orientation (Left on left, Anterior up)."""
    sl = vol_3d[:, :, iz]
    # On FSL 2mm grid affine[0,0] == -2.0 (x decreases with index i, so i=0 is Right +90, i=90 is Left -90)
    if affine[0, 0] < 0:
        sl = sl[::-1, :]
    return sl.T


def _norm_display(vol: np.ndarray, bm: np.ndarray) -> np.ndarray:
    vals = vol[bm]
    lo, hi = np.percentile(vals, [1.0, 99.2])
    return np.clip((vol - lo) / max(hi - lo, 1e-5), 0.0, 1.0)


def _z_idx(z_mm: float, affine: np.ndarray, max_i: int) -> int:
    return max(0, min(max_i, int(round((z_mm - affine[2, 3]) / affine[2, 2]))))


def build_batch79_pdf(df_sum: pd.DataFrame, tpl: dict, out_pdf: Path) -> None:
    print(f"\nBuilding 79-page QC PDF report -> {out_pdf} ...")
    aff = tpl["mni2_affine"]
    bm = tpl["mni2_bm"]

    tier_colors = {
        "Pass_Unilateral_LH": "#1B5E20",
        "Pass_Bilateral_Flag": "#B45309",
        "Flag_Small_or_Fogging": "#B91C1C",
    }

    with PdfPages(str(out_pdf)) as pdf:
        for _, rec in df_sum.sort_values("Order").iterrows():
            order_str = f"{int(rec['Order']):02d}"
            sk = str(rec["subject_key"])
            stem = f"{order_str}_{sk}"
            t1_p = DIR_SYN_T1 / f"{stem}_T1_MNI2mm_SyN.nii.gz"
            mk_full_p = DIR_SYN_MASK / f"{stem}_mask_MNI2mm_full.nii.gz"
            mk_lh_p = DIR_SYN_MASK / f"{stem}_mask_MNI2mm_LH.nii.gz"
            if not (t1_p.exists() and mk_full_p.exists()):
                continue

            t1_disp = _norm_display(nib.load(str(t1_p)).get_fdata(), bm)
            mk_full = nib.load(str(mk_full_p)).get_fdata() > 0.5
            mk_lh = nib.load(str(mk_lh_p)).get_fdata() > 0.5
            mk_rh = mk_full & (~mk_lh)

            fig, axes = plt.subplots(2, 6, figsize=(13.5, 5.2), dpi=150, facecolor="white")
            for c_i, z_mm in enumerate(Z_SLICES_MM):
                iz = _z_idx(z_mm, aff, t1_disp.shape[2] - 1)
                img2d = _to_neuro_axial(t1_disp, iz, aff)
                lh2d = _to_neuro_axial(mk_lh.astype(np.float32), iz, aff) > 0.5
                rh2d = _to_neuro_axial(mk_rh.astype(np.float32), iz, aff) > 0.5

                ax0 = axes[0, c_i]
                ax0.imshow(img2d, cmap="gray", origin="lower", aspect="equal", vmin=0, vmax=1)
                ax0.set_title(f"z = {z_mm:+d} mm", fontsize=8.8, fontweight="bold", color="#222222", pad=3)
                if c_i == 0:
                    ax0.text(0.03, 0.94, "L", transform=ax0.transAxes, color="#FFD700", fontsize=8.5, fontweight="bold", va="top")
                    ax0.text(0.97, 0.94, "R", transform=ax0.transAxes, color="#FFD700", fontsize=8.5, fontweight="bold", va="top", ha="right")
                ax0.axis("off")

                ax1 = axes[1, c_i]
                ax1.imshow(img2d, cmap="gray", origin="lower", aspect="equal", vmin=0, vmax=1)
                if lh2d.any():
                    ov = np.zeros((*lh2d.shape, 4), dtype=np.float32)
                    ov[lh2d] = [0.92, 0.14, 0.14, 0.42]
                    ax1.imshow(ov, origin="lower", aspect="equal")
                    ax1.contour(lh2d.astype(float), levels=[0.5], colors=["#FF2424"], linewidths=1.0, origin="lower")
                if rh2d.any():
                    ov_r = np.zeros((*rh2d.shape, 4), dtype=np.float32)
                    ov_r[rh2d] = [0.10, 0.72, 0.90, 0.38]
                    ax1.imshow(ov_r, origin="lower", aspect="equal")
                    ax1.contour(rh2d.astype(float), levels=[0.5], colors=["#00D4FF"], linewidths=0.9, origin="lower")
                ax1.axis("off")

            tier = str(rec["QC_Tier"])
            post_txt = ""
            if pd.notna(rec.get("Post_LH_Vol_mL", np.nan)):
                post_txt = f"  |  Post_LH: {rec['Post_LH_Vol_mL']:.2f} mL"
            title = (
                f"[{order_str}] {sk}  |  {tier}  |  {rec['Stroke_Type']} ({int(rec['Days_Post_Stroke'])} )  |  "
                f"{rec['WAB_Subtype']} (AQ={rec['AQ_pre']:.1f})\n"
                f" : {rec['Damaged_Lobes_Hint']}  |  LH: {rec['LH_Vol_MNI2mm_mL']:.2f} mL ( )  |  "
                f"RH: {rec['RH_Vol_MNI2mm_mL']:.2f} mL ( )  |  Native: {rec['Native_Vol_mL']:.2f} mL{post_txt}"
            )
            fig.suptitle(title, fontsize=9.8, fontweight="bold", color=tier_colors.get(tier, "#111111"), y=0.98)
            plt.subplots_adjust(left=0.015, right=0.985, top=0.84, bottom=0.02, wspace=0.04, hspace=0.05)
            pdf.savefig(fig, dpi=150)
            plt.close(fig)

    print(f"  [SAVED] {out_pdf}")


def build_rescue_pdf(df_rescue: pd.DataFrame, tpl: dict, out_pdf: Path) -> None:
    if df_rescue.empty:
        return
    print(f"\nBuilding Post Fogging Rescue Comparison PDF ({len(df_rescue)} cases) -> {out_pdf} ...")
    aff = tpl["mni2_affine"]
    bm = tpl["mni2_bm"]

    with PdfPages(str(out_pdf)) as pdf:
        for _, rec in df_rescue.sort_values("Order").iterrows():
            order_str = f"{int(rec['Order']):02d}"
            sk = str(rec["subject_key"])
            stem = f"{order_str}_{sk}"

            pre_t1_p = DIR_SYN_T1 / f"{stem}_T1_MNI2mm_SyN.nii.gz"
            pre_mk_p = DIR_SYN_MASK / f"{stem}_mask_MNI2mm_LH.nii.gz"
            post_t1 = _norm_display(nib.load(str(DIR_RESCUE / f"{stem}_post_T1_MNI2mm_SyN.nii.gz")).get_fdata(), bm)
            post_mk = nib.load(str(DIR_RESCUE / f"{stem}_post_mask_MNI2mm_LH.nii.gz")).get_fdata() > 0.5
            if pre_t1_p.exists() and pre_mk_p.exists():
                pre_t1 = _norm_display(nib.load(str(pre_t1_p)).get_fdata(), bm)
                pre_mk = nib.load(str(pre_mk_p)).get_fdata() > 0.5
            else:
                pre_t1 = np.zeros_like(post_t1)
                pre_mk = np.zeros_like(post_mk)

            fig, axes = plt.subplots(4, 6, figsize=(13.5, 9.2), dpi=150, facecolor="white")
            row_specs = [
                (pre_t1, None, "PRE Raw"),
                (pre_t1, pre_mk, "PRE LH Mask"),
                (post_t1, None, "POST Raw"),
                (post_t1, post_mk, "POST LH Mask"),
            ]
            for r_i, (vol, mk, rlbl) in enumerate(row_specs):
                for c_i, z_mm in enumerate(Z_SLICES_MM):
                    iz = _z_idx(z_mm, aff, vol.shape[2] - 1)
                    img2d = _to_neuro_axial(vol, iz, aff)
                    ax = axes[r_i, c_i]
                    ax.imshow(img2d, cmap="gray", origin="lower", aspect="equal", vmin=0, vmax=1)
                    if mk is not None:
                        mk2d = _to_neuro_axial(mk.astype(np.float32), iz, aff) > 0.5
                        if mk2d.any():
                            ov = np.zeros((*mk2d.shape, 4), dtype=np.float32)
                            ov[mk2d] = [0.92, 0.14, 0.14, 0.42]
                            ax.imshow(ov, origin="lower", aspect="equal")
                            ax.contour(mk2d.astype(float), levels=[0.5], colors=["#FF2424"], linewidths=1.0, origin="lower")
                    if r_i == 0:
                        ax.set_title(f"z = {z_mm:+d} mm", fontsize=8.8, fontweight="bold", pad=3)
                    if c_i == 0:
                        ax.text(0.03, 0.94, rlbl, transform=ax.transAxes, color="#FFD700", fontsize=8.0, fontweight="bold", va="top")
                    ax.axis("off")

            rescued_tag = "RESCUED ( )" if rec["Fogging_Rescued"] else "Persistently Small / Subtle"
            title = (
                f"[{order_str}] {sk}  |  {rescued_tag}  |  {rec['Stroke_Type']} (  {int(rec['Days_Post_Stroke'])} )\n"
                f" : {rec['Damaged_Lobes_Hint']}  |  Pre LH: {rec['Pre_LH_Vol_mL']:.2f} mL  →  "
                f"Post LH: {rec['Post_LH_Vol_mL']:.2f} mL (Δ = {rec['Post_Delta_LH_mL']:+.2f} mL)"
            )
            fig.suptitle(title, fontsize=10.0, fontweight="bold", color="#111111", y=0.985)
            plt.subplots_adjust(left=0.015, right=0.985, top=0.91, bottom=0.015, wspace=0.035, hspace=0.05)
            pdf.savefig(fig, dpi=150)
            plt.close(fig)

    print(f"  [SAVED] {out_pdf}")


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------
def main() -> None:
    t_all = time.time()
    for d in [OUT_ROOT, DIR_MNI1_IN, DIR_MNI1_MASK, DIR_NATIVE_MASK, DIR_SYN_MASK, DIR_SYN_T1, DIR_RESCUE]:
        d.mkdir(parents=True, exist_ok=True)

    print("=" * 84)
    print("BATCH 79 CHINESE EXTERNAL COHORT — 3D nnU-Net v2 + CFM-SyN (ARC MNI152 2mm) PIPELINE")
    print("=" * 84)

    use_fold, ckpt_path = prepare_model_fold()
    tpl = prepare_templates()
    print(f"  Model fold                : fold_{use_fold} ({ckpt_path.name})")
    print(f"  ARC-aligned MNI2mm grid   : shape={tpl['mni2_ants'].shape}, origin={tpl['mni2_affine'][:3,3].tolist()}")

    t_init = time.time()
    predictor = nnUNetPredictor(
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=False,
        perform_everything_on_device=False,
        device=torch.device("cpu"),
        verbose=False,
        verbose_preprocessing=False,
        allow_tqdm=False,
    )
    predictor.initialize_from_trained_model_folder(
        str(MODEL_DIR),
        use_folds=(use_fold,),
        checkpoint_name="checkpoint_final.pth",
    )
    print(f"  nnUNetPredictor ready     : {time.time() - t_init:.1f}s (CPU, 12 threads, TTA=OFF)")

    df_clin = pd.read_csv(CLINICAL_CSV).sort_values("Order").reset_index(drop=True)
    assert len(df_clin) == 79, f"Expected 79 subjects, got {len(df_clin)}"

    # Load existing summary for resume support
    done_records: dict[str, dict] = {}
    if SUMMARY_CSV.exists():
        prev_df = pd.read_csv(SUMMARY_CSV)
        for _, r in prev_df.iterrows():
            done_records[str(r["subject_key"])] = r.to_dict()
        print(f"  Resume state detected     : {len(done_records)} records in {SUMMARY_CSV.name}")

    n_processed = 0
    n_skipped = 0

    for idx, row in df_clin.iterrows():
        order = int(row["Order"])
        order_str = f"{order:02d}"
        sk = str(row["subject_key"])
        stem = f"{order_str}_{sk}"
        t1_path = T1_PRE_DIR / str(row["T1_File"])

        out_mni1_in = DIR_MNI1_IN / f"{stem}_0000.nii.gz"
        out_mni1_mask = DIR_MNI1_MASK / f"{stem}_mask_MNI1mm_affine.nii.gz"
        out_nat_mask = DIR_NATIVE_MASK / f"{stem}_mask_native.nii.gz"
        out_syn_full = DIR_SYN_MASK / f"{stem}_mask_MNI2mm_full.nii.gz"
        out_syn_lh = DIR_SYN_MASK / f"{stem}_mask_MNI2mm_LH.nii.gz"
        out_syn_t1 = DIR_SYN_T1 / f"{stem}_T1_MNI2mm_SyN.nii.gz"

        # Resume check (also allow already-flagged Corrupt_Pre_T1)
        if sk in done_records:
            prev_tier = str(done_records[sk].get("QC_Tier", ""))
            if prev_tier == "Corrupt_Pre_T1" or (
                out_syn_full.exists() and out_syn_lh.exists() and out_syn_t1.exists()
            ):
                n_skipped += 1
                if (idx + 1) % 10 == 0 or (idx + 1) == len(df_clin):
                    print(f"  [PROGRESS {idx+1:02d}/79] (skipped={n_skipped}, newly_run={n_processed})")
                continue

        # Guard against corrupted/header-only source NIfTI files (e.g., 10_Sub_017_cn 352-byte file)
        if (not t1_path.exists()) or t1_path.stat().st_size < 10_000:
            print(f"  [{order_str}/79] {sk:<10s} | [CORRUPT SOURCE T1: {t1_path.stat().st_size if t1_path.exists() else 0} bytes] -> Marked Corrupt_Pre_T1 (queued for _post rescue)")
            metrics = {
                "Native_Vol_mL": np.nan,
                "Full_Vol_MNI2mm_mL": np.nan,
                "LH_Vol_MNI2mm_mL": np.nan,
                "RH_Vol_MNI2mm_mL": np.nan,
                "LH_Fraction": np.nan,
                "Centroid_X": np.nan,
                "Centroid_Y": np.nan,
                "Centroid_Z": np.nan,
                "QC_Tier": "Corrupt_Pre_T1",
                "Affine1mm_Sec": 0.0,
                "DL_Infer_Sec": 0.0,
                "CFM_SyN2mm_Sec": 0.0,
                "Total_Sec": 0.0,
            }
        else:
            metrics = run_two_stage_case(
                t1_path=t1_path,
                stem=stem,
                predictor=predictor,
                tpl=tpl,
                out_mni1_in=out_mni1_in,
                out_mni1_mask=out_mni1_mask,
                out_nat_mask=out_nat_mask,
                out_syn_full=out_syn_full,
                out_syn_lh=out_syn_lh,
                out_syn_t1=out_syn_t1,
            )
        n_processed += 1

        rec = {
            "Order": order,
            "subject_key": sk,
            "T1_File": str(row["T1_File"]),
            "Stroke_Type": str(row["Stroke_Type"]),
            "Days_Post_Stroke": int(row["Days_Post_Stroke"]),
            "WAB_Subtype": str(row["WAB_Subtype"]),
            "AQ_pre": float(row["AQ_pre"]),
            "Damaged_Lobes_Hint": str(row["Damaged_Lobes_Hint"]),
            "Model_Fold": f"fold_{use_fold}",
            **metrics,
            "Post_LH_Vol_mL": np.nan,
            "Fogging_Rescued": False,
        }
        done_records[sk] = rec

        # Save CSV immediately after every subject
        df_live = pd.DataFrame(done_records.values()).sort_values("Order").reset_index(drop=True)
        df_live.to_csv(SUMMARY_CSV, index=False, encoding="utf-8-sig")

        print(
            f"  [{order_str}/79] {sk:<10s} | {rec['Stroke_Type']:<6s} | "
            f"LH={rec['LH_Vol_MNI2mm_mL']:6.2f} mL | RH={rec['RH_Vol_MNI2mm_mL']:5.2f} mL | "
            f"Tier={rec['QC_Tier']:<21s} | {rec['Total_Sec']:5.1f}s "
            f"(Aff={rec['Affine1mm_Sec']:.0f} DL={rec['DL_Infer_Sec']:.0f} SyN={rec['CFM_SyN2mm_Sec']:.0f})"
        )

        if (idx + 1) % 10 == 0 or (idx + 1) == len(df_clin):
            tiers = df_live["QC_Tier"].value_counts().to_dict()
            elapsed_m = (time.time() - t_all) / 60.0
            print(
                f"  >>> [MILESTONE {idx+1:02d}/79] Elapsed={elapsed_m:.1f} min | "
                f"Tiers={tiers} | Mean_LH={df_live['LH_Vol_MNI2mm_mL'].mean():.2f} mL"
            )

    # -----------------------------------------------------------------------
    # Stage 3: Post-Treatment Fogging Rescue (for Pre LH_Vol < 2.0 mL or Corrupt_Pre_T1)
    # -----------------------------------------------------------------------
    df_sum = pd.DataFrame(done_records.values()).sort_values("Order").reset_index(drop=True)
    rescue_candidates = df_sum[
        (df_sum["LH_Vol_MNI2mm_mL"].isna()) | (df_sum["LH_Vol_MNI2mm_mL"] < 2.0)
    ].copy()
    print("\n" + "=" * 84)
    print(f"[STAGE 3] Post-Treatment Fogging Rescue Check (Pre LH < 2.0 mL: n = {len(rescue_candidates)})")
    print("=" * 84)

    rescue_done: dict[str, dict] = {}
    if RESCUE_CSV.exists():
        for _, r in pd.read_csv(RESCUE_CSV).iterrows():
            rescue_done[str(r["subject_key"])] = r.to_dict()

    for _, rec in rescue_candidates.iterrows():
        order = int(rec["Order"])
        order_str = f"{order:02d}"
        sk = str(rec["subject_key"])
        stem = f"{order_str}_{sk}"

        out_mni1_in = DIR_MNI1_IN / f"{stem}_post_0000.nii.gz"
        out_mni1_mask = DIR_RESCUE / f"{stem}_post_mask_MNI1mm_affine.nii.gz"
        out_nat_mask = DIR_RESCUE / f"{stem}_post_mask_native.nii.gz"
        out_syn_full = DIR_RESCUE / f"{stem}_post_mask_MNI2mm_full.nii.gz"
        out_syn_lh = DIR_RESCUE / f"{stem}_post_mask_MNI2mm_LH.nii.gz"
        out_syn_t1 = DIR_RESCUE / f"{stem}_post_T1_MNI2mm_SyN.nii.gz"

        if sk in rescue_done and out_syn_lh.exists() and out_syn_t1.exists():
            continue

        post_t1 = select_canonical_post_t1(sk)
        if post_t1 is None:
            print(f"  [WARN] Missing _post T1 for {sk}")
            continue
        if post_t1.stat().st_size < 10_000:
            print(f"  [WARN] Corrupt _post T1 for {sk} ({post_t1.stat().st_size} bytes), skipping.")
            continue

        # Copy Chinese-path _post T1 to pure ASCII staging path so ITK/ANTsPy reads cleanly on Windows
        ascii_post_t1 = DIR_MNI1_IN / f"{stem}_post_src{''.join(post_t1.suffixes)}"
        shutil.copy2(post_t1, ascii_post_t1)

        m_post = run_two_stage_case(
            t1_path=ascii_post_t1,
            stem=f"{stem}_post",
            predictor=predictor,
            tpl=tpl,
            out_mni1_in=out_mni1_in,
            out_mni1_mask=out_mni1_mask,
            out_nat_mask=out_nat_mask,
            out_syn_full=out_syn_full,
            out_syn_lh=out_syn_lh,
            out_syn_t1=out_syn_t1,
        )
        ascii_post_t1.unlink(missing_ok=True)
        pre_lh = float(rec["LH_Vol_MNI2mm_mL"]) if pd.notna(rec["LH_Vol_MNI2mm_mL"]) else 0.0
        post_lh = float(m_post["LH_Vol_MNI2mm_mL"])
        delta_lh = round(post_lh - pre_lh, 2)
        rescued = bool(post_lh >= 1.0 and post_lh > pre_lh + 0.5)

        r_rec = {
            "Order": order,
            "subject_key": sk,
            "Stroke_Type": rec["Stroke_Type"],
            "Days_Post_Stroke": int(rec["Days_Post_Stroke"]),
            "WAB_Subtype": rec["WAB_Subtype"],
            "Damaged_Lobes_Hint": rec["Damaged_Lobes_Hint"],
            "Pre_QC_Tier": rec["QC_Tier"],
            "Pre_LH_Vol_mL": pre_lh,
            "Post_Full_Vol_mL": m_post["Full_Vol_MNI2mm_mL"],
            "Post_LH_Vol_mL": post_lh,
            "Post_RH_Vol_mL": m_post["RH_Vol_MNI2mm_mL"],
            "Post_Delta_LH_mL": delta_lh,
            "Fogging_Rescued": rescued,
            "Post_Total_Sec": m_post["Total_Sec"],
        }
        rescue_done[sk] = r_rec
        pd.DataFrame(rescue_done.values()).sort_values("Order").to_csv(
            RESCUE_CSV, index=False, encoding="utf-8-sig"
        )
        print(
            f"  [RESCUE {order_str}] {sk:<10s} | Pre_LH={pre_lh:5.2f} -> Post_LH={post_lh:5.2f} mL "
            f"(Δ={delta_lh:+5.2f}) | Rescued={rescued} | {m_post['Total_Sec']:.1f}s"
        )

    # Merge rescue columns back into main summary CSV
    df_rescue = (
        pd.DataFrame(rescue_done.values()).sort_values("Order").reset_index(drop=True)
        if rescue_done
        else pd.DataFrame()
    )
    if not df_rescue.empty:
        post_lh_map = dict(zip(df_rescue["subject_key"], df_rescue["Post_LH_Vol_mL"]))
        rescued_map = dict(zip(df_rescue["subject_key"], df_rescue["Fogging_Rescued"]))
        df_sum["Post_LH_Vol_mL"] = df_sum["subject_key"].map(post_lh_map)
        df_sum["Fogging_Rescued"] = df_sum["subject_key"].map(rescued_map).fillna(False)
        df_sum.to_csv(SUMMARY_CSV, index=False, encoding="utf-8-sig")

    # -----------------------------------------------------------------------
    # Stage 4: Generate Multi-Page PDF QC Reports
    # -----------------------------------------------------------------------
    build_batch79_pdf(df_sum, tpl, QC_PDF)
    if not df_rescue.empty:
        build_rescue_pdf(df_rescue, tpl, RESCUE_PDF)

    # Final Summary
    total_min = (time.time() - t_all) / 60.0
    print("\n" + "=" * 84)
    print(f"[ALL COMPLETE] 79-Patient Batch DL + CFM-SyN Pipeline finished in {total_min:.1f} min")
    print(f"  QC_Tier distribution : {df_sum['QC_Tier'].value_counts().to_dict()}")
    print(
        f"  LH Volume (mL)       : mean={df_sum['LH_Vol_MNI2mm_mL'].mean():.2f}, "
        f"median={df_sum['LH_Vol_MNI2mm_mL'].median():.2f}, "
        f"IQR=[{df_sum['LH_Vol_MNI2mm_mL'].quantile(0.25):.2f}, {df_sum['LH_Vol_MNI2mm_mL'].quantile(0.75):.2f}], "
        f"max={df_sum['LH_Vol_MNI2mm_mL'].max():.2f}"
    )
    print(
        f"  RH Volume (mL)       : mean={df_sum['RH_Vol_MNI2mm_mL'].mean():.2f}, "
        f"median={df_sum['RH_Vol_MNI2mm_mL'].median():.2f}, "
        f"n(>=1.0 mL)={int((df_sum['RH_Vol_MNI2mm_mL'] >= 1.0).sum())}"
    )
    if not df_rescue.empty:
        n_res = int(df_rescue["Fogging_Rescued"].sum())
        print(f"  Post Fogging Rescue  : {n_res} / {len(df_rescue)} rescued (Post_LH >= 1.0 mL & Δ > +0.5 mL)")
    print(f"  Summary CSV          : {SUMMARY_CSV}")
    print(f"  Batch79 QC PDF       : {QC_PDF}")
    if not df_rescue.empty:
        print(f"  Rescue Comp PDF      : {RESCUE_PDF}")
    print("=" * 84)


if __name__ == "__main__":
    main()
