import os
import time
import argparse
import warnings
import numpy as np
import pandas as pd
import nibabel as nib
import SimpleITK as sitk

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from nilearn import plotting

warnings.filterwarnings("ignore")

sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(8)

BASE_DIR = os.environ.get("PSA_PROJECT_DIR", ".")
MANIFEST_CSV = os.path.join(BASE_DIR, "outputs", "arc_manifest.csv")
TPL_T2_PATH = os.path.join(BASE_DIR, "ref_data", "template", "tpl-MNI152NLin2009cAsym_res-02_T2w.nii.gz")
TPL_MASK_PATH = os.path.join(BASE_DIR, "ref_data", "template", "tpl-MNI152NLin2009cAsym_res-02_desc-brain_mask.nii.gz")
SCHAEFER_2MM_PATH = os.path.join(
    BASE_DIR, "ref_data", "atlas", "schaefer_2018",
    "Schaefer2018_200Parcels_7Networks_order_FSLMNI152_2mm.nii.gz"
)

OUT_LESION_DIR = os.path.join(BASE_DIR, "outputs", "mni_lesions_schaefer2mm")
OUT_WARPED_T2_DIR = os.path.join(BASE_DIR, "outputs", "mni_t2w_qc")
OUT_QC_PNG_DIR = os.path.join(BASE_DIR, "outputs", "reg_qc_png")
LOG_CSV = os.path.join(BASE_DIR, "outputs", "registration_log.csv")


def read_3d(path, pixel_type=sitk.sitkFloat32):
    img = sitk.ReadImage(path, pixel_type)
    if img.GetDimension() == 4:
        size = list(img.GetSize())
        size[3] = 0
        img = sitk.Extract(img, size, [0, 0, 0, 0])
    return img


def register_t2_with_lesion_mask(fixed_t2, fixed_mask_dil, moving_t2, moving_mask):
    """3-stage multi-resolution Rigid -> Affine -> BSpline registration with lesion masking."""
    # Stage 1: Rigid (Euler3D)
    init_rigid = sitk.CenteredTransformInitializer(
        fixed_t2, moving_t2, sitk.Euler3DTransform(),
        sitk.CenteredTransformInitializerFilter.MOMENTS
    )
    r1 = sitk.ImageRegistrationMethod()
    r1.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    r1.SetMetricSamplingStrategy(r1.RANDOM)
    r1.SetMetricSamplingPercentage(0.15, seed=42)
    r1.SetMetricFixedMask(fixed_mask_dil)
    r1.SetMetricMovingMask(moving_mask)
    r1.SetInterpolator(sitk.sitkLinear)
    r1.SetOptimizerAsGradientDescent(
        learningRate=1.0, numberOfIterations=150,
        convergenceMinimumValue=1e-6, convergenceWindowSize=10
    )
    r1.SetOptimizerScalesFromPhysicalShift()
    r1.SetShrinkFactorsPerLevel([4, 2, 1])
    r1.SetSmoothingSigmasPerLevel([2, 1, 0])
    r1.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    r1.SetInitialTransform(init_rigid, inPlace=True)
    r1.Execute(fixed_t2, moving_t2)

    # Stage 2: Affine (promoted from Rigid)
    affine_tx = sitk.AffineTransform(3)
    affine_tx.SetCenter(init_rigid.GetCenter())
    affine_tx.SetMatrix(init_rigid.GetMatrix())
    affine_tx.SetTranslation(init_rigid.GetTranslation())

    r2 = sitk.ImageRegistrationMethod()
    r2.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    r2.SetMetricSamplingStrategy(r2.RANDOM)
    r2.SetMetricSamplingPercentage(0.20, seed=42)
    r2.SetMetricFixedMask(fixed_mask_dil)
    r2.SetMetricMovingMask(moving_mask)
    r2.SetInterpolator(sitk.sitkLinear)
    r2.SetOptimizerAsGradientDescent(
        learningRate=0.5, numberOfIterations=150,
        convergenceMinimumValue=1e-6, convergenceWindowSize=10
    )
    r2.SetOptimizerScalesFromPhysicalShift()
    r2.SetShrinkFactorsPerLevel([4, 2, 1])
    r2.SetSmoothingSigmasPerLevel([2, 1, 0])
    r2.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    r2.SetInitialTransform(affine_tx, inPlace=True)
    r2.Execute(fixed_t2, moving_t2)

    # Stage 3: Nonlinear BSpline (with Affine as MovingInitialTransform)
    bspline_tx = sitk.BSplineTransformInitializer(fixed_t2, [6, 7, 6])
    r3 = sitk.ImageRegistrationMethod()
    r3.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    r3.SetMetricSamplingStrategy(r3.RANDOM)
    r3.SetMetricSamplingPercentage(0.20, seed=42)
    r3.SetMetricFixedMask(fixed_mask_dil)
    r3.SetMetricMovingMask(moving_mask)
    r3.SetInterpolator(sitk.sitkLinear)
    r3.SetMovingInitialTransform(affine_tx)
    r3.SetInitialTransform(bspline_tx, inPlace=True)
    r3.SetOptimizerAsLBFGSB(
        gradientConvergenceTolerance=1e-5,
        numberOfIterations=45,
        maximumNumberOfCorrections=5,
        maximumNumberOfFunctionEvaluations=200,
        costFunctionConvergenceFactor=1e7
    )
    r3.SetShrinkFactorsPerLevel([2, 1])
    r3.SetSmoothingSigmasPerLevel([2, 1])
    r3.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    out_bspline = r3.Execute(fixed_t2, moving_t2)

    # Composite order in ITK/SimpleITK: T0(T1(x)) = affine_tx(bspline_tx(x))
    final_tx = sitk.CompositeTransform([affine_tx, out_bspline])
    return final_tx


def compute_volume_and_lh_frac(nii_path):
    img = nib.load(nii_path)
    data = np.asanyarray(img.dataobj) > 0.5
    n_vox = int(np.sum(data))
    vox_vol_ml = float(np.prod(img.header.get_zooms()[:3])) / 1000.0
    vol_ml = n_vox * vox_vol_ml
    if n_vox == 0:
        return 0.0, np.nan
    ijk = np.argwhere(data)
    xyz = nib.affines.apply_affine(img.affine, ijk)
    lh_frac = float(np.mean(xyz[:, 0] < 0))
    return vol_ml, lh_frac


def save_qc_figure(sub_id, warped_t2_path, warped_lesion_path, out_png):
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.5), facecolor="black")
    disp1 = plotting.plot_anat(
        warped_t2_path, axes=axes[0], display_mode="z",
        cut_coords=[-10, 0, 10, 20, 35], title=f"{sub_id} | Warped T2w + MNI Brain Contour",
        annotate=False, draw_cross=False
    )
    disp1.add_contours(TPL_MASK_PATH, levels=[0.5], colors="lime", linewidths=0.8)

    plotting.plot_roi(
        warped_lesion_path, bg_img=TPL_T2_PATH, axes=axes[1], display_mode="z",
        cut_coords=[-10, 0, 10, 20, 35], title=f"{sub_id} | MNI Lesion Mask (Red) on MNI T2w",
        alpha=0.75, cmap="autumn", annotate=False, draw_cross=False
    )
    fig.savefig(out_png, dpi=120, bbox_inches="tight", facecolor="black")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="Run only N pending subjects (0 = run all)")
    parser.add_argument("--save-qc-every", type=int, default=10, help="Save QC PNG every N subjects")
    args = parser.parse_args()

    os.makedirs(OUT_LESION_DIR, exist_ok=True)
    os.makedirs(OUT_WARPED_T2_DIR, exist_ok=True)
    os.makedirs(OUT_QC_PNG_DIR, exist_ok=True)

    df = pd.read_csv(MANIFEST_CSV)
    valid = df[df["mask_path"].notna() & df["t2w_path"].notna() & df["wab_aq"].notna()].copy()
    valid = valid.reset_index(drop=True)
    print(f"Total eligible ARC subjects: {len(valid)}", flush=True)

    fixed_t2 = read_3d(TPL_T2_PATH, sitk.sitkFloat32)
    fixed_brain = read_3d(TPL_MASK_PATH, sitk.sitkUInt8)
    fixed_mask_dil = sitk.BinaryDilate(fixed_brain > 0, [6, 6, 6])
    schaefer_2mm = read_3d(SCHAEFER_2MM_PATH, sitk.sitkInt16)
    print(f"[OK] SimpleITK {sitk.__version__} loaded MNI T2w {fixed_t2.GetSize()} and Schaefer 2mm {schaefer_2mm.GetSize()}", flush=True)

    if os.path.exists(LOG_CSV):
        log_df = pd.read_csv(LOG_CSV)
        done_map = {row["participant_id"]: row.to_dict() for _, row in log_df.iterrows()}
    else:
        done_map = {}

    processed_now = 0
    total_start = time.time()

    for idx, row in valid.iterrows():
        sub_id = row["participant_id"]
        out_lesion = os.path.join(OUT_LESION_DIR, f"{sub_id}_space-Schaefer2mm_lesion.nii.gz")
        out_t2_qc = os.path.join(OUT_WARPED_T2_DIR, f"{sub_id}_space-MNI2mm_T2w.nii.gz")
        out_png = os.path.join(OUT_QC_PNG_DIR, f"{sub_id}_qc.png")

        if os.path.exists(out_lesion) and os.path.getsize(out_lesion) > 0 and sub_id in done_map:
            continue

        if args.limit > 0 and processed_now >= args.limit:
            break

        t0 = time.time()
        print(f"\n[{idx + 1}/{len(valid)}] Registering {sub_id} ...", flush=True)

        try:
            moving_t2 = read_3d(row["t2w_path"], sitk.sitkFloat32)
            lesion_raw = read_3d(row["mask_path"], sitk.sitkFloat32)

            # Align lesion mask strictly to moving T2w grid, dilate by 1 voxel, invert for CFM
            lesion_on_t2 = sitk.Resample(
                lesion_raw, moving_t2, sitk.Transform(),
                sitk.sitkNearestNeighbor, 0.0, sitk.sitkFloat32
            )
            lesion_bin = sitk.Cast(lesion_on_t2 > 0.5, sitk.sitkUInt8)
            lesion_dil = sitk.BinaryDilate(lesion_bin, [1, 1, 1])
            moving_mask = sitk.Cast(lesion_dil == 0, sitk.sitkUInt8)

            # Run 3-stage lesion-masked registration
            final_tx = register_t2_with_lesion_mask(fixed_t2, fixed_mask_dil, moving_t2, moving_mask)

            # Warp binary lesion directly onto Schaefer 200 2mm MNI grid
            warped_lesion = sitk.Resample(
                lesion_bin, schaefer_2mm, final_tx,
                sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8
            )
            sitk.WriteImage(warped_lesion, out_lesion)

            # Save QC figure for first few or every N subjects
            make_qc = (args.limit > 0) or (idx % args.save_qc_every == 0)
            if make_qc:
                warped_t2 = sitk.Resample(
                    moving_t2, fixed_t2, final_tx,
                    sitk.sitkLinear, 0.0, sitk.sitkFloat32
                )
                sitk.WriteImage(warped_t2, out_t2_qc)
                save_qc_figure(sub_id, out_t2_qc, out_lesion, out_png)

            native_ml, _ = compute_volume_and_lh_frac(row["mask_path"])
            mni_ml, lh_frac = compute_volume_and_lh_frac(out_lesion)
            elapsed = round(time.time() - t0, 1)

            done_map[sub_id] = {
                "participant_id": sub_id,
                "native_lesion_ml": round(native_ml, 2),
                "mni_lesion_ml": round(mni_ml, 2),
                "lh_fraction": round(lh_frac, 4) if not np.isnan(lh_frac) else np.nan,
                "elapsed_sec": elapsed,
                "status": "OK",
            }
            print(f"  [OK] {sub_id} | Native: {native_ml:.1f} mL -> MNI: {mni_ml:.1f} mL | LH frac: {lh_frac:.3f} | {elapsed}s", flush=True)

        except Exception as e:
            elapsed = round(time.time() - t0, 1)
            done_map[sub_id] = {
                "participant_id": sub_id,
                "native_lesion_ml": np.nan,
                "mni_lesion_ml": np.nan,
                "lh_fraction": np.nan,
                "elapsed_sec": elapsed,
                "status": f"ERROR: {e}",
            }
            print(f"  [ERROR] {sub_id}: {e}", flush=True)

        pd.DataFrame(list(done_map.values())).sort_values("participant_id").to_csv(LOG_CSV, index=False)
        processed_now += 1

    total_min = (time.time() - total_start) / 60.0
    print(f"\n================ Batch Finished ================", flush=True)
    print(f"Processed in this run: {processed_now} | Total completed in log: {len(done_map)}/{len(valid)} | Time: {total_min:.1f} min", flush=True)
    print(f"Log saved to: {LOG_CSV}", flush=True)
    print(f"QC PNGs folder: {OUT_QC_PNG_DIR}", flush=True)


if __name__ == "__main__":
    main()

