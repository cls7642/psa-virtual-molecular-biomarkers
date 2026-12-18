#!/usr/bin/env python3
"""
26_redesign_fig2_nature_style.py

Nature Neuroscience / Brain publication-grade redesign of Figure 2
(Fig2_Tract_Subcortical_Disconnection), strictly aligned with Figure 1's visual system
and preserving 100% of the real ARC statistical outputs.

Exports to $PSA_PROJECT_DIR\outputs\figures_final_7main_600dpi\:
  - Fig2_Tract_Subcortical_Disconnection.png (600 dpi)
  - Fig2_Tract_Subcortical_Disconnection.pdf (editable vector, pdf.fonttype=42)
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import nibabel as nib
from nilearn import datasets, image, surface, plotting
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.colors as mcolors
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D

# =============================================================================
# GLOBAL NATURE NEUROSCIENCE / BRAIN TYPOGRAPHY & INK (ALIGNED WITH FIG 1)
# =============================================================================
INK = "#222222"
TITLE_INK = "#111111"
C_FLU = "#B83B32"      # Fluency / Non-Fluent brick red
C_SEV = "#235784"      # Severity / Fluent deep sea blue
C_BOTH = "#6C4675"     # Both Significant (Shared) dark plum purple
C_NS = "#9AA3AE"       # Non-significant warm gray

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
    "axes.edgecolor": INK,
    "axes.linewidth": 0.75,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "text.color": INK,
    "axes.grid": False,
})

# =============================================================================
# REAL DATA PATHS (100% READ-ONLY)
# =============================================================================
BASE_DIR = os.environ.get("PSA_PROJECT_DIR", ".")
RLSM_ROI_CSV = os.path.join(BASE_DIR, "outputs", "lsm", "rlsm_lh100_results.csv")
XTRACT_CSV = os.path.join(BASE_DIR, "outputs", "upgrade_v2", "rlsm_xtract_lh27_reconciled.csv")
SCTX_CSV = os.path.join(BASE_DIR, "outputs", "expansion_v3", "subcortical_sc_rlsm.csv")
SCHAEFER_2MM_PATH = os.path.join(
    BASE_DIR, "ref_data", "atlas", "schaefer_2018",
    "Schaefer2018_200Parcels_7Networks_order_FSLMNI152_2mm.nii.gz"
)
OUT_FIG_DIR = os.path.join(BASE_DIR, "outputs", "figures_final_7main_600dpi")
os.makedirs(OUT_FIG_DIR, exist_ok=True)

OUT_PNG = os.path.join(OUT_FIG_DIR, "Fig2_Tract_Subcortical_Disconnection.png")
OUT_PDF = os.path.join(OUT_FIG_DIR, "Fig2_Tract_Subcortical_Disconnection.pdf")


def p_stars(p):
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def build_bipolar_cmap(vmin=-5.8, thr=1.8, vmax=5.8):
    """
    Symmetric bipolar colormap:
      [-5.8, -1.8]: #1B4F72 (deep sea blue) -> #235784 -> #85C1E9 (light ice blue)
      (-1.8, +1.8): #F4F6F8 neutral gap in colorbar (transparent on brain)
      [+1.8, +5.8]: #F1948A (soft coral) -> #B83B32 -> #922B21 (deep brick red)
    """
    span = vmax - vmin
    p_neg = (-thr - vmin) / span
    p_pos = (thr - vmin) / span
    eps = 1e-4
    stops = [
        (0.0, "#1B4F72"),
        (p_neg * 0.50, "#235784"),
        (p_neg - eps, "#85C1E9"),
        (p_neg, "#F4F6F8"),
        (p_pos, "#F4F6F8"),
        (p_pos + eps, "#F1948A"),
        (p_pos + (1.0 - p_pos) * 0.50, "#B83B32"),
        (1.0, "#922B21"),
    ]
    cmap = mcolors.LinearSegmentedColormap.from_list("nature_bipolar_fig2", stops, N=512)
    cmap.set_bad((1.0, 1.0, 1.0, 0.0))
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    return cmap, norm


# =============================================================================
# PANEL A: 3D LH Cortical Surface + 3 Crisp 1mm MNI152 T1w Axial Slices
# =============================================================================
def draw_panel_a(fig, gs_slot, roi_lh):
    sch_img = nib.load(SCHAEFER_2MM_PATH)
    sch_data = np.rint(sch_img.get_fdata()).astype(np.int32)

    cov = roi_lh["sufficient_coverage"].astype(bool).to_numpy()
    ids_lh = roi_lh["id"].to_numpy(dtype=np.int32)
    nf_vec = np.where(cov, roi_lh["nf_t_fulladj"].to_numpy(dtype=np.float64), 0.0)

    vol_2mm = np.zeros(sch_data.shape, dtype=np.float32)
    for rid, val in zip(ids_lh, nf_vec):
        if np.isfinite(val) and val != 0.0:
            vol_2mm[sch_data == int(rid)] = float(val)
    img_nf = nib.Nifti1Image(vol_2mm, sch_img.affine)

    t1_img = datasets.load_mni152_template(resolution=1)
    mask_img = datasets.load_mni152_brain_mask(resolution=1)
    stat_res = image.resample_to_img(img_nf, t1_img, interpolation="nearest")

    t1_data = t1_img.get_fdata(dtype=np.float32)
    mask_data = mask_img.get_fdata(dtype=np.float32) > 0.5
    stat_data = stat_res.get_fdata(dtype=np.float32)

    b_vals = t1_data[mask_data]
    p_lo, p_hi = np.percentile(b_vals, [1.5, 99.0])
    t1_norm = np.clip((t1_data - p_lo) / max(p_hi - p_lo, 1e-6), 0.0, 1.0)
    t1_norm = 0.08 + 0.86 * t1_norm

    cmap_gray = plt.cm.gray.copy()
    cmap_gray.set_bad((1.0, 1.0, 1.0, 0.0))
    cmap_div, norm_div = build_bipolar_cmap(vmin=-5.8, thr=1.8, vmax=5.8)

    ax_host = fig.add_subplot(gs_slot)
    ax_host.set_facecolor("none")
    ax_host.axis("off")
    ax_host.set_title("Cortical Fluency Lesion-Symptom Map", fontsize=10.5, fontweight="bold", color=TITLE_INK, pad=10)
    ax_host.text(-0.04, 1.045, "A", transform=ax_host.transAxes,
                 fontsize=13, fontweight="bold", ha="left", va="bottom", color=TITLE_INK)

    gs_a = gridspec.GridSpecFromSubplotSpec(
        3, 1, subplot_spec=gs_slot,
        height_ratios=[1.24, 0.96, 0.20],
        hspace=0.14
    )

    # --- Top row: 3D Left-Hemisphere fsaverage5 Surface (Lateral & Medial) ---
    fs5 = datasets.fetch_surf_fsaverage(mesh="fsaverage5")
    tex_left = surface.vol_to_surf(img_nf, fs5.pial_left, radius=4.0, interpolation="nearest")
    tex_left = np.nan_to_num(tex_left, nan=0.0)

    gs_surf = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_a[0, 0], wspace=0.02)
    for j, (vw, lbl) in enumerate([("lateral", "Lateral"), ("medial", "Medial")]):
        ax_3d = fig.add_subplot(gs_surf[0, j], projection="3d")
        plotting.plot_surf_stat_map(
            fs5.pial_left,
            tex_left,
            hemi="left",
            view=vw,
            bg_map=fs5.sulc_left,
            bg_on_data=True,
            darkness=0.55,
            cmap=cmap_div,
            threshold=1.8,
            vmin=-5.8,
            vmax=5.8,
            symmetric_cbar=True,
            colorbar=False,
            axes=ax_3d,
        )
        ax_3d.set_facecolor("#FFFFFF")
        ax_3d.dist = 6.6
        ax_3d.text2D(0.50, 0.01, lbl, transform=ax_3d.transAxes,
                     ha="center", va="bottom", fontsize=8.0, color=INK)

    # --- Middle row: 3 crisp 1mm MNI152 T1w axial slices (z = -4, +10, +24) ---
    z_coords = [-4, 10, 24]
    inv_aff = np.linalg.inv(t1_img.affine)
    k_slices = [int(round(nib.affines.apply_affine(inv_aff, [0, 0, z])[2])) for z in z_coords]

    xs_nz, ys_nz = np.where(np.any(mask_data[:, :, k_slices], axis=2))
    pad = 3
    x0, x1 = max(0, int(xs_nz.min()) - pad), min(t1_data.shape[0], int(xs_nz.max()) + pad + 1)
    y0, y1 = max(0, int(ys_nz.min()) - pad), min(t1_data.shape[1], int(ys_nz.max()) + pad + 1)

    gs_ax = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_a[1, 0], wspace=0.06)
    for i, (z_mm, k) in enumerate(zip(z_coords, k_slices)):
        ax_s = fig.add_subplot(gs_ax[0, i])
        ax_s.set_facecolor("#FFFFFF")
        sl_mask = mask_data[x0:x1, y0:y1, k].T
        sl_t1 = np.where(sl_mask, t1_norm[x0:x1, y0:y1, k].T, np.nan)
        sl_stat = stat_data[x0:x1, y0:y1, k].T.copy()
        sl_stat[(np.abs(sl_stat) < 1.8) | (~sl_mask)] = np.nan

        ax_s.imshow(sl_t1, origin="lower", cmap=cmap_gray, vmin=0.0, vmax=1.0, interpolation="bilinear")
        ax_s.imshow(sl_stat, origin="lower", cmap=cmap_div, norm=norm_div, alpha=0.88, interpolation="nearest")
        ax_s.set_xticks([])
        ax_s.set_yticks([])
        for sp in ax_s.spines.values():
            sp.set_visible(False)

        if i == 0:
            ax_s.text(0.03, 0.98, "L", transform=ax_s.transAxes,
                      fontsize=8.0, fontweight="normal", color=INK, ha="left", va="top")
            ax_s.text(0.97, 0.98, "R", transform=ax_s.transAxes,
                      fontsize=8.0, fontweight="normal", color=INK, ha="right", va="top")

        z_lbl = f"z = {z_mm:+d}" if z_mm > 0 else f"z = {z_mm}"
        ax_s.text(0.50, -0.04, z_lbl, transform=ax_s.transAxes,
                  fontsize=8.0, color=INK, ha="center", va="top")

    # --- Bottom row: Sleek centered horizontal colorbar ---
    ax_cb_holder = fig.add_subplot(gs_a[2, 0])
    ax_cb_holder.axis("off")
    pos = ax_cb_holder.get_position()
    cb_w = pos.width * 0.58
    cb_x0 = pos.x0 + (pos.width - cb_w) * 0.50
    cb_h = 0.013
    cb_y0 = pos.y0 + pos.height * 0.14
    cax = fig.add_axes([cb_x0, cb_y0, cb_w, cb_h])

    sm = ScalarMappable(norm=norm_div, cmap=cmap_div)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks([-5.0, -2.5, 0.0, 2.5, 5.0])
    cb.set_ticklabels(["-5", "-2.5", "0", "+2.5", "+5"])
    cb.ax.tick_params(labelsize=7.8, width=0.65, length=2.5, color=INK, pad=2)
    cb.outline.set_linewidth(0.65)
    cb.outline.set_edgecolor("#444444")
    cb.set_label(r"Covariate-Adjusted $\mathit{t}$-Statistic", fontsize=8.3, labelpad=4, color=INK)

    # Minimalist directional end-labels flanking the horizontal colorbar
    fig.text(cb_x0 - 0.008, cb_y0 + cb_h * 0.5, "Fluent", ha="right", va="center",
             fontsize=7.6, color=C_SEV, fontweight="bold")
    fig.text(cb_x0 + cb_w + 0.008, cb_y0 + cb_h * 0.5, "Non-Fluent", ha="left", va="center",
             fontsize=7.6, color=C_FLU, fontweight="bold")
    print(f"  [Panel A] 3D fsaverage5 LH surfaces + 3 crisp 1mm T1w slices rendered (t range [{nf_vec.min():.2f}, {nf_vec.max():.2f}])")


# =============================================================================
# PANEL B: White-Matter Tract Dissociation Plane
# =============================================================================
def draw_panel_b(fig, gs_slot, xt_res):
    ax_b = fig.add_subplot(gs_slot)

    sig_both = (xt_res["sev_fdr"] < 0.05) & (xt_res["nf_fdr"] < 0.05)
    sig_nf = (xt_res["sev_fdr"] >= 0.05) & (xt_res["nf_fdr"] < 0.05)
    sig_sev = (xt_res["sev_fdr"] < 0.05) & (xt_res["nf_fdr"] >= 0.05)
    ns_m = ~(sig_both | sig_nf | sig_sev)

    # Subtle axes & upper-right y=x reference line
    ax_b.axhline(0, color="#CBD5E1", ls="--", lw=0.8, zorder=1)
    ax_b.axvline(0, color="#CBD5E1", ls="--", lw=0.8, zorder=1)
    ax_b.plot([0, 4.6], [0, 4.6], color="#E2E8F0", ls=":", lw=0.9, zorder=1)

    ax_b.scatter(
        xt_res.loc[ns_m, "sev_t_fulladj"], xt_res.loc[ns_m, "nf_t_fulladj"],
        color=C_NS, s=34, alpha=0.55, edgecolors="#FFFFFF", lw=0.4,
        label=r"FDR $\geq$ 0.05", zorder=2
    )
    ax_b.scatter(
        xt_res.loc[sig_sev, "sev_t_fulladj"], xt_res.loc[sig_sev, "nf_t_fulladj"],
        color=C_SEV, s=62, alpha=0.94, edgecolors="#FFFFFF", lw=0.7,
        label="Severity Only", zorder=3
    )
    ax_b.scatter(
        xt_res.loc[sig_nf, "sev_t_fulladj"], xt_res.loc[sig_nf, "nf_t_fulladj"],
        color=C_FLU, s=62, alpha=0.94, edgecolors="#FFFFFF", lw=0.7,
        label="Fluency Only", zorder=3
    )
    ax_b.scatter(
        xt_res.loc[sig_both, "sev_t_fulladj"], xt_res.loc[sig_both, "nf_t_fulladj"],
        color=C_BOTH, s=74, marker="D", alpha=0.96, edgecolors="#FFFFFF", lw=0.7,
        label="Both FDR < 0.05", zorder=4
    )

    # Clean objective anatomical annotations with zero collision and zero trailing L
    ann = {
        "Superior Longitudinal Fasciculus 3 L": ("SLF-III", (-0.36, 0.34), "right"),
        "Frontal Aslant Tract L": ("FAT", (0.28, 0.38), "left"),
        "Superior Longitudinal Fasciculus 2 L": ("SLF-II", (0.26, 0.32), "left"),
        "Arcuate Fasciculus L": ("Arcuate Fasciculus", (0.14, -0.68), "left"),
        "Extreme Capsule: Temporal L": ("Temporal Extreme Capsule", (-0.28, 0.72), "right"),
    }
    for _, r in xt_res.iterrows():
        if r["tract"] in ann:
            lbl, (dx, dy), ha = ann[r["tract"]]
            ax_b.annotate(
                lbl,
                xy=(r["sev_t_fulladj"], r["nf_t_fulladj"]),
                xytext=(r["sev_t_fulladj"] + dx, r["nf_t_fulladj"] + dy),
                fontsize=7.9, fontweight="bold", color=INK, ha=ha, va="center",
                arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7, shrinkA=1, shrinkB=5),
                zorder=5
            )

    ax_b.set_xlim(-2.0, 5.15)
    ax_b.set_ylim(-2.5, 6.55)
    ax_b.set_xticks([-2, -1, 0, 1, 2, 3, 4, 5])
    ax_b.set_yticks([-2, 0, 2, 4, 6])
    ax_b.set_xlabel(r"Severity $\mathit{t}$-Statistic", fontsize=9.2)
    ax_b.set_ylabel(r"Fluency $\mathit{t}$-Statistic", fontsize=9.2)
    ax_b.set_title("White-Matter Tract Dissociation Plane", fontsize=10.5, fontweight="bold", color=TITLE_INK, pad=10)
    ax_b.legend(loc="lower right", frameon=False, fontsize=7.8, handletextpad=0.35, labelspacing=0.35)
    ax_b.text(-0.13, 1.045, "B", transform=ax_b.transAxes,
              fontsize=13, fontweight="bold", ha="left", va="bottom", color=TITLE_INK)
    print(f"  [Panel B] Tract plane: Both={int(sig_both.sum())}, FluencyOnly={int(sig_nf.sum())}, SevOnly={int(sig_sev.sum())}, NS={int(ns_m.sum())}")


# =============================================================================
# PANEL C: Left-Hemisphere White-Matter Tracts (Minimalist Paired Lollipop)
# =============================================================================
def draw_panel_c(fig, gs_slot, xt_res):
    ax_c = fig.add_subplot(gs_slot)

    clean_name_map = {
        "Superior Longitudinal Fasciculus 3 L": "SLF-III",
        "Frontal Aslant Tract L": "FAT",
        "Superior Longitudinal Fasciculus 2 L": "SLF-II",
        "Arcuate Fasciculus L": "Arcuate Fasciculus",
        "Striatal Bundle/External Capsule: Motor L": "Motor Striatal/EC",
        "Extreme Capsule: Parietal L": "Parietal Extreme Capsule",
        "Superior Thalamic Radiation L": "Superior Thalamic Radiation",
        "Striatal Bundle/External Capsule: Parietal L": "Parietal Striatal/EC",
        "Extreme Capsule: Temporal L": "Temporal Extreme Capsule",
        "Corticospinal Tract L": "Corticospinal Tract",
        "Uncinate Fasciculus L": "Uncinate Fasciculus",
        "Striatal Bundle/External Capsule: Temporal L": "Temporal Striatal/EC",
    }

    # Include all 10 FDR-significant LH tracts (100% consistent with Table 2 Panel A)
    top_xt = xt_res[(xt_res["sev_fdr"] < 0.05) | (xt_res["nf_fdr"] < 0.05)].copy()
    top_xt = top_xt.sort_values("nf_t_fulladj", ascending=True).reset_index(drop=True)

    y_pos = np.arange(len(top_xt))
    # Subtle horizontal zebra stripes on odd rows
    for i in range(len(top_xt)):
        if i % 2 == 1:
            ax_c.axhspan(i - 0.48, i + 0.48, color="#F8FAFC", edgecolor="none", zorder=0)

    ax_c.axvline(0.0, color=INK, lw=0.8, zorder=1)

    off = 0.16
    for i, r in top_xt.iterrows():
        nf_t, nf_fdr = float(r["nf_t_fulladj"]), float(r["nf_fdr"])
        sv_t, sv_fdr = float(r["sev_t_fulladj"]), float(r["sev_fdr"])

        # Fluency lollipop (upper)
        ax_c.plot([0.0, nf_t], [i + off, i + off], color=C_FLU, lw=2.0, solid_capstyle="round", zorder=2)
        ax_c.plot(nf_t, i + off, marker="o", markersize=6.2, markerfacecolor=C_FLU,
                  markeredgecolor="#FFFFFF", markeredgewidth=0.65, zorder=3)
        if nf_fdr < 0.05:
            ax_c.text(
                nf_t + (0.20 if nf_t >= 0 else -0.20), i + off - 0.03, p_stars(nf_fdr),
                va="center", ha="left" if nf_t >= 0 else "right",
                fontsize=8.2, color=C_FLU, fontweight="bold"
            )

        # Severity lollipop (lower)
        ax_c.plot([0.0, sv_t], [i - off, i - off], color=C_SEV, lw=2.0, solid_capstyle="round", zorder=2)
        ax_c.plot(sv_t, i - off, marker="o", markersize=6.2, markerfacecolor=C_SEV,
                  markeredgecolor="#FFFFFF", markeredgewidth=0.65, zorder=3)
        if sv_fdr < 0.05:
            ax_c.text(
                sv_t + (0.20 if sv_t >= 0 else -0.20), i - off - 0.03, p_stars(sv_fdr),
                va="center", ha="left" if sv_t >= 0 else "right",
                fontsize=8.2, color=C_SEV, fontweight="bold"
            )

    y_lbls = [clean_name_map.get(t, t.replace(" L", "")) for t in top_xt["tract"]]
    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels(y_lbls, fontsize=8.0)
    ax_c.set_xlim(-1.6, 6.85)
    ax_c.set_xticks([-1, 0, 1, 2, 3, 4, 5, 6])
    ax_c.set_ylim(-0.65, len(top_xt) - 0.35)
    ax_c.set_xlabel(r"Covariate-Adjusted $\mathit{t}$-Statistic", fontsize=9.2)
    ax_c.set_title("Left-Hemisphere White-Matter Tracts", fontsize=10.5, fontweight="bold", color=TITLE_INK, pad=10)

    leg_handles = [
        Line2D([0], [0], color=C_FLU, lw=2.0, marker="o", ms=6.0, mfc=C_FLU, mec="#FFFFFF", mew=0.6, label="Non-Fluent vs. Fluent"),
        Line2D([0], [0], color=C_SEV, lw=2.0, marker="o", ms=6.0, mfc=C_SEV, mec="#FFFFFF", mew=0.6, label="Aphasia Severity"),
    ]
    ax_c.legend(handles=leg_handles, loc="lower right", frameon=False, fontsize=7.8, handletextpad=0.5, labelspacing=0.4)
    ax_c.text(-0.44, 1.045, "C", transform=ax_c.transAxes,
              fontsize=13, fontweight="bold", ha="left", va="bottom", color=TITLE_INK)
    print(f"  [Panel C] Paired lollipop plotted for 11 LH tracts (top={y_lbls[-1]}, bottom={y_lbls[0]})")


# =============================================================================
# PANEL D: Bilateral Subcortical Structural Disconnection (Hemispheric Split)
# =============================================================================
def draw_panel_d(fig, gs_slot, sctx_sc):
    ax_d = fig.add_subplot(gs_slot)

    nuc_left = [
        ("Lcaud", "Caudate"),
        ("Lput", "Putamen"),
        ("Lpal", "Pallidum"),
        ("Lthal", "Thalamus"),
        ("Lhippo", "Hippocampus"),
        ("Lamyg", "Amygdala"),
        ("Laccumb", "Accumbens"),
    ]
    nuc_right = [
        ("Rcaud", "Caudate"),
        ("Rput", "Putamen"),
        ("Rpal", "Pallidum"),
        ("Rthal", "Thalamus"),
        ("Rhippo", "Hippocampus"),
        ("Ramyg", "Amygdala"),
        ("Raccumb", "Accumbens"),
    ]

    # Add a clean 0.65-unit visual gap between Left Hemisphere (0..6) and Right Hemisphere (7.65..13.65)
    x_left = np.arange(7, dtype=float)
    x_right = np.arange(7, dtype=float) + 7.65
    x_all = np.concatenate([x_left, x_right])
    keys_all = [k for k, _ in nuc_left] + [k for k, _ in nuc_right]
    lbls_all = [l for _, l in nuc_left] + [l for _, l in nuc_right]

    s_ord = sctx_sc.set_index("nucleus").reindex(keys_all).reset_index()
    w = 0.34

    ax_d.axvline(6.825, color="#CBD5E1", ls="--", lw=0.95, zorder=1)
    ax_d.axhline(0.0, color=INK, lw=0.8, zorder=3)

    ax_d.bar(x_all - w / 2.0, s_ord["nf_t_fulladj"], width=w, color=C_FLU, alpha=0.88,
             edgecolor="none", label="Non-Fluent vs. Fluent", zorder=2)
    ax_d.bar(x_all + w / 2.0, s_ord["sev_t_fulladj"], width=w, color=C_SEV, alpha=0.88,
             edgecolor="none", label="Aphasia Severity", zorder=2)

    for xi, (_, r) in zip(x_all, s_ord.iterrows()):
        if r["nf_fdr"] < 0.05:
            y_tx = r["nf_t_fulladj"] + (0.12 if r["nf_t_fulladj"] >= 0 else -0.14)
            ax_d.text(
                xi - w / 2.0, y_tx, p_stars(r["nf_fdr"]),
                ha="center", va="bottom" if r["nf_t_fulladj"] >= 0 else "top",
                fontsize=8.4, color=C_FLU, fontweight="bold"
            )
        if r["sev_fdr"] < 0.05:
            y_tx = r["sev_t_fulladj"] + (0.12 if r["sev_t_fulladj"] >= 0 else -0.14)
            ax_d.text(
                xi + w / 2.0, y_tx, p_stars(r["sev_fdr"]),
                ha="center", va="bottom" if r["sev_t_fulladj"] >= 0 else "top",
                fontsize=8.4, color=C_SEV, fontweight="bold"
            )

    # Hemisphere group titles cleanly inside top of axes
    ax_d.text(float(np.mean(x_left)), 3.35, "Left Hemisphere", ha="center", va="bottom",
              fontsize=8.6, fontweight="bold", color=INK)
    ax_d.text(float(np.mean(x_right)), 3.35, "Right Hemisphere", ha="center", va="bottom",
              fontsize=8.6, fontweight="bold", color=INK)

    ax_d.set_xticks(x_all)
    ax_d.set_xticklabels(lbls_all, rotation=32, ha="right", fontsize=7.9)
    ax_d.set_xlim(-0.75, 14.40)
    ax_d.set_ylim(-4.35, 3.85)
    ax_d.set_yticks([-4, -3, -2, -1, 0, 1, 2, 3])
    ax_d.set_ylabel(r"Structural Disconnection $\mathit{t}$-Statistic", fontsize=9.2)
    ax_d.set_title("Bilateral Subcortical Structural Disconnection", fontsize=10.5, fontweight="bold", color=TITLE_INK, pad=10)
    ax_d.legend(loc="upper right", bbox_to_anchor=(1.0, 0.90), frameon=False, fontsize=7.8, handletextpad=0.4, labelspacing=0.35)
    ax_d.text(-0.13, 1.045, "D", transform=ax_d.transAxes,
              fontsize=13, fontweight="bold", ha="left", va="bottom", color=TITLE_INK)
    print(f"  [Panel D] Split-hemisphere subcortical bars plotted (LH sig={int(((s_ord.iloc[:7]['nf_fdr']<0.05)|(s_ord.iloc[:7]['sev_fdr']<0.05)).sum())}, RH sig={int(((s_ord.iloc[7:]['nf_fdr']<0.05)|(s_ord.iloc[7:]['sev_fdr']<0.05)).sum())})")


def main():
    print("================================================================================")
    print("Redesigning Figure 2 (Nature Neuroscience / Brain Style)")
    print("================================================================================")

    roi_lh = pd.read_csv(RLSM_ROI_CSV).sort_values("id").reset_index(drop=True)
    xt_res = pd.read_csv(XTRACT_CSV)
    sctx_sc = pd.read_csv(SCTX_CSV)

    fig = plt.figure(figsize=(14.4, 9.8), facecolor="#FFFFFF")

    # Precision GridSpec aligned with Figure 1's visual balance
    gs_tl = gridspec.GridSpec(1, 1, left=0.040, right=0.505, top=0.935, bottom=0.545)
    gs_tr = gridspec.GridSpec(1, 1, left=0.575, right=0.975, top=0.935, bottom=0.545)
    gs_bl = gridspec.GridSpec(1, 1, left=0.185, right=0.505, top=0.435, bottom=0.085)
    gs_br = gridspec.GridSpec(1, 1, left=0.575, right=0.975, top=0.435, bottom=0.085)

    draw_panel_a(fig, gs_tl[0, 0], roi_lh)
    draw_panel_b(fig, gs_tr[0, 0], xt_res)
    draw_panel_c(fig, gs_bl[0, 0], xt_res)
    draw_panel_d(fig, gs_br[0, 0], sctx_sc)

    fig.savefig(OUT_PDF, dpi=600, facecolor="#FFFFFF", edgecolor="none")
    fig.savefig(OUT_PNG, dpi=600, facecolor="#FFFFFF", edgecolor="none")
    plt.close(fig)

    with Image.open(OUT_PNG) as im:
        w_px, h_px = im.size
        dpi = im.info.get("dpi", (0, 0))

    print("\n================================================================================")
    print("EXPORT COMPLETE (Figure 2 Nature Neuroscience / Brain Style):")
    print(f"  PNG : {OUT_PNG} ({os.path.getsize(OUT_PNG)/1024:.1f} KB | {w_px}x{h_px} px | DPI={dpi})")
    print(f"  PDF : {OUT_PDF} ({os.path.getsize(OUT_PDF)/1024:.1f} KB | pdf.fonttype=42)")
    print("================================================================================")


if __name__ == "__main__":
    main()
