#!/usr/bin/env python3
"""
27_redesign_fig3_nature_style.py

Nature Neuroscience / Brain publication-grade redesign of Figure 3
(Fig3_Bilateral_DMN_and_Mediation), strictly aligned with Figures 1 & 2's visual system
and preserving 100% of the real ARC statistical outputs.

Exports to $PSA_PROJECT_DIR\outputs\figures_final_7main_600dpi\:
  - Fig3_Bilateral_DMN_and_Mediation.png (600 dpi)
  - Fig3_Bilateral_DMN_and_Mediation.pdf (editable vector, pdf.fonttype=42)
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, t as student_t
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
# GLOBAL NATURE NEUROSCIENCE / BRAIN TYPOGRAPHY & INK (ALIGNED WITH FIG 1 & 2)
# =============================================================================
INK = "#222222"
TITLE_INK = "#111111"
C_RH = "#B83B32"      # Contralesional RH / DMN brick red
C_LH = "#235784"      # Ipsilesional LH / Bilateral DMN deep sea blue
C_NS = "#9AA3AE"      # Non-DMN / Background warm gray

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
FC_NF_CSV = os.path.join(BASE_DIR, "outputs", "upgrade_v2", "fc_lnm_nf_fulladj_200parcels.csv")
MED_CSV = os.path.join(BASE_DIR, "outputs", "expansion_v3", "mediation_tract_dmn_fluency.csv")
SCHAEFER_2MM_PATH = os.path.join(
    BASE_DIR, "ref_data", "atlas", "schaefer_2018",
    "Schaefer2018_200Parcels_7Networks_order_FSLMNI152_2mm.nii.gz"
)
OUT_FIG_DIR = os.path.join(BASE_DIR, "outputs", "figures_final_7main_600dpi")
os.makedirs(OUT_FIG_DIR, exist_ok=True)

OUT_PNG = os.path.join(OUT_FIG_DIR, "Fig3_Bilateral_DMN_and_Mediation.png")
OUT_PDF = os.path.join(OUT_FIG_DIR, "Fig3_Bilateral_DMN_and_Mediation.pdf")


def p_stars(p):
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def fmt_sci_mathtext(p_val):
    s = f"{p_val:.2e}"
    mant, exp = s.split("e")
    return rf"{mant} \times 10^{{{int(exp)}}}"


def parcel_vec_to_nifti(values, roi_ids, sch_img, sch_data):
    vol = np.zeros(sch_data.shape, dtype=np.float32)
    for rid, val in zip(roi_ids, values):
        if np.isfinite(val) and val != 0.0:
            vol[sch_data == int(rid)] = float(val)
    return nib.Nifti1Image(vol, sch_img.affine)


def clean_schaefer_anatomy(raw_label):
    """
    Map Schaefer-200 parcel label to readable publication anatomical name:
      7Networks_RH_Default_pCunPCC_2 -> RH PCC / Precuneus 2
      7Networks_LH_Default_Par_4     -> LH Inferior Parietal 4
      7Networks_RH_Limbic_OFC_3      -> RH Orbitofrontal 3
    """
    parts = raw_label.replace("7Networks_", "").split("_")
    hemi = parts[0]  # LH or RH
    # parts[1] is network (Default, Limbic, etc.), parts[2:] is region + optional index
    region_code = parts[2] if len(parts) >= 3 else ""
    idx_str = f" {parts[3]}" if len(parts) >= 4 else ""
    region_map = {
        "pCunPCC": "PCC / Precuneus",
        "PFCdPFCm": "Dorsal mPFC",
        "Par": "Inferior Parietal",
        "Temp": "Lateral Temporal",
        "PFC": "Lateral PFC",
        "OFC": "Orbitofrontal",
        "PFCm": "Medial PFC",
        "PFCv": "Ventral PFC",
        "PHC": "Parahippocampal",
        "Rsp": "Retrosplenial",
    }
    anat = region_map.get(region_code, region_code)
    return f"{hemi} {anat}{idx_str}"


def build_bipolar_cmap(vmin=-4.5, thr=2.0, vmax=4.5):
    span = vmax - vmin
    p_neg = (-thr - vmin) / span
    p_pos = (thr - vmin) / span
    eps = 1e-4
    stops = [
        (0.0, "#163E62"),
        (p_neg * 0.50, "#235784"),
        (p_neg - eps, "#85B7DB"),
        (p_neg, "#F4F6F8"),
        (p_pos, "#F4F6F8"),
        (p_pos + eps, "#EE9B93"),
        (p_pos + (1.0 - p_pos) * 0.50, "#B83B32"),
        (1.0, "#85211A"),
    ]
    cmap = mcolors.LinearSegmentedColormap.from_list("nature_bipolar_fig3", stops, N=512)
    cmap.set_bad((1.0, 1.0, 1.0, 0.0))
    return cmap, mcolors.Normalize(vmin=vmin, vmax=vmax)


def build_unidirectional_blue_cmaps():
    """
    Unidirectional deep-sea-blue colormap for all-negative FDR-significant parcels:
      Colorbar ([-4.5, -2.5]): #0E3254 (at -4.5) -> #235784 (at -3.5) -> #8BB8DC (at -2.5)
      Surface magnitude ([+2.5, +4.5]): #8BB8DC (at 2.5) -> #235784 (at 3.5) -> #0E3254 (at 4.5)
    """
    cmap_cbar = mcolors.LinearSegmentedColormap.from_list(
        "uni_blue_cbar", ["#0E3254", "#235784", "#8BB8DC"], N=512
    )
    cmap_surf = mcolors.LinearSegmentedColormap.from_list(
        "uni_blue_surf", ["#8BB8DC", "#235784", "#0E3254"], N=512
    )
    return cmap_cbar, cmap_surf, mcolors.Normalize(vmin=-4.5, vmax=-2.5)


# =============================================================================
# PANEL A: 4 Crisp 1mm MNI152 T1w Axial Slices (Pure White Background)
# =============================================================================
def draw_panel_a(fig, gs_slot, img_full):
    t1_img = datasets.load_mni152_template(resolution=1)
    mask_img = datasets.load_mni152_brain_mask(resolution=1)
    stat_res = image.resample_to_img(img_full, t1_img, interpolation="nearest")

    t1_data = t1_img.get_fdata(dtype=np.float32)
    mask_data = mask_img.get_fdata(dtype=np.float32) > 0.5
    stat_data = stat_res.get_fdata(dtype=np.float32)

    b_vals = t1_data[mask_data]
    p_lo, p_hi = np.percentile(b_vals, [1.5, 99.0])
    t1_norm = np.clip((t1_data - p_lo) / max(p_hi - p_lo, 1e-6), 0.0, 1.0)
    t1_norm = 0.08 + 0.86 * t1_norm

    cmap_gray = plt.cm.gray.copy()
    cmap_gray.set_bad((1.0, 1.0, 1.0, 0.0))
    cmap_div, norm_div = build_bipolar_cmap(vmin=-4.5, thr=2.0, vmax=4.5)

    ax_host = fig.add_subplot(gs_slot)
    ax_host.set_facecolor("none")
    ax_host.axis("off")
    ax_host.set_title("Bilateral Functional Disconnectome", fontsize=10.5, fontweight="bold", color=TITLE_INK, pad=10)
    ax_host.text(-0.04, 1.055, "A", transform=ax_host.transAxes,
                 fontsize=13, fontweight="bold", ha="left", va="bottom", color=TITLE_INK)

    gs_a = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_slot, height_ratios=[1.0, 0.24], hspace=0.16)

    z_coords = [6, 18, 30, 42]
    inv_aff = np.linalg.inv(t1_img.affine)
    k_slices = [int(round(nib.affines.apply_affine(inv_aff, [0, 0, z])[2])) for z in z_coords]

    xs_nz, ys_nz = np.where(np.any(mask_data[:, :, k_slices], axis=2))
    pad = 3
    x0, x1 = max(0, int(xs_nz.min()) - pad), min(t1_data.shape[0], int(xs_nz.max()) + pad + 1)
    y0, y1 = max(0, int(ys_nz.min()) - pad), min(t1_data.shape[1], int(ys_nz.max()) + pad + 1)

    gs_slices = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs_a[0, 0], wspace=0.04)
    for i, (z_mm, k) in enumerate(zip(z_coords, k_slices)):
        ax_s = fig.add_subplot(gs_slices[0, i])
        ax_s.set_facecolor("#FFFFFF")
        sl_mask = mask_data[x0:x1, y0:y1, k].T
        sl_t1 = np.where(sl_mask, t1_norm[x0:x1, y0:y1, k].T, np.nan)
        sl_stat = stat_data[x0:x1, y0:y1, k].T.copy()
        sl_stat[(np.abs(sl_stat) < 2.0) | (~sl_mask)] = np.nan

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

        ax_s.text(0.50, -0.05, f"z = +{z_mm}", transform=ax_s.transAxes,
                  fontsize=8.0, color=INK, ha="center", va="top")

    # Slim centered horizontal colorbar
    ax_cb_holder = fig.add_subplot(gs_a[1, 0])
    ax_cb_holder.axis("off")
    pos = ax_cb_holder.get_position()
    cb_w = pos.width * 0.56
    cb_x0 = pos.x0 + (pos.width - cb_w) * 0.50
    cb_h = 0.013
    cb_y0 = pos.y0 + pos.height * 0.28
    cax = fig.add_axes([cb_x0, cb_y0, cb_w, cb_h])

    sm = ScalarMappable(norm=norm_div, cmap=cmap_div)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks([-4.0, -2.0, 0.0, 2.0, 4.0])
    cb.set_ticklabels(["-4", "-2", "0", "+2", "+4"])
    cb.ax.tick_params(labelsize=7.8, width=0.65, length=2.5, color=INK, pad=2)
    cb.outline.set_linewidth(0.65)
    cb.outline.set_edgecolor("#444444")
    cb.set_label(r"FC-LNM $\mathit{t}$-Statistic", fontsize=8.4, labelpad=4, color=INK)
    return cb_y0, cb_h


# =============================================================================
# PANEL B: 4-View Bilateral 3D Cortical Surface (FDR < 0.05, Unidirectional Blue)
# =============================================================================
def draw_panel_b(fig, gs_slot, img_fdr_abs, cb_y0, cb_h):
    cmap_cbar, cmap_surf, norm_cbar = build_unidirectional_blue_cmaps()

    ax_host = fig.add_subplot(gs_slot)
    ax_host.set_facecolor("none")
    ax_host.axis("off")
    ax_host.set_title("Significant Default Mode Disconnection", fontsize=10.5, fontweight="bold", color=TITLE_INK, pad=10)
    ax_host.text(-0.04, 1.055, "B", transform=ax_host.transAxes,
                 fontsize=13, fontweight="bold", ha="left", va="bottom", color=TITLE_INK)

    gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_slot, height_ratios=[1.0, 0.24], hspace=0.16)

    fs5 = datasets.fetch_surf_fsaverage(mesh="fsaverage5")
    tex_lh = np.nan_to_num(surface.vol_to_surf(img_fdr_abs, fs5.pial_left, radius=4.0, interpolation="nearest"), nan=0.0)
    tex_rh = np.nan_to_num(surface.vol_to_surf(img_fdr_abs, fs5.pial_right, radius=4.0, interpolation="nearest"), nan=0.0)

    # Compact 1x4 bilateral surface views: LH Lateral, LH Medial, RH Medial, RH Lateral
    gs_surf = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs_b[0, 0], wspace=0.01)
    view_specs = [
        (fs5.pial_left, fs5.sulc_left, tex_lh, "left", "lateral", "LH Lateral"),
        (fs5.pial_left, fs5.sulc_left, tex_lh, "left", "medial", "LH Medial"),
        (fs5.pial_right, fs5.sulc_right, tex_rh, "right", "medial", "RH Medial"),
        (fs5.pial_right, fs5.sulc_right, tex_rh, "right", "lateral", "RH Lateral"),
    ]
    for j, (mesh, sulc, tex, hemi, vw, lbl) in enumerate(view_specs):
        ax_3d = fig.add_subplot(gs_surf[0, j], projection="3d")
        plotting.plot_surf_stat_map(
            mesh, tex, hemi=hemi, view=vw,
            bg_map=sulc, bg_on_data=True, darkness=0.55,
            cmap=cmap_surf, threshold=0.1, vmin=2.5, vmax=4.5,
            symmetric_cbar=False, colorbar=False, axes=ax_3d,
        )
        ax_3d.set_facecolor("#FFFFFF")
        ax_3d.dist = 6.5
        ax_3d.text2D(0.50, 0.02, lbl, transform=ax_3d.transAxes,
                     ha="center", va="bottom", fontsize=7.9, color=INK)

    # Matching slim horizontal unidirectional blue colorbar aligned with Panel A's colorbar
    ax_cb_holder = fig.add_subplot(gs_b[1, 0])
    ax_cb_holder.axis("off")
    pos = ax_cb_holder.get_position()
    cb_w = pos.width * 0.56
    cb_x0 = pos.x0 + (pos.width - cb_w) * 0.50
    cax = fig.add_axes([cb_x0, cb_y0, cb_w, cb_h])

    sm = ScalarMappable(norm=norm_cbar, cmap=cmap_cbar)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks([-4.5, -4.0, -3.5, -3.0, -2.5])
    cb.set_ticklabels(["-4.5", "-4.0", "-3.5", "-3.0", "-2.5"])
    cb.ax.tick_params(labelsize=7.8, width=0.65, length=2.5, color=INK, pad=2)
    cb.outline.set_linewidth(0.65)
    cb.outline.set_edgecolor("#444444")
    cb.set_label(r"FDR-Significant $\mathit{t}$-Statistic", fontsize=8.4, labelpad=4, color=INK)


# =============================================================================
# PANEL C: Top Bilateral Disconnected Hubs (Horizontal Lollipop)
# =============================================================================
def draw_panel_c(fig, gs_slot, fc_nf_df):
    ax_c = fig.add_subplot(gs_slot)

    sig_top = fc_nf_df[fc_nf_df["fdr_fulladj"] < 0.05].nsmallest(10, "t_fulladj").iloc[::-1].reset_index(drop=True)
    yc = np.arange(len(sig_top))

    # Ultra-light zebra stripes on odd rows
    for i in range(len(sig_top)):
        if i % 2 == 1:
            ax_c.axhspan(i - 0.48, i + 0.48, color="#F8FAFC", edgecolor="none", zorder=0)

    ax_c.axvline(0.0, color=INK, lw=0.8, zorder=1)

    for i, r in sig_top.iterrows():
        col = C_RH if r["hemisphere"] == "R" else C_LH
        tv = float(r["t_fulladj"])
        ax_c.plot([0.0, tv], [i, i], color=col, lw=2.2, solid_capstyle="round", zorder=2)
        ax_c.plot(tv, i, marker="o", markersize=6.5, markerfacecolor=col,
                  markeredgecolor="#FFFFFF", markeredgewidth=0.7, zorder=3)
        ax_c.text(tv - 0.16, i, f"{tv:.2f}", va="center", ha="right",
                  fontsize=7.6, color=INK, fontweight="bold")

    y_lbls = [clean_schaefer_anatomy(l) for l in sig_top["label"]]
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels(y_lbls, fontsize=7.9)
    ax_c.set_xlim(-5.25, 0.20)
    ax_c.set_xticks([-5, -4, -3, -2, -1, 0])
    ax_c.set_ylim(-0.65, len(sig_top) - 0.35)
    ax_c.set_xlabel(r"FC-LNM $\mathit{t}$-Statistic", fontsize=9.2)
    ax_c.set_title("Top Bilateral Disconnected Hubs", fontsize=10.5, fontweight="bold", color=TITLE_INK, pad=22)

    handles_c = [
        Line2D([0], [0], color=C_RH, lw=2.2, marker="o", ms=6.2, mfc=C_RH, mec="#FFFFFF", mew=0.6, label="Contralesional RH"),
        Line2D([0], [0], color=C_LH, lw=2.2, marker="o", ms=6.2, mfc=C_LH, mec="#FFFFFF", mew=0.6, label="Ipsilesional LH"),
    ]
    ax_c.legend(
        handles=handles_c, loc="lower center", bbox_to_anchor=(0.48, 1.01),
        ncol=2, frameon=False, fontsize=7.5, handlelength=1.4, columnspacing=0.9
    )
    ax_c.text(-0.56, 1.11, "C", transform=ax_c.transAxes,
              fontsize=13, fontweight="bold", ha="left", va="bottom", color=TITLE_INK)
    print(f"  [Panel C] Top hub: {y_lbls[-1]} (t={sig_top.iloc[-1]['t_fulladj']:.2f})")


# =============================================================================
# PANEL D: Inter-Hemispheric Coupling (with 95% CI Band & Frameless Math Stats)
# =============================================================================
def draw_panel_d(fig, gs_slot, fc_nf_df):
    ax_d = fig.add_subplot(gs_slot)

    lh_df = fc_nf_df[fc_nf_df["hemisphere"] == "L"].reset_index(drop=True)
    rh_df = fc_nf_df[fc_nf_df["hemisphere"] == "R"].reset_index(drop=True)
    x_lh = lh_df["t_fulladj"].to_numpy(dtype=np.float64)
    y_rh = rh_df["t_fulladj"].to_numpy(dtype=np.float64)
    r_sym, p_sym = pearsonr(x_lh, y_rh)
    is_dmn = (lh_df["yeo7"] == "Default").to_numpy()

    ax_d.axhline(0.0, color="#E2E8F0", ls="--", lw=0.8, zorder=1)
    ax_d.axvline(0.0, color="#E2E8F0", ls="--", lw=0.8, zorder=1)

    ax_d.scatter(
        x_lh[~is_dmn], y_rh[~is_dmn],
        color=C_NS, alpha=0.48, s=24, edgecolors="#FFFFFF", linewidths=0.3,
        label="Other Networks", zorder=2
    )
    ax_d.scatter(
        x_lh[is_dmn], y_rh[is_dmn],
        color=C_RH, alpha=0.85, s=34, edgecolors="#FFFFFF", linewidths=0.45,
        label="Default Mode", zorder=3
    )

    # OLS linear regression + analytical 95% CI band
    n_obs = len(x_lh)
    slope, intercept = np.polyfit(x_lh, y_rh, 1)
    xs = np.linspace(float(x_lh.min()) - 0.08, float(x_lh.max()) + 0.08, 100)
    ys_hat = slope * xs + intercept
    y_fit = slope * x_lh + intercept
    s_err = np.sqrt(np.sum((y_rh - y_fit) ** 2) / (n_obs - 2))
    x_mean = float(np.mean(x_lh))
    s_xx = float(np.sum((x_lh - x_mean) ** 2))
    t_crit = float(student_t.ppf(0.975, df=n_obs - 2))
    ci_half = t_crit * s_err * np.sqrt(1.0 / n_obs + ((xs - x_mean) ** 2) / s_xx)

    ax_d.fill_between(xs, ys_hat - ci_half, ys_hat + ci_half, color=INK, alpha=0.12, edgecolor="none", zorder=2)
    ax_d.plot(xs, ys_hat, color=INK, lw=1.35, ls="--", zorder=4)

    # Frameless top-left italic statistics
    p_math = fmt_sci_mathtext(p_sym)
    ax_d.text(
        0.04, 0.96,
        f"$\\mathit{{r}}$ = {r_sym:.3f}\n$\\mathit{{P}}$ = ${p_math}$",
        transform=ax_d.transAxes, ha="left", va="top",
        fontsize=8.3, fontweight="bold", color=INK
    )

    ax_d.set_xlim(-4.65, 1.65)
    ax_d.set_ylim(-4.85, 2.05)
    ax_d.set_xlabel(r"Ipsilesional LH FC-LNM $\mathit{t}$", fontsize=9.2)
    ax_d.set_ylabel(r"Contralesional RH FC-LNM $\mathit{t}$", fontsize=9.2)
    ax_d.set_title("Inter-Hemispheric Coupling", fontsize=10.5, fontweight="bold", color=TITLE_INK, pad=22)
    ax_d.legend(loc="lower right", frameon=False, fontsize=7.8, handletextpad=0.35, labelspacing=0.35)
    ax_d.text(-0.22, 1.11, "D", transform=ax_d.transAxes,
              fontsize=13, fontweight="bold", ha="left", va="bottom", color=TITLE_INK)
    print(f"  [Panel D] Inter-hemispheric r = {r_sym:.3f}, P = {p_sym:.2e}")


# =============================================================================
# PANEL E: Tract-to-DMN Fluency Mediation (Zebra Bands, Unified Roman Numerals)
# =============================================================================
def draw_panel_e(fig, gs_slot, med_df):
    ax_e = fig.add_subplot(gs_slot)

    tr_order = [
        "Arcuate Fasciculus L",
        "Superior Longitudinal Fasciculus 2 L",
        "Superior Longitudinal Fasciculus 3 L",
        "Frontal Aslant Tract L",
    ]
    tr_short = ["AF", "SLF-II", "SLF-III", "FAT"]
    y_m = np.arange(len(tr_order))[::-1]

    # Subtle alternating horizontal zebra bands
    for i in range(len(tr_order)):
        if i % 2 == 1:
            ax_e.axhspan(i - 0.48, i + 0.48, color="#F8FAFC", edgecolor="none", zorder=0)

    ax_e.axvline(0.0, color=INK, ls="--", lw=0.85, zorder=1)

    for offset, med_key, col, lbl in [
        (0.16, "Contralesional_RH_DMN_FC", C_RH, "Contralesional RH DMN"),
        (-0.16, "Bilateral_DMN_FC", C_LH, "Bilateral DMN"),
    ]:
        sub_m = med_df[med_df["mediator"] == med_key].set_index("tract").reindex(tr_order)
        ab = sub_m["indirect_ab"].to_numpy()
        lo = sub_m["ci_lo"].to_numpy()
        hi = sub_m["ci_hi"].to_numpy()
        pv = sub_m["p_boot"].to_numpy()
        pm = sub_m["prop_med_pct"].to_numpy()

        ax_e.errorbar(
            ab, y_m + offset, xerr=[ab - lo, hi - ab],
            fmt="o", color=col, ecolor=col, elinewidth=1.6,
            capsize=3.0, capthick=1.1, markersize=5.8,
            markeredgecolor="#FFFFFF", markeredgewidth=0.55,
            label=lbl, zorder=3
        )
        for yi, v_hi, v_p, v_pm in zip(y_m + offset, hi, pv, pm):
            tag = f"{v_pm:.1f}%{p_stars(v_p)}" if v_p < 0.05 else "ns"
            ax_e.text(
                v_hi + 0.007, yi, tag,
                va="center", ha="left", fontsize=7.8,
                fontweight="bold" if v_p < 0.05 else "normal",
                color=col if v_p < 0.05 else "#7D8590"
            )

    ax_e.set_yticks(y_m)
    ax_e.set_yticklabels(tr_short, fontsize=8.4, fontweight="bold")
    ax_e.set_xlim(-0.04, 0.245)
    ax_e.set_xticks([0.00, 0.05, 0.10, 0.15, 0.20])
    ax_e.set_ylim(-0.55, 3.55)
    ax_e.set_xlabel(r"Bootstrap Indirect Effect $\mathit{ab}$", fontsize=9.2)
    ax_e.set_title("Tract-to-DMN Fluency Mediation", fontsize=10.5, fontweight="bold", color=TITLE_INK, pad=22)

    ax_e.legend(
        loc="lower center", bbox_to_anchor=(0.50, 1.01),
        ncol=2, frameon=False, fontsize=7.5, handletextpad=0.35, columnspacing=0.9
    )
    ax_e.text(-0.20, 1.11, "E", transform=ax_e.transAxes,
              fontsize=13, fontweight="bold", ha="left", va="bottom", color=TITLE_INK)
    print("  [Panel E] Mediation forest plot rendered (AF, SLF-II, SLF-III, FAT)")


def main():
    print("================================================================================")
    print("Redesigning Figure 3 (Nature Neuroscience / Brain Style)")
    print("================================================================================")

    sch_img = nib.load(SCHAEFER_2MM_PATH)
    sch_data = np.rint(sch_img.get_fdata()).astype(np.int32)

    fc_nf_df = pd.read_csv(FC_NF_CSV).sort_values("id").reset_index(drop=True)
    fc_nf_df["yeo7"] = fc_nf_df["label"].apply(lambda s: s.split("_")[2] if len(s.split("_")) >= 3 else "Other")
    med_df = pd.read_csv(MED_CSV)

    ids = fc_nf_df["id"].to_numpy(dtype=np.int32)
    t_all = fc_nf_df["t_fulladj"].to_numpy(dtype=np.float64)
    fdr_all = fc_nf_df["fdr_fulladj"].to_numpy(dtype=np.float64)
    sig_mask = fdr_all < 0.05
    print(f"  FDR < 0.05 parcels: {int(sig_mask.sum())} | t range: [{t_all[sig_mask].min():.2f}, {t_all[sig_mask].max():.2f}]")

    img_full = parcel_vec_to_nifti(t_all, ids, sch_img, sch_data)
    # Positive magnitudes of all-negative FDR-significant parcels for unidirectional blue surface mapping
    img_fdr_abs = parcel_vec_to_nifti(np.where(sig_mask, np.abs(t_all), 0.0), ids, sch_img, sch_data)

    fig = plt.figure(figsize=(14.8, 9.6), facecolor="#FFFFFF")

    # Compact balanced 5-panel layout (eliminating dead whitespace between top & bottom rows!)
    gs_a_slot = gridspec.GridSpec(1, 1, left=0.035, right=0.490, top=0.935, bottom=0.565)
    gs_b_slot = gridspec.GridSpec(1, 1, left=0.525, right=0.980, top=0.935, bottom=0.565)

    gs_c_slot = gridspec.GridSpec(1, 1, left=0.148, right=0.382, top=0.435, bottom=0.080)
    gs_d_slot = gridspec.GridSpec(1, 1, left=0.455, right=0.678, top=0.435, bottom=0.080)
    gs_e_slot = gridspec.GridSpec(1, 1, left=0.745, right=0.980, top=0.435, bottom=0.080)

    cb_y0, cb_h = draw_panel_a(fig, gs_a_slot[0, 0], img_full)
    draw_panel_b(fig, gs_b_slot[0, 0], img_fdr_abs, cb_y0, cb_h)
    draw_panel_c(fig, gs_c_slot[0, 0], fc_nf_df)
    draw_panel_d(fig, gs_d_slot[0, 0], fc_nf_df)
    draw_panel_e(fig, gs_e_slot[0, 0], med_df)

    fig.savefig(OUT_PDF, dpi=600, facecolor="#FFFFFF", edgecolor="none")
    fig.savefig(OUT_PNG, dpi=600, facecolor="#FFFFFF", edgecolor="none")
    plt.close(fig)

    with Image.open(OUT_PNG) as im:
        w_px, h_px = im.size
        dpi = im.info.get("dpi", (0, 0))

    print("\n================================================================================")
    print("EXPORT COMPLETE (Figure 3 Nature Neuroscience / Brain Style):")
    print(f"  PNG : {OUT_PNG} ({os.path.getsize(OUT_PNG)/1024:.1f} KB | {w_px}x{h_px} px | DPI={dpi})")
    print(f"  PDF : {OUT_PDF} ({os.path.getsize(OUT_PDF)/1024:.1f} KB | pdf.fonttype=42)")
    print("================================================================================")


if __name__ == "__main__":
    main()
