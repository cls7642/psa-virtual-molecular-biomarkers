#!/usr/bin/env python3
"""
25_redesign_fig1_nature_style.py

Nature Neuroscience / Brain publication-grade redesign of Figure 1
(Fig1_Cohort_Lesion_Landscape), preserving 100% of the real ARC cohort data (N = 220).

Exports to $PSA_PROJECT_DIR\outputs\figures_final_7main_600dpi\:
  - Fig1_Cohort_Lesion_Landscape.png (600 dpi)
  - Fig1_Cohort_Lesion_Landscape.pdf (editable vector, pdf.fonttype=42)
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, gaussian_kde
import nibabel as nib
from nilearn import datasets, image, surface, plotting
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.colors as mcolors
from matplotlib.cm import ScalarMappable

# =============================================================================
# GLOBAL NATURE NEUROSCIENCE / BRAIN TYPOGRAPHY & INK
# =============================================================================
INK = "#222222"
TITLE_INK = "#111111"
C_NF = "#B83B32"      # Non-Fluent brick red
C_FL = "#235784"      # Fluent deep sea blue
C_NA = "#7D8590"      # Non-Aphasic warm gray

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
COHORT_CSV = os.path.join(BASE_DIR, "outputs", "lsm", "arc_qc_cohort.csv")
RLSM_ROI_CSV = os.path.join(BASE_DIR, "outputs", "lsm", "rlsm_lh100_results.csv")
LESION_INC_NII = os.path.join(BASE_DIR, "outputs", "lsm", "arc_lesion_incidence_MNI2mm.nii.gz")
OUT_FIG_DIR = os.path.join(BASE_DIR, "outputs", "figures_final_7main_600dpi")
os.makedirs(OUT_FIG_DIR, exist_ok=True)

OUT_PNG = os.path.join(OUT_FIG_DIR, "Fig1_Cohort_Lesion_Landscape.png")
OUT_PDF = os.path.join(OUT_FIG_DIR, "Fig1_Cohort_Lesion_Landscape.pdf")


def build_lesion_colormaps(vmin=0.08, vmax=0.70):
    """
    Construct translucent warm-amber -> vermilion -> deep-burgundy lesion colormap:
      0.08: #F9D5B5 (alpha=0.55)
      0.25: #E87A3E (alpha=0.82)
      0.45: #B8292F (alpha=0.92)
      0.68: #4A040F (alpha=0.98)
    Returns (cmap_rgba_for_slices, cmap_rgb_for_surface_and_cbar, norm).
    """
    def pos(v):
        return float(np.clip((v - vmin) / (vmax - vmin), 0.0, 1.0))

    stops_hex = [
        (0.0, "#F9D5B5", 0.55),
        (pos(0.25), "#E87A3E", 0.82),
        (pos(0.45), "#B8292F", 0.92),
        (pos(0.68), "#4A040F", 0.98),
        (1.0, "#4A040F", 0.98),
    ]
    n_lut = 512
    xs = np.linspace(0.0, 1.0, n_lut)
    xp = np.array([s[0] for s in stops_hex])
    rgbs = np.array([mcolors.to_rgb(s[1]) for s in stops_hex])
    alphas = np.array([s[2] for s in stops_hex])

    rgba_lut = np.zeros((n_lut, 4), dtype=np.float64)
    for ch in range(3):
        rgba_lut[:, ch] = np.interp(xs, xp, rgbs[:, ch])
    rgba_lut[:, 3] = np.interp(xs, xp, alphas)

    cmap_rgba = mcolors.ListedColormap(rgba_lut, name="nature_lesion_rgba")
    cmap_rgba.set_bad((1.0, 1.0, 1.0, 0.0))

    rgb_lut = rgba_lut.copy()
    rgb_lut[:, 3] = 1.0
    cmap_rgb = mcolors.ListedColormap(rgb_lut, name="nature_lesion_rgb")
    cmap_rgb.set_bad((1.0, 1.0, 1.0, 0.0))

    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    return cmap_rgba, cmap_rgb, norm


def fmt_sci_mathtext(p_val):
    s = f"{p_val:.2e}"
    mant, exp = s.split("e")
    return rf"{mant} \times 10^{{{int(exp)}}}"


# =============================================================================
# PANEL A: 3D Left-Hemisphere Surface + 4 Crisp 1mm MNI152 T1w Axial Slices
# =============================================================================
def draw_panel_a(fig, gs_slot):
    les_img = nib.load(LESION_INC_NII)
    t1_img = datasets.load_mni152_template(resolution=1)
    mask_img = datasets.load_mni152_brain_mask(resolution=1)
    les_res = image.resample_to_img(les_img, t1_img, interpolation="continuous")

    t1_data = t1_img.get_fdata(dtype=np.float32)
    mask_data = mask_img.get_fdata(dtype=np.float32) > 0.5
    les_data = np.where(mask_data, les_res.get_fdata(dtype=np.float32), 0.0)

    # High-contrast 1mm T1w normalization strictly inside brain mask
    b_vals = t1_data[mask_data]
    p_lo, p_hi = np.percentile(b_vals, [1.5, 99.0])
    t1_norm = np.clip((t1_data - p_lo) / max(p_hi - p_lo, 1e-6), 0.0, 1.0)
    t1_norm = 0.08 + 0.86 * t1_norm

    cmap_gray = plt.cm.gray.copy()
    cmap_gray.set_bad((1.0, 1.0, 1.0, 0.0))
    cmap_rgba, cmap_rgb, norm_les = build_lesion_colormaps(vmin=0.08, vmax=0.70)

    # Host frame for clean title and Panel A letter
    ax_host = fig.add_subplot(gs_slot)
    ax_host.set_facecolor("none")
    ax_host.axis("off")
    ax_host.set_title("Left-Hemisphere Lesion Topography", fontsize=10.5, fontweight="bold", color=TITLE_INK, pad=10)
    ax_host.text(-0.04, 1.045, "A", transform=ax_host.transAxes,
                 fontsize=13, fontweight="bold", ha="left", va="bottom", color=TITLE_INK)

    # Composite subgrid: Top = 3D LH surface (or sagittal fallback); Mid = 4 axial slices; Bot = slim colorbar
    gs_a = gridspec.GridSpecFromSubplotSpec(
        3, 1, subplot_spec=gs_slot,
        height_ratios=[1.22, 0.96, 0.16],
        hspace=0.14
    )

    # --- Top row: Left-hemisphere 3D fsaverage5 cortical projection ---
    surf_ok = False
    try:
        fs5 = datasets.fetch_surf_fsaverage(mesh="fsaverage5")
        les_masked_img = nib.Nifti1Image(les_data.astype(np.float32), t1_img.affine)
        tex_left = surface.vol_to_surf(les_masked_img, fs5.pial_left, radius=5.0, interpolation="linear")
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
                cmap=cmap_rgb,
                threshold=0.08,
                vmin=0.08,
                vmax=0.70,
                symmetric_cbar=False,
                colorbar=False,
                axes=ax_3d,
            )
            ax_3d.set_facecolor("#FFFFFF")
            # Subtle zoom to reduce 3D matplotlib margin bloat
            ax_3d.dist = 6.6
            ax_3d.text2D(0.50, 0.01, lbl, transform=ax_3d.transAxes,
                         ha="center", va="bottom", fontsize=8.0, color=INK)
        surf_ok = True
        print("  [Panel A] 3D fsaverage5 left-hemisphere lateral & medial surfaces rendered successfully.")
    except Exception as exc:
        print(f"  [Panel A] fsaverage5 unavailable ({exc}); falling back to crisp 1mm sagittal slice x=-42.")

    if not surf_ok:
        ax_sag = fig.add_subplot(gs_a[0, 0])
        ax_sag.set_facecolor("#FFFFFF")
        inv_aff = np.linalg.inv(t1_img.affine)
        ix = int(round(nib.affines.apply_affine(inv_aff, [-42, 0, 0])[0]))
        sm = mask_data[ix, :, :].T
        ys, zs = np.where(sm)
        sl_t1 = np.where(sm, t1_norm[ix, :, :].T, np.nan)[ys.min()-4:ys.max()+5, zs.min()-4:zs.max()+5]
        sl_l = les_data[ix, :, :].T.copy()[ys.min()-4:ys.max()+5, zs.min()-4:zs.max()+5]
        sl_l[sl_l < 0.08] = np.nan
        ax_sag.imshow(sl_t1, origin="lower", cmap=cmap_gray, vmin=0, vmax=1, interpolation="bilinear")
        ax_sag.imshow(sl_l, origin="lower", cmap=cmap_rgba, norm=norm_les, interpolation="bilinear")
        ax_sag.axis("off")

    # --- Middle row: 4 crisp 1mm MNI152 T1w axial slices (z = -6, +6, +18, +30 mm) ---
    z_coords = [-6, 6, 18, 30]
    inv_aff = np.linalg.inv(t1_img.affine)
    k_slices = [int(round(nib.affines.apply_affine(inv_aff, [0, 0, z])[2])) for z in z_coords]

    xs_nz, ys_nz = np.where(np.any(mask_data[:, :, k_slices], axis=2))
    pad = 3
    x0, x1 = max(0, int(xs_nz.min()) - pad), min(t1_data.shape[0], int(xs_nz.max()) + pad + 1)
    y0, y1 = max(0, int(ys_nz.min()) - pad), min(t1_data.shape[1], int(ys_nz.max()) + pad + 1)

    gs_ax = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs_a[1, 0], wspace=0.04)
    for i, (z_mm, k) in enumerate(zip(z_coords, k_slices)):
        ax_s = fig.add_subplot(gs_ax[0, i])
        ax_s.set_facecolor("#FFFFFF")
        sl_mask = mask_data[x0:x1, y0:y1, k].T
        sl_t1 = np.where(sl_mask, t1_norm[x0:x1, y0:y1, k].T, np.nan)
        sl_les = les_data[x0:x1, y0:y1, k].T.copy()
        sl_les[(sl_les < 0.08) | (~sl_mask)] = np.nan

        ax_s.imshow(sl_t1, origin="lower", cmap=cmap_gray, vmin=0.0, vmax=1.0, interpolation="bilinear")
        ax_s.imshow(sl_les, origin="lower", cmap=cmap_rgba, norm=norm_les, interpolation="bilinear")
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

    # --- Bottom row: Slim centered horizontal colorbar (55% width, 0.018 height) ---
    ax_cb_holder = fig.add_subplot(gs_a[2, 0])
    ax_cb_holder.axis("off")
    pos = ax_cb_holder.get_position()
    cb_w = pos.width * 0.56
    cb_x0 = pos.x0 + (pos.width - cb_w) * 0.50
    cb_h = 0.013
    cb_y0 = pos.y0 + pos.height * 0.05
    cax = fig.add_axes([cb_x0, cb_y0, cb_w, cb_h])

    sm = ScalarMappable(norm=norm_les, cmap=cmap_rgb)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks([0.10, 0.30, 0.50, 0.70])
    cb.set_ticklabels(["10%", "30%", "50%", "70%"])
    cb.ax.tick_params(labelsize=7.8, width=0.65, length=2.5, color=INK, pad=2)
    cb.outline.set_linewidth(0.65)
    cb.outline.set_edgecolor("#444444")
    cb.set_label("Lesion Incidence (% of Cohort)", fontsize=8.4, labelpad=4, color=INK)


# =============================================================================
# PANEL B: Vertical Raincloud Plot (WAB-R Aphasia Quotient Across Subtypes)
# =============================================================================
def draw_panel_b(fig, gs_slot, cohort):
    ax_b = fig.add_subplot(gs_slot)

    sub_specs = [
        ("Global", C_NF),
        ("Broca", C_NF),
        ("TCM", C_NF),
        ("Wernicke", C_FL),
        ("Conduction", C_FL),
        ("Anomic", C_FL),
        ("Non-Aphasic", C_NA),
    ]
    sub_order = [s[0] for s in sub_specs]
    rng = np.random.default_rng(42)

    counts = []
    for i, (sub_nm, col) in enumerate(sub_specs):
        vals = cohort.loc[cohort["wab_clean"] == sub_nm, "wab_aq"].dropna().to_numpy(dtype=np.float64)
        counts.append(len(vals))
        med = float(np.median(vals))

        if len(vals) >= 5:
            q25, q75 = np.percentile(vals, [25, 75])
            # 1) Right half-violin cloud
            kde = gaussian_kde(vals, bw_method="scott")
            y_lo = max(0.0, float(vals.min()) - 4.0)
            y_hi = min(100.0, float(vals.max()) + 4.0)
            y_grid = np.linspace(y_lo, y_hi, 160)
            dens = kde(y_grid)
            dens_w = (dens / max(float(dens.max()), 1e-12)) * 0.34
            x_base = i + 0.08
            ax_b.fill_betweenx(
                y_grid, x_base, x_base + dens_w,
                facecolor=col, alpha=0.32, edgecolor=col, linewidth=0.8, zorder=2
            )

            # 2) Center ultra-thin IQR box (width 0.14, white fill, bold median, no whisker caps)
            box_w = 0.14
            rect = plt.Rectangle(
                (i - box_w / 2.0, q25), box_w, max(q75 - q25, 0.5),
                facecolor="#FFFFFF", edgecolor=col, linewidth=1.0, zorder=3
            )
            ax_b.add_patch(rect)
            ax_b.plot([i - box_w / 2.0, i + box_w / 2.0], [med, med], color=col, lw=1.8, zorder=4)

            # 3) Left offset rain dots with controlled micro-jitter
            xj = np.full(len(vals), i - 0.17) + rng.uniform(-0.075, 0.075, len(vals))
            ax_b.scatter(
                xj, vals, s=14, color=col, alpha=0.72,
                edgecolors="#FFFFFF", linewidths=0.35, zorder=5
            )
        else:
            # Small-n (TCM, n=3): scatter + bold median bar only (no distorted KDE)
            xj = np.full(len(vals), i) + rng.uniform(-0.09, 0.09, len(vals))
            ax_b.scatter(
                xj, vals, s=18, color=col, alpha=0.80,
                edgecolors="#FFFFFF", linewidths=0.4, zorder=5
            )
            ax_b.plot([i - 0.14, i + 0.14], [med, med], color=col, lw=1.8, zorder=6)

    # Subtle clinical cutoff at WAB-AQ = 93.8
    ax_b.axhline(93.8, color="#8E97A4", ls="--", lw=0.8, alpha=0.85, zorder=1)
    ax_b.text(-0.42, 95.3, "WAB-AQ = 93.8", fontsize=7.6, color="#666E78", ha="left", va="bottom", style="italic")

    # Top clinical group brackets at y = 104
    y_brk = 104.0
    tick_h = 1.6
    for x_l, x_r, grp_lbl, gcol in [
        (-0.28, 2.28, "Non-Fluent", C_NF),
        (2.72, 5.28, "Fluent", C_FL),
        (5.72, 6.28, "Non-Aphasic", C_NA),
    ]:
        ax_b.plot([x_l, x_l, x_r, x_r], [y_brk - tick_h, y_brk, y_brk, y_brk - tick_h],
                  color=gcol, lw=0.85, clip_on=False)
        ax_b.text((x_l + x_r) / 2.0, y_brk + 1.5, grp_lbl, ha="center", va="bottom",
                  fontsize=8.1, fontweight="bold", color=gcol, clip_on=False)

    ax_b.set_xticks(range(len(sub_order)))
    ax_b.set_xticklabels([f"{s}\nn = {c}" for s, c in zip(sub_order, counts)], fontsize=7.8)
    ax_b.set_xlim(-0.55, 6.62)
    ax_b.set_ylim(-2, 113)
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.set_ylabel("WAB-R Aphasia Quotient", fontsize=9.2)
    ax_b.set_title("Aphasia Quotient Across Subtypes", fontsize=10.5, fontweight="bold", color=TITLE_INK, pad=10)
    ax_b.text(-0.13, 1.045, "B", transform=ax_b.transAxes,
              fontsize=13, fontweight="bold", ha="left", va="bottom", color=TITLE_INK)
    print(f"  [Panel B] Raincloud subtypes: {dict(zip(sub_order, counts))}")


# =============================================================================
# PANEL C: Joint Scatter + Dual Marginal KDEs + Bounded Log-Linear Fit (Bootstrap 95% CI)
# =============================================================================
def draw_panel_c(fig, gs_slot, cohort):
    gs_c = gridspec.GridSpecFromSubplotSpec(
        2, 2, subplot_spec=gs_slot,
        height_ratios=[0.18, 0.82],
        width_ratios=[0.82, 0.18],
        hspace=0.04, wspace=0.04
    )
    ax_top = fig.add_subplot(gs_c[0, 0])
    ax_main = fig.add_subplot(gs_c[1, 0])
    ax_right = fig.add_subplot(gs_c[1, 1])

    grp_specs = [
        ("Non-Fluent", C_NF, "o"),
        ("Fluent", C_FL, "s"),
        ("Non-Aphasic", C_NA, "^"),
    ]

    x_all = cohort["mni_lesion_ml"].to_numpy(dtype=np.float64)
    y_all = cohort["aphasia_severity"].to_numpy(dtype=np.float64)
    r_sp, p_sp = spearmanr(x_all, y_all)

    x_lim = (-12.0, float(x_all.max()) * 1.05)
    y_lim = (-4.0, 104.0)

    # 1) Main scatter
    for gname, gcol, gmk in grp_specs:
        sub = cohort[cohort["grp"] == gname]
        ax_main.scatter(
            sub["mni_lesion_ml"], sub["aphasia_severity"],
            s=28, alpha=0.80, color=gcol, marker=gmk,
            edgecolors="#FFFFFF", linewidths=0.45,
            label=f"{gname} (n = {len(sub)})", zorder=3
        )

    # 2) Bounded log-linear fit: Severity = b0 + b1 * log(1 + Volume) + 1,000-bootstrap 95% CI
    log_x = np.log1p(np.clip(x_all, 0.0, None))
    X_des = np.column_stack([np.ones(len(log_x)), log_x])
    beta_obs, _, _, _ = np.linalg.lstsq(X_des, y_all, rcond=None)

    xs_grid = np.linspace(0.0, float(x_all.max()), 150)
    X_grid = np.column_stack([np.ones(len(xs_grid)), np.log1p(xs_grid)])
    y_pred = np.clip(X_grid @ beta_obs, 0.0, 100.0)

    rng_b = np.random.default_rng(2026)
    n_boot = 1000
    n_obs = len(x_all)
    boot_preds = np.zeros((n_boot, len(xs_grid)), dtype=np.float64)
    for b in range(n_boot):
        idx = rng_b.integers(0, n_obs, size=n_obs)
        bb, _, _, _ = np.linalg.lstsq(X_des[idx], y_all[idx], rcond=None)
        boot_preds[b] = np.clip(X_grid @ bb, 0.0, 100.0)
    ci_lo = np.percentile(boot_preds, 2.5, axis=0)
    ci_hi = np.percentile(boot_preds, 97.5, axis=0)

    ax_main.fill_between(xs_grid, ci_lo, ci_hi, color="#7D8590", alpha=0.16, edgecolor="none", zorder=2)
    ax_main.plot(xs_grid, y_pred, color="#2B2B2B", lw=1.45, zorder=4)

    # Frameless top-left legend & frameless bottom-right Spearman annotation
    ax_main.legend(loc="upper left", frameon=False, fontsize=7.6, handletextpad=0.3, labelspacing=0.30, borderaxespad=0.25)
    p_math = fmt_sci_mathtext(p_sp)
    ax_main.text(
        0.97, 0.05,
        f"Spearman $\\rho$ = {r_sp:.3f}\n$\\mathit{{P}}$ = ${p_math}$",
        transform=ax_main.transAxes, ha="right", va="bottom",
        fontsize=8.3, fontweight="bold", color=INK
    )

    ax_main.set_xlim(x_lim)
    ax_main.set_ylim(y_lim)
    ax_main.set_yticks([0, 20, 40, 60, 80, 100])
    ax_main.set_xlabel("MNI Lesion Volume (mL)", fontsize=9.2)
    ax_main.set_ylabel("Aphasia Severity (100 − WAB-AQ)", fontsize=9.2)

    # 3) Top marginal KDE (Lesion Volume)
    xg_kde = np.linspace(0.0, x_lim[1], 180)
    for gname, gcol, _ in grp_specs:
        xv = cohort.loc[cohort["grp"] == gname, "mni_lesion_ml"].dropna().to_numpy(dtype=np.float64)
        kd = gaussian_kde(xv, bw_method="scott")(xg_kde)
        ax_top.fill_between(xg_kde, 0, kd, color=gcol, alpha=0.22, edgecolor="none")
        ax_top.plot(xg_kde, kd, color=gcol, lw=1.1)
    ax_top.set_xlim(x_lim)
    ax_top.set_ylim(bottom=0)
    ax_top.axis("off")

    # 4) Right marginal KDE (Aphasia Severity)
    yg_kde = np.linspace(0.0, 100.0, 180)
    for gname, gcol, _ in grp_specs:
        yv = cohort.loc[cohort["grp"] == gname, "aphasia_severity"].dropna().to_numpy(dtype=np.float64)
        kd = gaussian_kde(yv, bw_method="scott")(yg_kde)
        ax_right.fill_betweenx(yg_kde, 0, kd, color=gcol, alpha=0.22, edgecolor="none")
        ax_right.plot(kd, yg_kde, color=gcol, lw=1.1)
    ax_right.set_ylim(y_lim)
    ax_right.set_xlim(left=0)
    ax_right.axis("off")

    # Host title & Panel C letter aligned above top marginal
    ax_c_host = fig.add_subplot(gs_slot)
    ax_c_host.set_facecolor("none")
    ax_c_host.axis("off")
    ax_c_host.set_title("Lesion Volume and Aphasia Severity", fontsize=10.5, fontweight="bold", color=TITLE_INK, pad=10)
    ax_c_host.text(-0.12, 1.045, "C", transform=ax_c_host.transAxes,
                   fontsize=13, fontweight="bold", ha="left", va="bottom", color=TITLE_INK)
    print(f"  [Panel C] Spearman rho = {r_sp:.3f}, P = {p_sp:.2e} | Bounded log-fit max = {y_pred.max():.1f} (<=100)")


# =============================================================================
# PANEL D: Horizontal Raincloud Plot (Yeo 7 Cortical Network Damage Profile)
# =============================================================================
def draw_panel_d(fig, gs_slot, roi_lh):
    ax_d = fig.add_subplot(gs_slot)

    # Readable names + soft desaturated academic Yeo-7 palette
    net_meta = {
        "SalVentAttn": ("Salience / VentAttn", "#B84A62"),
        "SomMot": ("Somatomotor", "#4A7BA7"),
        "Cont": ("Control", "#C98A3A"),
        "Default": ("Default Mode", "#C05A4B"),
        "DorsAttn": ("Dorsal Attention", "#3F886C"),
        "Limbic": ("Limbic", "#9B956B"),
        "Vis": ("Visual", "#7A6393"),
    }

    # Sort networks by median lesion incidence descending (highest at top!)
    med_series = roi_lh.groupby("yeo7_network")["incidence_5pct"].median().sort_values(ascending=False)
    net_sorted_top_to_bot = list(med_series.index)
    # Reverse for matplotlib y=0 (bottom) to y=6 (top)
    net_bot_to_top = list(reversed(net_sorted_top_to_bot))

    rng = np.random.default_rng(123)
    y_labels = []
    for i, nt in enumerate(net_bot_to_top):
        disp_nm, col = net_meta[nt]
        y_labels.append(disp_nm)
        vals = roi_lh.loc[roi_lh["yeo7_network"] == nt, "incidence_5pct"].to_numpy(dtype=np.float64) * 100.0
        q25, med, q75 = np.percentile(vals, [25, 50, 75])

        # 1) Upper half-KDE cloud
        kde = gaussian_kde(vals, bw_method="scott")
        x_lo = max(0.0, float(vals.min()) - 4.0)
        x_hi = min(78.0, float(vals.max()) + 4.0)
        x_grid = np.linspace(x_lo, x_hi, 160)
        dens = kde(x_grid)
        dens_h = (dens / max(float(dens.max()), 1e-12)) * 0.38
        y_base = i + 0.05
        ax_d.fill_between(
            x_grid, y_base, y_base + dens_h,
            facecolor=col, alpha=0.34, edgecolor=col, linewidth=0.85, zorder=2
        )

        # 2) Horizontal IQR bar + white-filled median diamond
        ax_d.plot([q25, q75], [i - 0.02, i - 0.02], color=col, lw=2.3, solid_capstyle="round", zorder=4)
        ax_d.plot(
            med, i - 0.02, marker="D", markersize=5.4,
            markerfacecolor="#FFFFFF", markeredgecolor=col, markeredgewidth=1.35, zorder=5
        )

        # 3) Lower individual parcel rain dots
        yj = np.full(len(vals), i - 0.19) + rng.uniform(-0.075, 0.075, len(vals))
        ax_d.scatter(
            vals, yj, s=16, color=col, alpha=0.78,
            edgecolors="#FFFFFF", linewidths=0.35, zorder=3
        )

    # Subtle 5% minimum coverage threshold line
    ax_d.axvline(5.0, color="#8E97A4", ls="--", lw=0.85, alpha=0.85, zorder=1)
    ax_d.text(5.8, -0.74, "5% threshold", fontsize=7.6, color="#666E78", ha="left", va="bottom", style="italic")

    ax_d.set_yticks(range(len(net_bot_to_top)))
    ax_d.set_yticklabels(y_labels, fontsize=8.3)
    ax_d.set_xlim(-1.0, 76.0)
    ax_d.set_ylim(-0.84, 6.65)
    ax_d.set_xticks([0, 10, 20, 30, 40, 50, 60, 70])
    ax_d.set_xlabel("Parcel Lesion Incidence (%)", fontsize=9.2)
    ax_d.set_title("Cortical Network Damage Profile", fontsize=10.5, fontweight="bold", color=TITLE_INK, pad=10)
    ax_d.text(-0.26, 1.045, "D", transform=ax_d.transAxes,
              fontsize=13, fontweight="bold", ha="left", va="bottom", color=TITLE_INK)
    print(f"  [Panel D] Horizontal Yeo-7 rainclouds sorted by median: {net_sorted_top_to_bot}")


def main():
    print("================================================================================")
    print("Redesigning Figure 1 (Nature Neuroscience / Brain Style, N = 220)")
    print("================================================================================")

    cohort = pd.read_csv(COHORT_CSV)
    roi_lh = pd.read_csv(RLSM_ROI_CSV)
    assert len(cohort) == 220, f"Expected N=220, got {len(cohort)}"

    cohort["grp"] = np.where(
        cohort["is_nonfluent"] == 1.0, "Non-Fluent",
        np.where(cohort["is_nonfluent"] == 0.0, "Fluent", "Non-Aphasic")
    )
    cohort["wab_clean"] = cohort["wab_type"].fillna("Non-Aphasic").replace({
        "None": "Non-Aphasic",
        "TranscorticalMotor": "TCM",
    })

    fig = plt.figure(figsize=(14.2, 9.6), facecolor="#FFFFFF")
    # Precision GridSpec for balanced visual weight across all 4 panels
    gs_tl = gridspec.GridSpec(1, 1, left=0.040, right=0.495, top=0.935, bottom=0.540)
    gs_tr = gridspec.GridSpec(1, 1, left=0.565, right=0.975, top=0.935, bottom=0.540)
    gs_bl = gridspec.GridSpec(1, 1, left=0.070, right=0.495, top=0.440, bottom=0.075)
    gs_br = gridspec.GridSpec(1, 1, left=0.615, right=0.975, top=0.440, bottom=0.075)

    draw_panel_a(fig, gs_tl[0, 0])
    draw_panel_b(fig, gs_tr[0, 0], cohort)
    draw_panel_c(fig, gs_bl[0, 0], cohort)
    draw_panel_d(fig, gs_br[0, 0], roi_lh)

    fig.savefig(OUT_PDF, dpi=600, facecolor="#FFFFFF", edgecolor="none")
    fig.savefig(OUT_PNG, dpi=600, facecolor="#FFFFFF", edgecolor="none")
    plt.close(fig)

    with Image.open(OUT_PNG) as im:
        w_px, h_px = im.size
        dpi = im.info.get("dpi", (0, 0))

    print("\n================================================================================")
    print("EXPORT COMPLETE (Figure 1 Nature Neuroscience / Brain Style):")
    print(f"  PNG : {OUT_PNG} ({os.path.getsize(OUT_PNG)/1024:.1f} KB | {w_px}x{h_px} px | DPI={dpi})")
    print(f"  PDF : {OUT_PDF} ({os.path.getsize(OUT_PDF)/1024:.1f} KB | pdf.fonttype=42)")
    print("================================================================================")


if __name__ == "__main__":
    main()
