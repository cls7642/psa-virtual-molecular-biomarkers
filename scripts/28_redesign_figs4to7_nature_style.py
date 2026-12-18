#!/usr/bin/env python3
"""
28_redesign_figs4to7_nature_style.py

Nature Neuroscience / Brain publication-grade redesign of Figures 4, 5, 6, and 7,
strictly unified with Figures 1-3 (scripts 25-27). Every statistic is read directly
from local CSV outputs (or deterministically computed with exact canonical seeds of
script 22). No values are modified or fabricated.

Exports 600 dpi PNG + editable vector PDF (pdf.fonttype=42) to:
  $PSA_PROJECT_DIR\outputs\figures_final_7main_600dpi\
    - Fig4_Multiscale_Cortical_Architecture.{png,pdf}
    - Fig5_PET_Receptor_Neuropharmacology.{png,pdf}
    - Fig6_Individual_Biomarkers_CV_Pharmacotherapy.{png,pdf}
    - Fig7_Transcriptomics_GWAS_Cells_LODO.{png,pdf}
"""

import os
import re
import time
import textwrap
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, t as student_t
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, roc_curve
from statsmodels.stats.multitest import multipletests
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

# =============================================================================
# GLOBAL NATURE NEUROSCIENCE / BRAIN DESIGN SYSTEM (ALIGNED WITH FIGS 1-3)
# =============================================================================
INK = "#222222"
TITLE_INK = "#111111"
MINUS = "\u2212"

C_RED = "#B83B32"       # Fluency / Non-Fluent / Highlight
C_BLUE = "#235784"      # Severity / Fluent / Main Blue
C_TEAL = "#2B7A78"      # Right Hemisphere / Serotonergic / Molecular
C_OCHRE = "#C67D2B"     # Dopaminergic / Endothelial
C_PURPLE = "#6C4675"    # Glutamatergic / BigBrain
C_GRAY = "#8D99AE"      # Control / Neutral
C_ZEBRA = "#F8FAFC"     # Zebra row background
C_DIV = "#CBD5E1"       # Subtle vertical/horizontal divider
C_GRID = "#EEF2F6"      # Subtle reference grid
C_CTRL_LH = "#8CA3B8"   # Desaturated MCA Control LH
C_CTRL_RH = "#8BB3AF"   # Desaturated MCA Control RH

YEO7_SOFT = {
    "SalVentAttn": ("Salience", "#B84A62"),
    "SomMot": ("Somatomotor", "#C98A3A"),
    "Cont": ("Control", "#4A7BA7"),
    "Default": ("Default Mode", "#235784"),
    "DorsAttn": ("Dorsal Attn", "#3F886C"),
    "Limbic": ("Limbic", "#9B956B"),
    "Vis": ("Visual", "#8D99AE"),
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": True,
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
OUT_V2_DIR = os.path.join(BASE_DIR, "outputs", "upgrade_v2")
OUT_V3_DIR = os.path.join(BASE_DIR, "outputs", "expansion_v3")
OUT_FIN_DIR = os.path.join(BASE_DIR, "outputs", "final_tables")
STRESS_DIR = os.path.join(BASE_DIR, "outputs", "stress_test")
OUT_FIG_DIR = os.path.join(BASE_DIR, "outputs", "figures_final_7main_600dpi")
os.makedirs(OUT_FIG_DIR, exist_ok=True)

SCHAEFER_INFO_CSV = os.path.join(BASE_DIR, "ref_data", "atlas", "schaefer200_info.csv")
COHORT_CSV = os.path.join(BASE_DIR, "outputs", "lsm", "arc_qc_cohort.csv")
RLSM_ROI_CSV = os.path.join(BASE_DIR, "outputs", "lsm", "rlsm_lh100_results.csv")
RIDGE_CSV = os.path.join(BASE_DIR, "outputs", "diagnostics", "ridge_rlsm_lh89_maps.csv")
LH_META_CSV = os.path.join(BASE_DIR, "outputs", "spatial_nulls", "schaefer200_LH100_metadata.csv")
CONN_FC_NPY = os.path.join(BASE_DIR, "ref_data", "connectome", "enigma_hcp_fc_schaefer200.npy")
SPATIAL_NPZ = os.path.join(BASE_DIR, "outputs", "spatial_nulls", "lh100_spatial_null_basis.npz")
AHBA_LH_CSV = os.path.join(BASE_DIR, "outputs", "ahba_schaefer200_LH100.csv")
AHBA_COUNTS_CSV = os.path.join(BASE_DIR, "outputs", "ahba_schaefer200_sample_counts.csv")
CELLTYPE_CSV = os.path.join(BASE_DIR, "ref_data", "gene_sets", "celltypes_7class_AHBA15633.csv")
GWAS_MERGED_CSV = os.path.join(BASE_DIR, "outputs", "gwas_genes", "gwas_gene_scores_AHBA15633_merged.csv")


# =============================================================================
# SHARED HELPERS
# =============================================================================
def fmt_num(val, digits=2, signed=False):
    """Format number with typographic minus sign (\u2212)."""
    s = f"{val:+.{digits}f}" if signed else f"{val:.{digits}f}"
    return s.replace("-", MINUS)


def p_stars(p):
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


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


def ols_with_ci(x, y, n_grid=100):
    n_obs = len(x)
    slope, intercept = np.polyfit(x, y, 1)
    xs = np.linspace(float(x.min()), float(x.max()), n_grid)
    ys_hat = slope * xs + intercept
    y_fit = slope * x + intercept
    s_err = np.sqrt(np.sum((y - y_fit) ** 2) / (n_obs - 2))
    xm = float(np.mean(x))
    sxx = float(np.sum((x - xm) ** 2))
    t_crit = float(student_t.ppf(0.975, df=n_obs - 2))
    ci = t_crit * s_err * np.sqrt(1.0 / n_obs + ((xs - xm) ** 2) / sxx)
    return xs, ys_hat, ci


def load_fc_mca_residuals_and_g1():
    cohort = pd.read_csv(COHORT_CSV)
    info200 = pd.read_csv(SCHAEFER_INFO_CSV).sort_values("id").reset_index(drop=True)
    d200 = pd.read_csv(os.path.join(OUT_V2_DIR, "wholebrain200_disconnectome_maps.csv"))
    lesion_200 = pd.read_csv(
        os.path.join(OUT_V2_DIR, "arc_schaefer200_lesion_load.csv"), index_col=0
    ).reindex(cohort["participant_id"]).to_numpy(dtype=np.float64)
    fc_200 = np.load(CONN_FC_NPY)

    fc_pos = np.maximum(fc_200, 0.0)
    np.fill_diagonal(fc_pos, 0.0)
    fc_norm = fc_pos / np.maximum(fc_pos.sum(axis=0, keepdims=True), 1e-8)
    fc_mca = lesion_200.mean(axis=0) @ fc_norm
    fc_sev = d200["FC_LNM_sev_fulladj (200)"].to_numpy(dtype=np.float64)
    fc_nf = d200["FC_LNM_nf_fulladj (200)"].to_numpy(dtype=np.float64)
    fc_sev_res = residualize_1d(fc_sev, fc_mca[:, None])
    fc_nf_res = residualize_1d(fc_nf, fc_mca[:, None])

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

    return info200, fc_mca, fc_sev, fc_nf, fc_sev_res, fc_nf_res, fc_g1


def save_pub_fig(fig, stem):
    png_p = os.path.join(OUT_FIG_DIR, f"{stem}.png")
    pdf_p = os.path.join(OUT_FIG_DIR, f"{stem}.pdf")
    fig.savefig(png_p, dpi=600, bbox_inches="tight", pad_inches=0.14, facecolor="#FFFFFF")
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.14, facecolor="#FFFFFF")
    plt.close(fig)
    with Image.open(png_p) as im:
        w, h = im.size
        dpi = im.info.get("dpi", (0, 0))
    print(f"  [SAVED] {stem}.png ({os.path.getsize(png_p)/1024:.1f} KB | {w}x{h} px | DPI={dpi[0]:.0f}) & .pdf ({os.path.getsize(pdf_p)/1024:.1f} KB)", flush=True)


# =============================================================================
# FIGURE 4: Multi-Scale Cortical Architecture
# =============================================================================
def build_figure4():
    print("\n================ [1/4] Redesigning Figure 4 (Nature/Brain Style) ================", flush=True)
    info200, _, _, _, _, fc_nf_res, fc_g1 = load_fc_mca_residuals_and_g1()
    hier_df = pd.read_csv(os.path.join(OUT_V3_DIR, "bilateral_G1_and_bigbrain_decoding.csv"))
    meg_sev = pd.read_csv(os.path.join(OUT_V3_DIR, "meg6_FC_Sev_residMCA_LH50.csv"))
    meg_nf = pd.read_csv(os.path.join(OUT_V3_DIR, "meg6_FC_NF_residMCA_LH50.csv"))
    ns_nf = pd.read_csv(os.path.join(OUT_V3_DIR, "neurosynth123_FC_NF_residMCA_LH50.csv"))

    fig = plt.figure(figsize=(14.4, 9.8), facecolor="#FFFFFF")
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 1.08], width_ratios=[1.08, 1.0], hspace=0.38, wspace=0.30)

    # --- Panel A: Fluency Disconnection and Cortical Hierarchy ---
    ax_a = fig.add_subplot(gs[0, 0])
    lh_info = info200.iloc[:100].copy()
    lh_info["yeo7"] = lh_info["label"].apply(lambda s: s.split("_")[2])
    x_g1 = zscore_1d(fc_g1[:100])
    y_flu = zscore_1d(fc_nf_res[:100])
    rv_g1, _ = pearsonr(x_g1, y_flu)
    row_g1 = hier_df[(hier_df["hemi"] == "LH-100") & (hier_df["map"] == "FC_NF_residMCA") & (hier_df["axis"] == "HCP_FuncGrad_G1")].iloc[0]

    for nt in ["Default", "Cont", "Limbic", "SalVentAttn", "SomMot", "DorsAttn", "Vis"]:
        disp_nm, col = YEO7_SOFT[nt]
        m_nt = (lh_info["yeo7"] == nt).to_numpy()
        ax_a.scatter(x_g1[m_nt], y_flu[m_nt], s=32, alpha=0.86, color=col, edgecolors="#FFFFFF", lw=0.45, label=disp_nm, zorder=3)

    xs, ys_hat, ci = ols_with_ci(x_g1, y_flu)
    ax_a.fill_between(xs, ys_hat - ci, ys_hat + ci, color=INK, alpha=0.12, edgecolor="none", zorder=2)
    ax_a.plot(xs, ys_hat, color=INK, lw=1.4, ls="--", zorder=4)

    ax_a.text(
        0.04, 0.08,
        f"$\\mathit{{r}}$ = {fmt_num(rv_g1, 3)}\n$\\mathit{{Z}}_{{\\mathrm{{MSR}}}}$ = {fmt_num(row_g1['z_sp'], 2)}\n$\\mathit{{P}}_{{\\mathrm{{MSR}}}}$ = {row_g1['p_sp']:.4f}",
        transform=ax_a.transAxes, ha="left", va="bottom", fontsize=8.1, fontweight="bold", color=INK
    )

    x_pad = 0.08 * (float(x_g1.max()) - float(x_g1.min()))
    y_pad = 0.08 * (float(y_flu.max()) - float(y_flu.min()))
    ax_a.set_xlim(float(x_g1.min()) - x_pad, float(x_g1.max()) + x_pad)
    ax_a.set_ylim(float(y_flu.min()) - y_pad - 0.18, float(y_flu.max()) + y_pad)
    ax_a.text(0.02, -0.155, "Unimodal", transform=ax_a.transAxes, ha="left", va="top", fontsize=7.6, color="#666E78", style="italic")
    ax_a.text(0.98, -0.155, "Transmodal", transform=ax_a.transAxes, ha="right", va="top", fontsize=7.6, color="#666E78", style="italic")
    ax_a.set_xlabel("Principal Functional Gradient G1")
    ax_a.set_ylabel("MCA-Adjusted Fluency FC-LNM")
    ax_a.set_title("Fluency Disconnection and Cortical Hierarchy", pad=10, color=TITLE_INK)
    ax_a.legend(loc="upper right", ncol=2, frameon=False, fontsize=7.4, handletextpad=0.3, columnspacing=0.8, labelspacing=0.3)
    ax_a.text(-0.12, 1.06, "A", transform=ax_a.transAxes, fontsize=13, fontweight="bold", ha="left", va="bottom", color=TITLE_INK)

    # --- Panel B: Functional and Histological Gradients ---
    ax_b = fig.add_subplot(gs[0, 1])
    b_specs = [
        ("MCA Control\nLH", "LH-100", "FC_MCA_NegCtrl", "HCP_FuncGrad_G1", C_GRAY),
        ("Severity\nLH", "LH-100", "FC_Sev_residMCA", "HCP_FuncGrad_G1", C_BLUE),
        ("Fluency\nLH", "LH-100", "FC_NF_residMCA", "HCP_FuncGrad_G1", C_RED),
        ("Fluency\nRH", "RH-100", "FC_NF_residMCA", "HCP_FuncGrad_G1", C_TEAL),
        ("MCA Control\nLH", "LH-100", "FC_MCA_NegCtrl", "BigBrain_Histology_G1", "#B0BAC5"),
        ("Fluency\nLH", "LH-100", "FC_NF_residMCA", "BigBrain_Histology_G1", C_PURPLE),
    ]
    rs_b, ps_b, cols_b, lbls_b = [], [], [], []
    for lb, hm, mp, ax_nm, col in b_specs:
        row = hier_df[(hier_df["hemi"] == hm) & (hier_df["map"] == mp) & (hier_df["axis"] == ax_nm)].iloc[0]
        rs_b.append(float(row["r"]))
        ps_b.append(float(row["p_sp"]))
        cols_b.append(col)
        lbls_b.append(lb)

    xb = np.arange(len(lbls_b))
    ax_b.bar(xb, rs_b, width=0.52, color=cols_b, alpha=0.90, edgecolor="none", zorder=2)
    ax_b.axhline(0.0, color=INK, lw=0.8, zorder=3)
    ax_b.axvline(3.5, color=C_DIV, ls="--", lw=0.9, zorder=1)
    ax_b.text(1.5, 0.055, "Functional Gradient G1", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=INK)
    ax_b.text(4.5, 0.055, "BigBrain Histology", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=INK)

    for i, (rv, pv) in enumerate(zip(rs_b, ps_b)):
        st = p_stars(pv) if pv < 0.05 else "ns"
        ax_b.text(i, rv - 0.025, f"{fmt_num(rv, 2)}\n{st}", ha="center", va="top", fontsize=7.8,
                  fontweight="bold" if pv < 0.05 else "normal", color=INK if pv < 0.05 else "#7D8590")
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(lbls_b, fontsize=7.8)
    ax_b.set_xlim(-0.55, 5.55)
    ax_b.set_ylim(-0.98, 0.16)
    ax_b.set_ylabel(r"Spatial Correlation $\mathit{r}$")
    ax_b.set_title("Functional and Histological Gradients", pad=10, color=TITLE_INK)
    ax_b.text(-0.15, 1.06, "B", transform=ax_b.transAxes, fontsize=13, fontweight="bold", ha="left", va="bottom", color=TITLE_INK)

    # --- Panel C: Neurosynth Cognitive Decoding (Bidirectional Lollipop + Zebra) ---
    ax_c = fig.add_subplot(gs[1, 0])
    sig_ns = ns_nf[ns_nf["fdr_sp"] < 0.05].copy()
    top_pos = sig_ns[sig_ns["r"] > 0].nlargest(7, "z_sp")
    top_neg = sig_ns[sig_ns["r"] < 0].nsmallest(7, "z_sp")
    ns_show = pd.concat([top_neg, top_pos], ignore_index=True).sort_values("z_sp", ascending=True).reset_index(drop=True)
    yc = np.arange(len(ns_show))

    for i in range(len(ns_show)):
        if i % 2 == 1:
            ax_c.axhspan(i - 0.48, i + 0.48, color=C_ZEBRA, edgecolor="none", zorder=0)
    ax_c.axvline(0.0, color=INK, lw=0.8, zorder=1)

    for i, r in ns_show.iterrows():
        zv, rv = float(r["z_sp"]), float(r["r"])
        col = C_RED if zv > 0 else C_BLUE
        ax_c.plot([0.0, zv], [i, i], color=col, lw=2.1, solid_capstyle="round", zorder=2)
        ax_c.plot(zv, i, marker="o", ms=6.2, mfc=col, mec="#FFFFFF", mew=0.65, zorder=3)
        if zv >= 0:
            ax_c.text(zv + 0.16, i, rf"$\mathit{{r}}$ = {fmt_num(rv, 2, signed=True)}", va="center", ha="left", fontsize=7.4, color=C_RED, fontweight="bold")
        else:
            ax_c.text(zv - 0.16, i, rf"$\mathit{{r}}$ = {fmt_num(rv, 2)}", va="center", ha="right", fontsize=7.4, color=C_BLUE, fontweight="bold")

    ax_c.text(-0.20, 13.70, "Fluent-Weighted", ha="right", va="bottom", fontsize=8.0, fontweight="bold", color=C_BLUE)
    ax_c.text(0.20, 13.70, "Non-Fluent-Weighted", ha="left", va="bottom", fontsize=8.0, fontweight="bold", color=C_RED)
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([str(t).replace("_", " ").title() for t in ns_show["term"]], fontsize=7.8)
    ax_c.set_xlim(-4.85, 4.45)
    ax_c.set_ylim(-0.65, 14.35)
    ax_c.set_xlabel(r"Spatial-Null Enrichment $\mathit{Z}$")
    ax_c.set_title("Neurosynth Cognitive Decoding", pad=10, color=TITLE_INK)
    ax_c.text(-0.28, 1.05, "C", transform=ax_c.transAxes, fontsize=13, fontweight="bold", ha="left", va="bottom", color=TITLE_INK)

    # --- Panel D: MEG Electrophysiological Decoding ---
    ax_d = fig.add_subplot(gs[1, 1])
    bands = ["Delta", "Theta", "Alpha", "Beta", "Low_Gamma", "High_Gamma"]
    band_lbls = [
        "Delta\n2–4 Hz", "Theta\n5–7 Hz", "Alpha\n8–12 Hz",
        "Beta\n15–29 Hz", "Low-\u03b3\n30–59 Hz", "High-\u03b3\n60–90 Hz"
    ]
    ms = meg_sev.set_index("band").reindex(bands)
    mn = meg_nf.set_index("band").reindex(bands)
    xd = np.arange(len(bands))
    w = 0.34
    ax_d.grid(axis="y", color=C_GRID, ls="-", lw=0.7, zorder=0)
    ax_d.set_axisbelow(True)
    ax_d.bar(xd - w / 2, ms["r"], width=w, color=C_BLUE, alpha=0.90, edgecolor="none", label="Severity FC-LNM", zorder=2)
    ax_d.bar(xd + w / 2, mn["r"], width=w, color=C_RED, alpha=0.90, edgecolor="none", label="Fluency FC-LNM", zorder=2)
    ax_d.axhline(0.0, color=INK, lw=0.8, zorder=3)

    for i, b_nm in enumerate(bands):
        rs_v, fs_v = float(ms.loc[b_nm, "r"]), float(ms.loc[b_nm, "fdr_sp"])
        rn_v, fn_v = float(mn.loc[b_nm, "r"]), float(mn.loc[b_nm, "fdr_sp"])
        if fs_v < 0.05:
            ax_d.text(i - w / 2, rs_v + (0.025 if rs_v >= 0 else -0.03), f"{fmt_num(rs_v, 2, signed=True)}*",
                      ha="center", va="bottom" if rs_v >= 0 else "top", fontsize=7.6, color=C_BLUE, fontweight="bold")
        if fn_v < 0.05:
            ax_d.text(i + w / 2, rn_v + (0.025 if rn_v >= 0 else -0.03), f"{fmt_num(rn_v, 2, signed=True)}*",
                      ha="center", va="bottom" if rn_v >= 0 else "top", fontsize=7.6, color=C_RED, fontweight="bold")

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(band_lbls, fontsize=7.8)
    ax_d.set_ylim(-0.68, 0.56)
    ax_d.set_ylabel(r"MEG Power Spatial Correlation $\mathit{r}$")
    ax_d.set_title("MEG Electrophysiological Decoding", pad=10, color=TITLE_INK)
    ax_d.legend(loc="upper right", frameon=False, fontsize=7.8, handletextpad=0.4)
    ax_d.text(-0.15, 1.05, "D", transform=ax_d.transAxes, fontsize=13, fontweight="bold", ha="left", va="bottom", color=TITLE_INK)

    save_pub_fig(fig, "Fig4_Multiscale_Cortical_Architecture")


# =============================================================================
# FIGURE 5: 19 PET Neurotransmitter Receptors & Shapley Dominance
# =============================================================================
def build_figure5():
    print("\n================ [2/4] Redesigning Figure 5 (Nature/Brain Style) ================", flush=True)
    val_df = pd.read_csv(os.path.join(OUT_V2_DIR, "strict_hemispheric_receptor_validation.csv")).set_index("map_name")
    dom_sys_sev = pd.read_csv(os.path.join(OUT_FIN_DIR, "dominance_systems_FC_Sev_residMCA_LH100.csv"))
    dom_sys_nf = pd.read_csv(os.path.join(OUT_FIN_DIR, "dominance_systems_FC_NF_residMCA_LH100.csv"))
    rec_df = pd.read_csv(os.path.join(OUT_V2_DIR, "hansen19_receptors_schaefer200_aligned.csv"), index_col=0)
    rec_names = list(rec_df.columns)

    rec_sev_lh_stats = pd.read_csv(os.path.join(OUT_V2_DIR, "strict_rec_FC_Sev_residMCA_LH_100_.csv")).set_index("receptor")
    rec_nf_lh_stats = pd.read_csv(os.path.join(OUT_V2_DIR, "strict_rec_FC_NF_residMCA_LH_100_.csv")).set_index("receptor")

    _, _, _, _, fc_sev_res, fc_nf_res, _ = load_fc_mca_residuals_and_g1()
    fc_sev_res_lh = zscore_1d(fc_sev_res[:100])
    fc_nf_res_lh = zscore_1d(fc_nf_res[:100])
    rec_lh = rec_df.iloc[:100].copy()

    hmap_specs = [
        ("Severity\nLH", "FC_Sev_fulladj (LH-100)"),
        ("Severity\nRH", "FC_Sev_fulladj (RH-100)"),
        ("Sev. MCA-Adj\nLH", "FC_Sev_residMCA (LH-100)"),
        ("Sev. MCA-Adj\nRH", "FC_Sev_residMCA (RH-100)"),
        ("Flu. MCA-Adj\nLH", "FC_NF_residMCA (LH-100)"),
        ("Flu. MCA-Adj\nRH", "FC_NF_residMCA (RH-100)"),
    ]
    R_mat = np.zeros((len(rec_names), len(hmap_specs)))
    P_mat = np.ones((len(rec_names), len(hmap_specs)))
    F_mat = np.ones((len(rec_names), len(hmap_specs)))
    for c_i, (_, mnm) in enumerate(hmap_specs):
        safe = re.sub(r"[^A-Za-z0-9_]+", "_", mnm)
        tdf = pd.read_csv(os.path.join(OUT_V2_DIR, f"strict_rec_{safe}.csv")).set_index("receptor").reindex(rec_names)
        R_mat[:, c_i] = tdf["r_obs"].to_numpy()
        P_mat[:, c_i] = tdf["p_sp"].to_numpy()
        F_mat[:, c_i] = tdf["fdr_sp"].to_numpy()

    ord_rec = np.argsort(np.mean(np.abs(R_mat[:, 2:]), axis=1))[::-1]
    R_mat, P_mat, F_mat = R_mat[ord_rec, :], P_mat[ord_rec, :], F_mat[ord_rec, :]
    rec_sorted = [rec_names[i] for i in ord_rec]

    fig = plt.figure(figsize=(14.4, 9.8), facecolor="#FFFFFF")
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 1.12], width_ratios=[1.06, 1.0], hspace=0.40, wspace=0.32)

    # --- Panel A: Hemispheric Receptor Variance Explained ---
    ax_a = fig.add_subplot(gs[0, 0])
    cats = [
        ("MCA\nControl", "FC_MCA_NegCtrl (LH-100)", "FC_MCA_NegCtrl (RH-100)"),
        ("Severity\nFull-Adj", "FC_Sev_fulladj (LH-100)", "FC_Sev_fulladj (RH-100)"),
        ("Severity\nMCA-Adj", "FC_Sev_residMCA (LH-100)", "FC_Sev_residMCA (RH-100)"),
        ("Fluency\nFull-Adj", "FC_NF_fulladj (LH-100)", "FC_NF_fulladj (RH-100)"),
        ("Fluency\nMCA-Adj", "FC_NF_residMCA (LH-100)", "FC_NF_residMCA (RH-100)"),
    ]
    x = np.arange(len(cats))
    w = 0.36
    lh_r2 = [val_df.loc[c[1], "R2%"] for c in cats]
    rh_r2 = [val_df.loc[c[2], "R2%"] for c in cats]
    lh_p = [val_df.loc[c[1], "R2_P_sp"] for c in cats]
    rh_p = [val_df.loc[c[2], "R2_P_sp"] for c in cats]

    ax_a.bar(x - w / 2, lh_r2, width=w, color=[C_CTRL_LH] + [C_BLUE] * 4, alpha=0.92, edgecolor="none")
    ax_a.bar(x + w / 2, rh_r2, width=w, color=[C_CTRL_RH] + [C_TEAL] * 4, alpha=0.92, edgecolor="none")
    ax_a.axvline(0.5, color=C_DIV, ls="--", lw=0.9)

    for i in range(len(cats)):
        lh_st = p_stars(lh_p[i]) if lh_p[i] < 0.05 else " ns"
        rh_st = p_stars(rh_p[i]) if rh_p[i] < 0.05 else " ns"
        lh_col = "#64748B" if (i == 0 or lh_p[i] >= 0.05) else C_BLUE
        rh_col = "#64748B" if (i == 0) else (C_TEAL if rh_p[i] < 0.05 else "#64748B")
        ax_a.text(i - w / 2 - 0.04, lh_r2[i] + 2.2, f"{lh_r2[i]:.1f}%{lh_st}", ha="center", va="bottom", fontsize=6.4,
                  color=lh_col, fontweight="bold" if (i > 0 and lh_p[i] < 0.05) else "normal")
        ax_a.text(i + w / 2 + 0.04, rh_r2[i] + 2.2, f"{rh_r2[i]:.1f}%{rh_st}", ha="center", va="bottom", fontsize=6.4,
                  color=rh_col, fontweight="bold" if (i > 0 and rh_p[i] < 0.05) else "normal")

    ax_a.set_xticks(x)
    ax_a.set_xticklabels([c[0] for c in cats], fontsize=7.8)
    ax_a.set_ylim(0, 90)
    ax_a.set_ylabel(r"Variance Explained $\mathit{R}^2$ (%)")
    ax_a.set_title("Hemispheric Receptor Variance Explained", pad=10, color=TITLE_INK)
    ax_a.legend(
        handles=[Patch(facecolor=C_BLUE, label="Left Hemisphere"), Patch(facecolor=C_TEAL, label="Right Hemisphere")],
        loc="upper right", frameon=False, fontsize=7.8
    )
    ax_a.text(-0.13, 1.06, "A", transform=ax_a.transAxes, fontsize=13, fontweight="bold", ha="left", va="bottom", color=TITLE_INK)

    # --- Panel B: Bilateral Receptor Alignment Profile ---
    ax_b = fig.add_subplot(gs[0, 1])
    im = ax_b.imshow(R_mat, aspect="auto", cmap="RdBu_r", vmin=-0.60, vmax=0.60)
    ax_b.set_yticks(np.arange(len(rec_sorted)))
    ax_b.set_yticklabels(rec_sorted, fontsize=7.4, fontweight="bold")
    ax_b.set_xticks(np.arange(len(hmap_specs)))
    ax_b.set_xticklabels([s[0] for s in hmap_specs], rotation=0, ha="center", fontsize=7.3)
    ax_b.set_xticks(np.arange(-0.5, len(hmap_specs), 1.0), minor=True)
    ax_b.set_yticks(np.arange(-0.5, len(rec_sorted), 1.0), minor=True)
    ax_b.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=0.6)
    ax_b.tick_params(which="minor", bottom=False, left=False)
    ax_b.axvline(1.5, color="#FFFFFF", lw=1.6, zorder=4)
    ax_b.axvline(3.5, color="#FFFFFF", lw=1.6, zorder=4)

    for r_i in range(R_mat.shape[0]):
        for c_i in range(R_mat.shape[1]):
            mark = "**" if F_mat[r_i, c_i] < 0.05 else ("*" if P_mat[r_i, c_i] < 0.05 else "")
            if mark:
                ax_b.text(c_i, r_i + 0.06, mark, ha="center", va="center",
                          color="#FFFFFF" if abs(R_mat[r_i, c_i]) > 0.30 else INK, fontsize=9.5, fontweight="bold", zorder=5)

    cbar = fig.colorbar(im, ax=ax_b, fraction=0.045, pad=0.03)
    cbar.set_label(r"Pearson $\mathit{r}$", fontsize=8.0)
    cbar.ax.tick_params(labelsize=7.4)
    ax_b.set_title("Bilateral Receptor Alignment Profile", pad=10, color=TITLE_INK)
    ax_b.text(-0.18, 1.06, "B", transform=ax_b.transAxes, fontsize=13, fontweight="bold", ha="left", va="bottom", color=TITLE_INK)

    # --- Panel C: Neurotransmitter System Dominance (Paired Lollipop + Zebra) ---
    ax_c = fig.add_subplot(gs[1, 0])
    sys_clean = {
        "Acetylcholine (ACh)": "Acetylcholine",
        "Serotonin (5-HT)": "Serotonin",
        "Dopamine (DA)": "Dopamine",
        "Norepinephrine (NE)": "Norepinephrine",
        "Opioid (MOR)": "Opioid",
        "Glutamate (Glu)": "Glutamate",
        "Cannabinoid (CB1)": "Cannabinoid",
        "GABA": "GABA",
        "Histamine (H3)": "Histamine",
    }
    sys_m = pd.merge(
        dom_sys_sev[["system", "rel_share_pct"]].rename(columns={"rel_share_pct": "sev_share"}),
        dom_sys_nf[["system", "rel_share_pct"]].rename(columns={"rel_share_pct": "nf_share"}),
        on="system"
    ).sort_values("sev_share", ascending=True).reset_index(drop=True)
    y_p = np.arange(len(sys_m))

    for i in range(len(sys_m)):
        if i % 2 == 1:
            ax_c.axhspan(i - 0.48, i + 0.48, color=C_ZEBRA, edgecolor="none", zorder=0)

    off = 0.16
    for i, r in sys_m.iterrows():
        sv, nv = float(r["sev_share"]), float(r["nf_share"])
        ax_c.plot([0.0, sv], [i + off, i + off], color=C_BLUE, lw=2.1, solid_capstyle="round", zorder=2)
        ax_c.plot(sv, i + off, marker="o", ms=6.0, mfc=C_BLUE, mec="#FFFFFF", mew=0.6, zorder=3)
        ax_c.text(sv + 0.9, i + off, f"{sv:.1f}%", va="center", ha="left", fontsize=7.6, color=INK)

        ax_c.plot([0.0, nv], [i - off, i - off], color=C_RED, lw=2.1, solid_capstyle="round", zorder=2)
        ax_c.plot(nv, i - off, marker="o", ms=6.0, mfc=C_RED, mec="#FFFFFF", mew=0.6, zorder=3)
        ax_c.text(nv + 0.9, i - off, f"{nv:.1f}%", va="center", ha="left", fontsize=7.6, color=INK)

    ax_c.set_yticks(y_p)
    ax_c.set_yticklabels([sys_clean.get(s, s) for s in sys_m["system"]], fontsize=8.0)
    ax_c.set_xlim(0.0, 38.5)
    ax_c.set_ylim(-0.6, len(sys_m) - 0.4)
    ax_c.set_xlabel("Relative Shapley Dominance (%)")
    ax_c.set_title("Neurotransmitter System Dominance", pad=10, color=TITLE_INK)
    ax_c.legend(
        handles=[
            Line2D([0], [0], color=C_BLUE, lw=2.1, marker="o", ms=5.8, mfc=C_BLUE, mec="#FFFFFF", mew=0.5, label="Severity FC-LNM"),
            Line2D([0], [0], color=C_RED, lw=2.1, marker="o", ms=5.8, mfc=C_RED, mec="#FFFFFF", mew=0.5, label="Fluency FC-LNM"),
        ],
        loc="lower right", frameon=False, fontsize=7.8, handletextpad=0.45
    )
    ax_c.text(-0.22, 1.05, "C", transform=ax_c.transAxes, fontsize=13, fontweight="bold", ha="left", va="bottom", color=TITLE_INK)

    # --- Panel D: Representative Receptor Correlations (2x2 Scatter, Clean Titles) ---
    ax_d_host = fig.add_subplot(gs[1, 1])
    ax_d_host.set_facecolor("none")
    ax_d_host.axis("off")
    ax_d_host.set_title("Representative Receptor Correlations", fontsize=10.5, fontweight="bold", pad=10, color=TITLE_INK)
    ax_d_host.text(-0.18, 1.05, "D", transform=ax_d_host.transAxes, fontsize=13, fontweight="bold", ha="left", va="bottom", color=TITLE_INK)

    gs_d_wrap = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 1], height_ratios=[0.06, 0.94], hspace=0.04)
    gs_d = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=gs_d_wrap[1, 0], hspace=0.58, wspace=0.40)

    scatter_specs = [
        ("5HTT", fc_sev_res_lh, "Severity FC-LNM", C_BLUE, rec_sev_lh_stats, (0.04, 0.96, "left", "top")),
        ("5HT2a", fc_sev_res_lh, "Severity FC-LNM", C_BLUE, rec_sev_lh_stats, (0.96, 0.96, "right", "top")),
        ("VAChT", fc_sev_res_lh, "Severity FC-LNM", C_BLUE, rec_sev_lh_stats, (0.04, 0.96, "left", "top")),
        ("NET", fc_nf_res_lh, "Fluency FC-LNM", C_RED, rec_nf_lh_stats, (0.96, 0.05, "right", "bottom")),
    ]
    for idx_s, (rname, yvec, ylbl, col, st_tbl, (tx, ty, tha, tva)) in enumerate(scatter_specs):
        ax_s = fig.add_subplot(gs_d[idx_s // 2, idx_s % 2])
        xvec = zscore_1d(rec_lh[rname].to_numpy(dtype=np.float64))
        rv = float(st_tbl.loc[rname, "r_obs"])
        p_msr = float(st_tbl.loc[rname, "p_sp"])

        ax_s.scatter(xvec, yvec, s=18, alpha=0.82, color=col, edgecolors="#FFFFFF", lw=0.35, zorder=3)
        xs, ys_hat, ci = ols_with_ci(xvec, yvec, n_grid=80)
        ax_s.fill_between(xs, ys_hat - ci, ys_hat + ci, color=col, alpha=0.18, edgecolor="none", zorder=2)
        ax_s.plot(xs, ys_hat, color=INK, lw=1.2, zorder=4)

        x_pad = 0.08 * (float(xvec.max()) - float(xvec.min()))
        y_span = float(yvec.max()) - float(yvec.min())
        ax_s.set_xlim(float(xvec.min()) - x_pad, float(xvec.max()) + x_pad)
        ax_s.set_ylim(float(yvec.min()) - 0.10 * y_span, float(yvec.max()) + 0.22 * y_span)

        ax_s.text(
            tx, ty,
            rf"$\mathit{{r}}$ = {fmt_num(rv, 2, signed=True)}" + "\n" + rf"$\mathit{{P}}_{{\mathrm{{MSR}}}}$ = {p_msr:.4f}",
            transform=ax_s.transAxes, ha=tha, va=tva, fontsize=6.9, fontweight="bold", color=INK
        )
        ax_s.set_xlabel(f"{rname} Density", fontsize=7.6)
        ax_s.set_ylabel(ylbl, fontsize=7.4)
        ax_s.set_title(rname, fontsize=8.8, fontweight="bold", pad=4, color=TITLE_INK)
        ax_s.tick_params(labelsize=7.0)

    save_pub_fig(fig, "Fig5_PET_Receptor_Neuropharmacology")


# =============================================================================
# FIGURE 6: Patient-Level Biomarkers, CV & Pharmacotherapy Stratification
# =============================================================================
def build_figure6():
    print("\n================ [3/4] Redesigning Figure 6 (Nature/Brain Style) ================", flush=True)
    cohort = pd.read_csv(COHORT_CSV)
    mol_assoc = pd.read_csv(os.path.join(OUT_V3_DIR, "patient_level_molecular_associations.csv"))
    mol_df = pd.read_csv(os.path.join(OUT_V3_DIR, "patient_level_molecular_biomarkers.csv"), index_col=0).reindex(cohort["participant_id"])
    xt_df = pd.read_csv(os.path.join(OUT_V2_DIR, "arc_xtract42_tract_load.csv"), index_col=0).reindex(cohort["participant_id"])
    lesion_200 = pd.read_csv(os.path.join(OUT_V2_DIR, "arc_schaefer200_lesion_load.csv"), index_col=0).reindex(cohort["participant_id"]).to_numpy(dtype=np.float64)
    roi_lh = pd.read_csv(RLSM_ROI_CSV).sort_values("id").reset_index(drop=True)

    pharma_mat = pd.read_csv(os.path.join(OUT_V3_DIR, "subtype_pharmacotherapy_vulnerability_matrix.csv"), index_col=0)
    pharma_omni = pd.read_csv(os.path.join(OUT_V3_DIR, "pharma_stratification_ancova_omnibus.csv")).set_index("target_axis")
    dom_pct = pd.read_csv(os.path.join(OUT_V3_DIR, "pharma_dominant_target_pct_by_subtype.csv"), index_col=0)

    # Exact leak-free 10-fold CV ROC curves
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
    cv_specs = [
        ("Demo + Volume", C_full, C_GRAY, "--", 1.6, 2),
        ("+ 21 Patient Molecular", np.column_stack([C_full, X_mol]), C_TEAL, "-.", 1.9, 3),
        ("+ XTRACT-27 Tracts", np.column_stack([C_full, X_xt]), C_BLUE, "-", 2.0, 4),
        ("+ XTRACT + Cortical", np.column_stack([C_full, X_xt, X_cort]), C_RED, "-", 2.3, 5),
    ]
    roc_list = []
    base_pr = None
    for lbl, Xm, col, ls, lw, zo in cv_specs:
        pr = cross_val_predict(clf, Xm[nf_mask], y_nf, cv=skf, method="predict_proba")[:, 1]
        auc_v = roc_auc_score(y_nf, pr)
        fpr, tpr, _ = roc_curve(y_nf, pr)
        if base_pr is None:
            base_pr = pr
            pv = np.nan
        else:
            _, pv = paired_perm_test(y_nf, base_pr, pr, roc_auc_score, n_perm=5000)
        roc_list.append((lbl, fpr, tpr, auc_v, pv, col, ls, lw, zo))

    fig = plt.figure(figsize=(14.4, 9.8), facecolor="#FFFFFF")
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 1.06], width_ratios=[1.08, 1.0], hspace=0.46, wspace=0.32)

    # --- Panel A: Patient-Level Molecular Biomarkers (Paired Lollipop + Zebra, No Colons) ---
    ax_a = fig.add_subplot(gs[0, 0])
    top_mol = mol_assoc.copy()
    top_mol["max_t"] = np.maximum(np.abs(top_mol["nf_t_fulladj"]), np.abs(top_mol["sev_t_fulladj"]))
    top_mol = top_mol.nlargest(10, "max_t").sort_values("nf_t_fulladj", ascending=True).reset_index(drop=True)
    ya = np.arange(len(top_mol))

    for i in range(len(top_mol)):
        if i % 2 == 1:
            ax_a.axhspan(i - 0.48, i + 0.48, color=C_ZEBRA, edgecolor="none", zorder=0)
    ax_a.axvline(0.0, color=INK, lw=0.8, zorder=1)

    off = 0.16
    for i, r in top_mol.iterrows():
        nt, nfdr = float(r["nf_t_fulladj"]), float(r["nf_fdr"])
        st = float(r["sev_t_fulladj"])
        ax_a.plot([0.0, nt], [i + off, i + off], color=C_RED, lw=2.0, solid_capstyle="round", zorder=2)
        ax_a.plot(nt, i + off, marker="o", ms=6.0, mfc=C_RED, mec="#FFFFFF", mew=0.6, zorder=3)
        if nfdr < 0.05:
            ax_a.text(nt + 0.16, i + off - 0.03, p_stars(nfdr), va="center", ha="left", fontsize=8.2, color=C_RED, fontweight="bold")

        ax_a.plot([0.0, st], [i - off, i - off], color=C_BLUE, lw=2.0, solid_capstyle="round", zorder=2)
        ax_a.plot(st, i - off, marker="o", ms=6.0, mfc=C_BLUE, mec="#FFFFFF", mew=0.6, zorder=3)

    clean_mol = [s.replace("Pat_FC_", "FC-LNM ").replace("Pat_Lesion_", "Lesion ") for s in top_mol["patient_biomarker"]]
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels(clean_mol, fontsize=7.9)
    ax_a.set_xlim(-1.35, 5.65)
    ax_a.set_ylim(-0.6, len(top_mol) - 0.4)
    ax_a.set_xlabel(r"Covariate-Adjusted $\mathit{t}$-Statistic")
    ax_a.set_title("Patient-Level Molecular Biomarkers", pad=10, color=TITLE_INK)
    ax_a.legend(
        handles=[
            Line2D([0], [0], color=C_RED, lw=2.0, marker="o", ms=5.8, mfc=C_RED, mec="#FFFFFF", mew=0.5, label="Non-Fluent vs. Fluent"),
            Line2D([0], [0], color=C_BLUE, lw=2.0, marker="o", ms=5.8, mfc=C_BLUE, mec="#FFFFFF", mew=0.5, label="Aphasia Severity"),
        ],
        loc="lower right", frameon=False, fontsize=7.6, handletextpad=0.45
    )
    ax_a.text(-0.24, 1.06, "A", transform=ax_a.transAxes, fontsize=13, fontweight="bold", ha="left", va="bottom", color=TITLE_INK)

    # --- Panel B: Cross-Validated Fluency Classification (Frameless Legend) ---
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.set_box_aspect(1.0)
    ax_b.grid(True, linestyle="--", linewidth=0.65, color="#E2E8F0", zorder=0)
    ax_b.set_axisbelow(True)
    for lbl, fpr, tpr, auc_v, pv, col, ls, lw, zo in roc_list:
        leg_lbl = f"{lbl} (AUC = {auc_v:.3f})" if np.isnan(pv) else rf"{lbl} (AUC = {auc_v:.3f}, $\mathit{{P}}$ = {pv:.3f})"
        ax_b.plot(fpr, tpr, color=col, ls=ls, lw=lw, label=leg_lbl, zorder=zo)
    ax_b.plot([0, 1], [0, 1], color="#A0AEC0", ls=":", lw=1.0, zorder=1)
    ax_b.set_xlim(0.0, 1.0)
    ax_b.set_ylim(0.0, 1.02)
    ax_b.set_xlabel("False Positive Rate")
    ax_b.set_ylabel("True Positive Rate")
    ax_b.set_title("Cross-Validated Fluency Classification", pad=10, color=TITLE_INK)
    ax_b.legend(loc="lower right", frameon=False, fontsize=7.1, handletextpad=0.45, labelspacing=0.35)
    ax_b.text(-0.18, 1.06, "B", transform=ax_b.transAxes, fontsize=13, fontweight="bold", ha="left", va="bottom", color=TITLE_INK)

    # --- Panel C: Subtype Pharmacotherapy Vulnerability ---
    ax_c = fig.add_subplot(gs[1, 0])
    drug_short_map = {
        "Cholinergic (Donepezil/Galantamine)": "Cholinergic",
        "Serotonergic (Fluoxetine/Escitalopram)": "Serotonergic",
        "Noradrenergic (Atomoxetine/Amphetamine)": "Noradrenergic",
        "Dopaminergic (Bromocriptine/Levodopa)": "Dopaminergic",
        "Glutamatergic (Memantine)": "Glutamatergic",
        "Neuro-Immune/Vascular Axis": "Neuro-Immune\n& Vascular",
    }
    cols_full = list(drug_short_map.keys())
    sub_order = ["Global", "Broca", "Conduction", "Wernicke", "Anomic", "Non-Aphasic"]
    Z_mat = pharma_mat.reindex(sub_order)[cols_full].to_numpy(dtype=np.float64)

    im = ax_c.imshow(Z_mat, aspect="auto", cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    ax_c.set_yticks(np.arange(len(sub_order)))
    ax_c.set_yticklabels(sub_order, fontsize=8.0, fontweight="bold")
    ax_c.set_xticks(np.arange(len(cols_full)))
    ax_c.set_xticklabels([drug_short_map[c] for c in cols_full], fontsize=7.4)
    ax_c.set_xticks(np.arange(-0.5, len(cols_full), 1.0), minor=True)
    ax_c.set_yticks(np.arange(-0.5, len(sub_order), 1.0), minor=True)
    ax_c.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=0.7)
    ax_c.tick_params(which="minor", bottom=False, left=False)
    ax_c.axvline(4.5, color="#FFFFFF", lw=2.2, zorder=4)
    ax_c.axhline(1.5, color="#FFFFFF", lw=2.2, zorder=4)
    ax_c.axhline(4.5, color="#FFFFFF", lw=2.2, zorder=4)

    for ci, c_full in enumerate(cols_full):
        st = p_stars(pharma_omni.loc[c_full, "ANCOVA6_FDR"])
        if st:
            ax_c.text(ci, -0.60, st, ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=INK, clip_on=False)
    for ri in range(Z_mat.shape[0]):
        for ci in range(Z_mat.shape[1]):
            v = Z_mat[ri, ci]
            ax_c.text(ci, ri, fmt_num(v, 2, signed=True), ha="center", va="center", fontsize=7.5,
                      fontweight="bold", color="#FFFFFF" if abs(v) > 0.45 else INK)

    cbar = fig.colorbar(im, ax=ax_c, fraction=0.042, pad=0.025)
    cbar.set_ticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    cbar.set_ticklabels([f"{MINUS}1.0", f"{MINUS}0.5", "0.0", "+0.5", "+1.0"])
    cbar.set_label("Mean Vulnerability Z-Score", fontsize=7.8)
    cbar.ax.tick_params(labelsize=7.2)
    ax_c.set_title("Subtype Pharmacotherapy Vulnerability", pad=34, color=TITLE_INK)
    ax_c.text(-0.18, 1.17, "C", transform=ax_c.transAxes, fontsize=13, fontweight="bold", ha="left", va="bottom", color=TITLE_INK)

    # --- Panel D: Dominant Pharmacotherapy Axis ---
    ax_d = fig.add_subplot(gs[1, 1])
    sub5 = ["Global", "Broca", "Conduction", "Wernicke", "Anomic"]
    d5_cols = [
        ("Cholinergic (Donepezil/Galantamine)", "Cholinergic", C_BLUE),
        ("Noradrenergic (Atomoxetine/Amphetamine)", "Noradrenergic", C_RED),
        ("Serotonergic (Fluoxetine/Escitalopram)", "Serotonergic", C_TEAL),
        ("Dopaminergic (Bromocriptine/Levodopa)", "Dopaminergic", C_OCHRE),
        ("Glutamatergic (Memantine)", "Glutamatergic", C_PURPLE),
    ]
    xd = np.arange(len(sub5))
    bottom = np.zeros(len(sub5))
    for col_full, short_nm, col_hex in d5_cols:
        vals = dom_pct.reindex(sub5)[col_full].to_numpy(dtype=np.float64)
        ax_d.bar(xd, vals, width=0.58, bottom=bottom, color=col_hex, alpha=0.92, edgecolor="#FFFFFF", lw=0.7, label=short_nm)
        for i, v in enumerate(vals):
            if v >= 11.0:
                ax_d.text(i, bottom[i] + v / 2.0, f"{v:.0f}%", ha="center", va="center", fontsize=7.4, color="#FFFFFF", fontweight="bold")
        bottom += vals

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(sub5, fontsize=8.0, fontweight="bold")
    ax_d.set_ylim(0, 100)
    ax_d.set_yticks([0, 20, 40, 60, 80, 100])
    ax_d.set_ylabel("Patients (%)")
    ax_d.set_title("Dominant Pharmacotherapy Axis", pad=34, color=TITLE_INK)
    ax_d.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False,
                fontsize=7.4, handlelength=1.2, columnspacing=1.0, labelspacing=0.35)
    ax_d.text(-0.15, 1.17, "D", transform=ax_d.transAxes, fontsize=13, fontweight="bold", ha="left", va="bottom", color=TITLE_INK)

    save_pub_fig(fig, "Fig6_Individual_Biomarkers_CV_Pharmacotherapy")


# =============================================================================
# FIGURE 7: AHBA Transcriptomics, GWAS, Cellular Specificity & 6-Donor LODO
# =============================================================================
def build_figure7():
    print("\n================ [4/4] Redesigning Figure 7 (Nature/Brain Style) ================", flush=True)
    _, _, _, _, fc_sev_res, _, _ = load_fc_mca_residuals_and_g1()
    fc_sev_res_lh = fc_sev_res[:100]

    ahba = pd.read_csv(AHBA_LH_CSV, index_col=0)
    ahba.index = ahba.index.astype(int)
    ahba = ahba.sort_index()
    X_ahba = zscore_cols(ahba.to_numpy(dtype=np.float64))
    genes = list(ahba.columns)
    gene_to_idx = {g: i for i, g in enumerate(genes)}

    sp = np.load(SPATIAL_NPZ)
    dist_lh = sp["dist_mm"].astype(np.float64)
    roi_ids_full = sp["roi_ids"].astype(int)
    rng = np.random.default_rng(2026)
    n_perm = 5000

    # 1) AHBA PLS1 & GWAS exact MSR alignment
    y_z = zscore_1d(fc_sev_res_lh)
    Y_null = generate_msr_nulls(y_z, dist_lh, n_perm, rng)
    r_obs = (X_ahba.T @ y_z) / 100.0
    R_null = (X_ahba.T @ Y_null) / 100.0

    w_obs = r_obs / np.linalg.norm(r_obs)
    t1_z = zscore_1d(X_ahba @ w_obs)
    pls1_r2 = float(np.corrcoef(t1_z, y_z)[0, 1]) ** 2
    W_null = R_null / np.maximum(np.linalg.norm(R_null, axis=0, keepdims=True), 1e-12)
    T1_null_z = zscore_cols(X_ahba @ W_null)
    pls1_r2_null = (np.sum(T1_null_z * Y_null, axis=0) / 100.0) ** 2
    p_pls1 = float((1 + np.sum(pls1_r2_null >= pls1_r2)) / (n_perm + 1))

    gwas_df = pd.read_csv(GWAS_MERGED_CSV).set_index("gene_symbol").reindex(genes).reset_index()
    gwas_rows = []
    for tkey, lbl in [
        ("UKB_292_1_aphasia", "UKB\nAphasia"),
        ("FG_R13_KRA_SPEECH", "FinnGen\nSpeech"),
        ("FG_R13_I9_SEQULAE", "FinnGen\nSequelae"),
        ("FG_R13_I9_STR", "FinnGen\nStroke"),
    ]:
        gz = pd.to_numeric(gwas_df[f"{tkey}_acat_z"], errors="coerce").to_numpy(dtype=np.float64)
        ns = pd.to_numeric(gwas_df[f"{tkey}_n_snps"], errors="coerce").to_numpy(dtype=np.float64)
        v = np.isfinite(gz) & np.isfinite(ns) & (ns > 0)
        C = np.log1p(ns[v])[:, None]
        g_res = zscore_1d(residualize_1d(gz[v], C))
        r_res = zscore_1d(residualize_1d(r_obs[v], C))
        Xc = np.column_stack([np.ones(int(v.sum())), C])
        Bn, _, _, _ = np.linalg.lstsq(Xc, R_null[v, :], rcond=None)
        R_res = zscore_cols(R_null[v, :] - Xc @ Bn)
        obs_pr = float(np.mean(g_res * r_res))
        null_pr = np.mean(g_res[:, None] * R_res, axis=0)
        z_pr = (obs_pr - float(np.mean(null_pr))) / max(float(np.std(null_pr)), 1e-12)
        p_pr = float((1 + np.sum(np.abs(null_pr - np.mean(null_pr)) >= abs(obs_pr - np.mean(null_pr)))) / (n_perm + 1))
        gwas_rows.append({"label": lbl, "z": z_pr, "p": p_pr})
    gwas_plot = pd.DataFrame(gwas_rows)

    # 2) 7 Cortical Cell-Type Profile (fixed-seed MSR nulls)
    roi = pd.read_csv(RLSM_ROI_CSV).sort_values("id").reset_index(drop=True)
    ridge_df = pd.read_csv(RIDGE_CSV).sort_values("id").reset_index(drop=True)
    lh_meta = pd.read_csv(LH_META_CSV).sort_values("id").reset_index(drop=True)
    cov_mask = roi["sufficient_coverage"].astype(bool)
    sub_roi = roi.loc[cov_mask].reset_index(drop=True)
    sub_meta = lh_meta.loc[lh_meta["id"].isin(sub_roi["id"])].sort_values("id").reset_index(drop=True)
    valid_ids = sub_roi["id"].to_numpy(dtype=np.int32)
    id_to_pos = {int(rid): i for i, rid in enumerate(roi_ids_full)}
    pos89 = [id_to_pos[int(rid)] for rid in valid_ids]
    dist89 = dist_lh[np.ix_(pos89, pos89)]
    X_ahba89 = zscore_cols(ahba.loc[valid_ids].to_numpy(dtype=np.float64))

    ct_df = pd.read_csv(CELLTYPE_CSV)
    ct_df = ct_df[ct_df["in_ahba_15633"].astype(bool)]
    cell_idxs = {ct: np.array([gene_to_idx[g] for g in gdf["gene_symbol"] if g in gene_to_idx], dtype=int)
                 for ct, gdf in ct_df.groupby("cell_type")}

    df_c = pd.read_csv(AHBA_COUNTS_CSV, index_col=0)
    df_c.index = df_c.index.astype(int)
    ahba_cnt = np.log1p(df_c.apply(pd.to_numeric, errors="coerce").fillna(0.0).sum(axis=1).reindex(valid_ids).fillna(0.0).to_numpy())
    conf_mat = np.column_stack([sub_roi["incidence_5pct"].to_numpy(), sub_meta["mni_y"].to_numpy(), sub_meta["volume_ml"].to_numpy(), ahba_cnt])

    ct_order = ["Micro", "Endo", "Oligo", "OPC", "Astro", "Neuro-In", "Neuro-Ex"]
    ct_disp = ["Microglia", "Endothelial", "Oligo", "OPC", "Astrocyte", "Inhibitory", "Excitatory"]
    ct_profiles = {}
    for tag, vec in [
        ("MCA", sub_roi["incidence_5pct"].to_numpy(dtype=np.float64)),
        ("Sev", sub_roi["sev_t_fulladj"].to_numpy(dtype=np.float64)),
        ("Flu", residualize_1d(ridge_df["ridge_nf_voladj"].to_numpy(dtype=np.float64), conf_mat)),
    ]:
        yz89 = zscore_1d(vec)
        Yn89 = generate_msr_nulls(yz89, dist89, n_perm, rng)
        ro = (X_ahba89.T @ yz89) / 89.0
        Rn = (X_ahba89.T @ Yn89) / 89.0
        rr = ro - float(np.mean(ro))
        Rr = Rn - np.mean(Rn, axis=0, keepdims=True)
        zs, ps = [], []
        for ct in ct_order:
            idxs = cell_idxs[ct]
            om = float(np.mean(rr[idxs]))
            nm = np.mean(Rr[idxs, :], axis=0)
            mu, sd = float(np.mean(nm)), max(float(np.std(nm)), 1e-12)
            zs.append((om - mu) / sd)
            ps.append(float((1 + np.sum(np.abs(nm - mu) >= abs(om - mu))) / (n_perm + 1)))
        _, fdrs, _, _ = multipletests(ps, method="fdr_bh")
        ct_profiles[tag] = (zs, fdrs)

    gobp = pd.read_csv(os.path.join(OUT_FIN_DIR, "FC_Sev_residMCA_LH100_enrichment_GO_BP.csv"))
    gtbl = pd.read_csv(os.path.join(OUT_FIN_DIR, "FC_Sev_residMCA_LH100_AHBA_genes.csv")).set_index("gene_symbol")
    me_df = pd.read_csv(os.path.join(OUT_FIN_DIR, "micro_endo_independence_and_subgroups.csv"))
    stress_df = pd.read_csv(os.path.join(STRESS_DIR, "celltype_relative_stress_test.csv")).set_index("map_name")
    lodo_df = pd.read_csv(os.path.join(OUT_V3_DIR, "ahba_leave_one_donor_out_sensitivity.csv"))

    fig = plt.figure(figsize=(16.0, 10.2), facecolor="#FFFFFF")
    gs = gridspec.GridSpec(2, 3, height_ratios=[1.0, 1.08], width_ratios=[1.12, 1.0, 1.08], hspace=0.46, wspace=0.40)

    # --- Panel A: Whole-Cortex Transcriptomic Coupling ---
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.scatter(t1_z, y_z, s=28, alpha=0.84, color=C_BLUE, edgecolors="#FFFFFF", lw=0.4, zorder=3)
    xs_a, ys_a, ci_a = ols_with_ci(t1_z, y_z, n_grid=80)
    ax_a.fill_between(xs_a, ys_a - ci_a, ys_a + ci_a, color=C_RED, alpha=0.18, edgecolor="none", zorder=2)
    ax_a.plot(xs_a, ys_a, color=C_RED, lw=1.6, zorder=4)

    oprm_r = float(gtbl.loc["OPRM1", "pearson_r"])
    chrna_r = float(gtbl.loc["CHRNA4", "pearson_r"])
    annot_a = (
        rf"PLS1 $\mathit{{R}}^2$ = {pls1_r2*100:.1f}%, $\mathit{{P}}_{{\mathrm{{MSR}}}}$ = {p_pls1:.4f}" + "\n"
        + rf"$\mathit{{OPRM1}}$ $\mathit{{r}}$ = {fmt_num(oprm_r, 2)}*" + "\n"
        + rf"$\mathit{{CHRNA4}}$ $\mathit{{r}}$ = {fmt_num(chrna_r, 2)}*"
    )
    ax_a.text(0.04, 0.96, annot_a, transform=ax_a.transAxes, va="top", ha="left",
              fontsize=7.6, fontweight="bold", color=INK)

    x_pad_a = 0.08 * (float(t1_z.max()) - float(t1_z.min()))
    ax_a.set_xlim(float(t1_z.min()) - x_pad_a, float(t1_z.max()) + x_pad_a)
    ax_a.set_ylim(-2.45, 2.75)
    ax_a.set_xlabel("AHBA PLS1 Transcriptomic Score")
    ax_a.set_ylabel("MCA-Adjusted Severity FC-LNM")
    ax_a.set_title("Whole-Cortex Transcriptomic Coupling", pad=10, color=TITLE_INK)
    ax_a.text(-0.16, 1.06, "A", transform=ax_a.transAxes, fontsize=13, fontweight="bold", ha="left", va="bottom", color=TITLE_INK)

    # --- Panel B: Cross-Scale GWAS Alignment ---
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.grid(axis="y", color=C_GRID, ls="-", lw=0.7, zorder=0)
    ax_b.set_axisbelow(True)
    xb = np.arange(len(gwas_plot))
    cols_g = [C_RED if p < 0.05 else C_GRAY for p in gwas_plot["p"]]
    ax_b.bar(xb, gwas_plot["z"], width=0.54, color=cols_g, alpha=0.90, edgecolor="none", zorder=2)
    ax_b.axhline(0.0, color=INK, lw=0.8, zorder=3)
    ax_b.axvline(0.5, color=C_DIV, ls="--", lw=0.9, zorder=1)
    for i, r in gwas_plot.iterrows():
        sig_b = r["p"] < 0.05
        lbl_b = rf"$\mathit{{Z}}$ = {fmt_num(r['z'], 2, signed=True)}" + "\n" + rf"$\mathit{{P}}$ = {r['p']:.3f}"
        ax_b.text(i, r["z"] + (0.12 if r["z"] >= 0 else -0.14), lbl_b,
                  ha="center", va="bottom" if r["z"] >= 0 else "top", fontsize=7.4, linespacing=1.25,
                  fontweight="bold" if sig_b else "normal", color=C_RED if sig_b else INK)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(gwas_plot["label"], fontsize=7.9)
    ax_b.set_ylim(-2.2, 2.8)
    ax_b.set_ylabel(r"SNP-Adjusted Partial Alignment $\mathit{Z}$")
    ax_b.set_title("Cross-Scale GWAS Alignment", pad=10, color=TITLE_INK)
    ax_b.text(-0.18, 1.06, "B", transform=ax_b.transAxes, fontsize=13, fontweight="bold", ha="left", va="bottom", color=TITLE_INK)

    # --- Panel C: Cortical Cell-Type Enrichment (No 1.96 Line, Readable Labels) ---
    ax_c = fig.add_subplot(gs[0, 2])
    ax_c.grid(axis="y", color=C_GRID, ls="-", lw=0.7, zorder=0)
    ax_c.set_axisbelow(True)
    xc = np.arange(len(ct_order))
    w = 0.26
    ax_c.bar(xc - w, ct_profiles["MCA"][0], width=w, color=C_GRAY, alpha=0.72, edgecolor="none", label="MCA Incidence", zorder=2)
    ax_c.bar(xc, ct_profiles["Sev"][0], width=w, color=C_BLUE, alpha=0.88, edgecolor="none", label="Aphasia Severity", zorder=2)
    ax_c.bar(xc + w, ct_profiles["Flu"][0], width=w, color=C_RED, alpha=0.92, edgecolor="none", label="Fluency Ridge", zorder=2)
    ax_c.axhline(0.0, color=INK, lw=0.8, zorder=3)
    for i, (zv, fv) in enumerate(zip(ct_profiles["Flu"][0], ct_profiles["Flu"][1])):
        if fv < 0.05:
            ax_c.text(i + w, zv + 0.08, "*", ha="center", va="bottom", fontsize=10.5, color=C_RED, fontweight="bold")
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(ct_disp, rotation=28, ha="right", fontsize=7.8)
    ax_c.set_ylim(-1.6, 3.35)
    ax_c.set_ylabel(r"Genome-Centered Spatial-Null $\mathit{Z}$")
    ax_c.set_title("Cortical Cell-Type Enrichment", pad=10, color=TITLE_INK)
    ax_c.legend(loc="upper right", frameon=False, fontsize=7.5, handletextpad=0.4)
    ax_c.text(-0.16, 1.06, "C", transform=ax_c.transAxes, fontsize=13, fontweight="bold", ha="left", va="bottom", color=TITLE_INK)

    # --- Panel D: Synaptic & Transport Processes (Horizontal Lollipop + Zebra) ---
    ax_d = fig.add_subplot(gs[1, 0])
    top_go = gobp.head(7).iloc[::-1].reset_index(drop=True)

    def format_go_label(raw_s):
        core = raw_s.split(" (GO:")[0].strip()
        sent = core[0].upper() + core[1:].lower()
        sent = re.sub(r"\bnotch\b", "Notch", sent, flags=re.IGNORECASE)
        sent = re.sub(r"\bnfat\b", "NFAT", sent, flags=re.IGNORECASE)
        return textwrap.fill(sent, width=30, break_long_words=False, break_on_hyphens=False)

    wrapped_go = [format_go_label(s) for s in top_go["pathway"]]
    yd = np.arange(len(top_go))
    for i in range(len(top_go)):
        if i % 2 == 1:
            ax_d.axhspan(i - 0.48, i + 0.48, color=C_ZEBRA, edgecolor="none", zorder=0)
    ax_d.axvline(0.0, color=INK, lw=0.8, zorder=1)

    for i, r in top_go.iterrows():
        zv, pv = float(r["z_sp"]), float(r["p_sp"])
        ax_d.plot([0.0, zv], [i, i], color=C_BLUE, lw=2.2, solid_capstyle="round", zorder=2)
        ax_d.plot(zv, i, marker="o", ms=6.5, mfc=C_BLUE, mec="#FFFFFF", mew=0.65, zorder=3)
        ax_d.text(zv - 0.14, i, rf"$\mathit{{Z}}$ = {fmt_num(zv, 2)}, $\mathit{{P}}$ = {pv:.4f}",
                  va="center", ha="right", fontsize=7.0, color=INK, fontweight="bold")

    ax_d.set_yticks(yd)
    ax_d.set_yticklabels(wrapped_go, fontsize=7.4, linespacing=1.12)
    ax_d.set_xlim(-5.65, 0.15)
    ax_d.set_xticks([-5, -4, -3, -2, -1, 0])
    ax_d.set_ylim(-0.6, len(top_go) - 0.4)
    ax_d.set_xlabel(r"Spatial-Null Enrichment $\mathit{Z}$")
    ax_d.set_title("Synaptic & Transport Processes", pad=22, color=TITLE_INK)
    ax_d.text(-0.54, 1.12, "D", transform=ax_d.transAxes, fontsize=13, fontweight="bold", ha="left", va="bottom", color=TITLE_INK)

    # --- Panel E: Exclusive Marker Robustness (No 1.96 Line, Frameless Legend) ---
    ax_e = fig.add_subplot(gs[1, 1])
    ax_e.grid(axis="y", color=C_GRID, ls="-", lw=0.7, zorder=0)
    ax_e.set_axisbelow(True)
    rows_e = [
        ("MCA\nIncidence", stress_df.loc["incidence_MCA_bias [NegCtrl]", "Micro_Z_rel"], stress_df.loc["incidence_MCA_bias [NegCtrl]", "Endo_Z_rel"], False, False),
        ("Aphasia\nSeverity", stress_df.loc["sev_t_fulladj", "Micro_Z_rel"], stress_df.loc["sev_t_fulladj", "Endo_Z_rel"], False, False),
        ("Volume-\nAdjusted", me_df.loc[0, "Micro_exclusive_Z"], me_df.loc[0, "Endo_exclusive_Z"], me_df.loc[0, "Micro_exclusive_P"] < 0.05, me_df.loc[0, "Endo_exclusive_P"] < 0.05),
        ("Four-Conf.\nAdjusted", me_df.loc[1, "Micro_exclusive_Z"], me_df.loc[1, "Endo_exclusive_Z"], me_df.loc[1, "Micro_exclusive_P"] < 0.05, me_df.loc[1, "Endo_exclusive_P"] < 0.05),
        ("Excl.\nGlobal", me_df.loc[2, "Micro_exclusive_Z"], me_df.loc[2, "Endo_exclusive_Z"], me_df.loc[2, "Micro_exclusive_P"] < 0.05, me_df.loc[2, "Endo_exclusive_P"] < 0.05),
        ("Broca vs.\nAnomic", me_df.loc[3, "Micro_exclusive_Z"], me_df.loc[3, "Endo_exclusive_Z"], me_df.loc[3, "Micro_exclusive_P"] < 0.05, me_df.loc[3, "Endo_exclusive_P"] < 0.05),
    ]
    xe = np.arange(len(rows_e))
    w = 0.36
    ax_e.bar(xe - w / 2, [r[1] for r in rows_e], width=w, color=C_RED, alpha=0.90, edgecolor="none", label="Microglia-Only", zorder=2)
    ax_e.bar(xe + w / 2, [r[2] for r in rows_e], width=w, color=C_OCHRE, alpha=0.90, edgecolor="none", label="Endothelial-Only", zorder=2)
    ax_e.axhline(0.0, color=INK, lw=0.8, zorder=3)
    ax_e.axvline(1.5, color=C_DIV, ls="--", lw=0.9, zorder=1)
    for i, r in enumerate(rows_e):
        if r[3]:
            ax_e.text(i - w / 2, r[1] + 0.08, "*", ha="center", va="bottom", fontsize=10.0, color=C_RED, fontweight="bold")
        if r[4]:
            ax_e.text(i + w / 2, r[2] + 0.08, "*", ha="center", va="bottom", fontsize=10.0, color=C_OCHRE, fontweight="bold")
    ax_e.set_xticks(xe)
    ax_e.set_xticklabels([r[0] for r in rows_e], fontsize=7.3)
    ax_e.set_ylim(-1.0, 3.6)
    ax_e.set_ylabel(r"Exclusive-Marker Spatial-Null $\mathit{Z}$")
    ax_e.set_title("Exclusive Marker Robustness", pad=22, color=TITLE_INK)
    ax_e.legend(loc="upper left", frameon=False, fontsize=7.5, handletextpad=0.4)
    ax_e.text(-0.18, 1.12, "E", transform=ax_e.transAxes, fontsize=13, fontweight="bold", ha="left", va="bottom", color=TITLE_INK)

    # --- Panel F: Six-Donor Leave-One-Out Sensitivity (No 1.96 Line, Full Minus IDs) ---
    ax_f = fig.add_subplot(gs[1, 2])
    xf = np.arange(len(lodo_df))
    d_lbls = ["All 6" if "None" in str(x) else f"{MINUS}{str(x).strip()}" for x in lodo_df["dropped_donor"]]
    w = 0.30
    b1 = ax_f.bar(xf - w / 2, lodo_df["Micro_Z"], width=w, color=C_RED, alpha=0.90, edgecolor="none", label="Microglia-Only")
    b2 = ax_f.bar(xf + w / 2, lodo_df["Endo_Z"], width=w, color=C_OCHRE, alpha=0.90, edgecolor="none", label="Endothelial-Only")
    ax_f.set_xticks(xf)
    ax_f.set_xticklabels(d_lbls, rotation=26, ha="right", fontsize=7.5)
    ax_f.set_ylim(0, 5.5)
    ax_f.set_yticks([0, 1, 2, 3, 4])
    ax_f.set_ylabel(r"Cell-Type Spatial-Null $\mathit{Z}$")

    ax_f2 = ax_f.twinx()
    ax_f2.spines["top"].set_visible(False)
    ax_f2.spines["right"].set_visible(True)
    ax_f2.spines["right"].set_color(C_BLUE)
    ax_f2.spines["right"].set_linewidth(0.75)
    l1 = ax_f2.plot(xf, lodo_df["PLS1_R2%"], color=C_BLUE, marker="o", lw=1.8, ms=5.5,
                    markeredgecolor="#FFFFFF", markeredgewidth=0.6, label=r"PLS1 $\mathit{R}^2$")
    for i, r in lodo_df.iterrows():
        sig_f = r["PLS1_P_sp"] < 0.05
        txt_f = f"{r['PLS1_R2%']:.0f}%*" if sig_f else f"{r['PLS1_R2%']:.0f}%"
        ax_f2.text(i, r["PLS1_R2%"] + 1.3, txt_f, ha="center", va="bottom", fontsize=7.3,
                   color=C_BLUE if sig_f else C_GRAY, fontweight="bold" if sig_f else "normal")
    ax_f2.set_ylim(0, 44)
    ax_f2.set_yticks([20, 30, 40])
    ax_f2.set_ylabel(r"AHBA PLS1 $\mathit{R}^2$ (%)", color=C_BLUE, fontsize=8.4)
    ax_f2.tick_params(axis="y", colors=C_BLUE, labelsize=7.6)

    ax_f.legend([b1, b2, l1[0]], ["Microglia-Only", "Endothelial-Only", r"PLS1 $\mathit{R}^2$"],
                loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False,
                fontsize=7.3, handlelength=1.2, columnspacing=0.8)
    ax_f.set_title("Six-Donor Leave-One-Out Sensitivity", pad=22, color=TITLE_INK)
    ax_f.text(-0.16, 1.12, "F", transform=ax_f.transAxes, fontsize=13, fontweight="bold", ha="left", va="bottom", color=TITLE_INK)

    save_pub_fig(fig, "Fig7_Transcriptomics_GWAS_Cells_LODO")


def main():
    t0 = time.time()
    print("================================================================================")
    print("Redesigning Figures 4-7 in Unified Nature Neuroscience / Brain Style")
    print("================================================================================")
    build_figure4()
    build_figure5()
    build_figure6()
    build_figure7()
    print(f"\n[ALL DONE] Figures 4-7 exported in {time.time() - t0:.1f}s -> {OUT_FIG_DIR}", flush=True)


if __name__ == "__main__":
    main()
