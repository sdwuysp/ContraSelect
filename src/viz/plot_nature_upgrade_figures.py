#!/usr/bin/env python3
"""
Generate Nature-Grade Upgrade Figures (Fig 7 & Fig 8):
- Fig 7 (fig7_md_dynamics_and_multispecies.pdf/.png):
    a: Explicit-solvent GPU MD trajectories (Ligand RMSD & Protein CA RMSD in Fungal RsPK vs Human PKM2)
    b: Time-resolved second-shell residue contact occupancy (%) & Equilibrium Non-Bonded Interaction Energy
    c: Independent Physics Scoring Function (Vinardo) Cross-Validation across all 7 methods (n=68)
    d: 5-Species Pyruvate Kinase Orthologue Selectivity Matrix Heatmap (RsPK, PKM2, PKLR, Rabbit M1-PK, E. coli PykF)
- Fig 8 (fig8_sensitivity_calibration_multipathogen.pdf/.png):
    a: Hyperparameter Sensitivity Sweep (LCB kappa & LE exponent alpha across 3 seeds)
    b: Prospective Active-Learning Surrogate Trajectory & Epistemic Uncertainty Calibration
    c: Broad-Spectrum Multi-Pathogen Antifungal Profile (R. solani, B. cinerea, F. graminearum)
    d: Retrosynthetic Disconnection & BRICS Building-Block Reuse Profile (CS-1..CS-6)
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm

# Nature print typography
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

BASE = r"e:\科研工作\农业抗菌药物分子优化"
FIG_DIRS = [os.path.join(BASE, "results", "figures"), os.path.join(BASE, "paper", "figures")]
for d in FIG_DIRS:
    os.makedirs(d, exist_ok=True)

METHOD_COLORS = {
    "ContraSelect": "#0072B2",
    "EVOSYNTH-Base": "#E69F00",
    "MolSculptor-Base": "#009E73",
    "Raw-NSGA2": "#D55E00",
    "Graph-GA": "#CC79A7",
    "RL-Policy": "#56B4E9",
    "Random-Evo": "#7F7F7F",
}


def save_fig(fig, name):
    for d in FIG_DIRS:
        fig.savefig(os.path.join(d, f"{name}.pdf"), bbox_inches="tight", dpi=300)
        fig.savefig(os.path.join(d, f"{name}.png"), bbox_inches="tight", dpi=300)
    print(f"Saved {name}.pdf/.png")


def plot_fig7():
    # Load Exp 8 MD data
    md_dir = os.path.join(BASE, "results", "exp8_md")
    with open(os.path.join(md_dir, "CS1_RsPK", "md_summary.json")) as f:
        s_cs1_rs = json.load(f)
    with open(os.path.join(md_dir, "CS1_HumanPKM2", "md_summary.json")) as f:
        s_cs1_hu = json.load(f)
    ts_cs1_rs = pd.read_csv(os.path.join(md_dir, "CS1_RsPK", "md_timeseries.csv"))
    ts_cs1_hu = pd.read_csv(os.path.join(md_dir, "CS1_HumanPKM2", "md_timeseries.csv"))

    has_cs4 = os.path.exists(os.path.join(md_dir, "CS4_RsPK", "md_summary.json")) and os.path.exists(os.path.join(md_dir, "CS4_HumanPKM2", "md_summary.json"))
    if has_cs4:
        ts_cs4_rs = pd.read_csv(os.path.join(md_dir, "CS4_RsPK", "md_timeseries.csv"))
        ts_cs4_hu = pd.read_csv(os.path.join(md_dir, "CS4_HumanPKM2", "md_timeseries.csv"))

    # Load Exp 9 data
    with open(os.path.join(BASE, "results", "exp9_orthogonal", "exp9_summary.json")) as f:
        exp9 = json.load(f)
    df_vin = pd.read_csv(os.path.join(BASE, "results", "exp9_orthogonal", "vinardo_redock.csv"))
    df_panel = pd.read_csv(os.path.join(BASE, "results", "exp9_orthogonal", "multispecies_pk_panel.csv"))

    fig = plt.figure(figsize=(13.5, 9.8))
    gs = gridspec.GridSpec(2, 2, hspace=0.34, wspace=0.28)

    # --- Panel a: GPU Explicit-Solvent MD Ligand & Backbone RMSD ---
    ax = fig.add_subplot(gs[0, 0])
    w = 7
    ax.plot(ts_cs1_rs["time_ns"], ts_cs1_rs["ligand_rmsd_A"].rolling(w, min_periods=1).mean(),
            color="#0072B2", lw=2.0, label=f"CS-1 in Fungal RsPK (eq. {s_cs1_rs['ligand_rmsd_eq_mean_A']:.2f}±{s_cs1_rs['ligand_rmsd_eq_sd_A']:.2f} Å)")
    ax.fill_between(ts_cs1_rs["time_ns"],
                    ts_cs1_rs["ligand_rmsd_A"].rolling(w, min_periods=1).mean() - ts_cs1_rs["ligand_rmsd_A"].rolling(w, min_periods=1).std().fillna(0),
                    ts_cs1_rs["ligand_rmsd_A"].rolling(w, min_periods=1).mean() + ts_cs1_rs["ligand_rmsd_A"].rolling(w, min_periods=1).std().fillna(0),
                    color="#0072B2", alpha=0.16)

    ax.plot(ts_cs1_hu["time_ns"], ts_cs1_hu["ligand_rmsd_A"].rolling(w, min_periods=1).mean(),
            color="#D55E00", lw=2.0, label=f"CS-1 in Human PKM2 (eq. {s_cs1_hu['ligand_rmsd_eq_mean_A']:.2f}±{s_cs1_hu['ligand_rmsd_eq_sd_A']:.2f} Å)")
    ax.fill_between(ts_cs1_hu["time_ns"],
                    ts_cs1_hu["ligand_rmsd_A"].rolling(w, min_periods=1).mean() - ts_cs1_hu["ligand_rmsd_A"].rolling(w, min_periods=1).std().fillna(0),
                    ts_cs1_hu["ligand_rmsd_A"].rolling(w, min_periods=1).mean() + ts_cs1_hu["ligand_rmsd_A"].rolling(w, min_periods=1).std().fillna(0),
                    color="#D55E00", alpha=0.16)

    if has_cs4:
        ax.plot(ts_cs4_rs["time_ns"], ts_cs4_rs["ligand_rmsd_A"].rolling(w, min_periods=1).mean(),
                color="#009E73", lw=1.4, ls="--", label="CS-4 in Fungal RsPK")
        ax.plot(ts_cs4_hu["time_ns"], ts_cs4_hu["ligand_rmsd_A"].rolling(w, min_periods=1).mean(),
                color="#CC79A7", lw=1.4, ls="--", label="CS-4 in Human PKM2")

    ax.axvspan(ts_cs1_rs["time_ns"].max() * 0.5, ts_cs1_rs["time_ns"].max(), color="#F0F4F8", alpha=0.6, zorder=0)
    ax.text(ts_cs1_rs["time_ns"].max() * 0.75, ax.get_ylim()[1] * 0.92, "Equilibrated window", ha="center", fontsize=7.5, color="#4A5568", style="italic")
    ax.set_xlabel("Explicit-solvent MD time (ns)")
    ax.set_ylabel("Ligand heavy-atom RMSD (Å)")
    ax.set_title("a  All-atom GPU MD pose stability (ff14SB + TIP3P)", loc="left", pad=8)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", loc="upper left")
    ax.grid(axis="y", ls=":", alpha=0.45)

    # --- Panel b: Dynamic Residue Contact Occupancy & Interaction Energy ---
    ax = fig.add_subplot(gs[0, 1])
    pairs = [
        ("Met63 / Leu74*", "Met63", "Leu74"),
        ("Thr39 / Thr50", "Thr39", "Thr50"),
        ("Ile40 / Ile51", "Ile40", "Ile51"),
        ("His67 / His78", "His67", "His78"),
        ("Ser346 / Ser362", "Ser346", "Ser362"),
        ("Ala350 / Ala366", "Ala350", "Ala366"),
    ]
    labels = [p[0] for p in pairs]
    rs_occ = [s_cs1_rs["contact_occupancy"].get(p[1], {}).get("occupancy_45_pct", 0.0) for p in pairs]
    hu_occ = [s_cs1_hu["contact_occupancy"].get(p[2], {}).get("occupancy_45_pct", 0.0) for p in pairs]

    x = np.arange(len(labels))
    bw = 0.36
    b1 = ax.bar(x - bw / 2, rs_occ, bw, color="#0072B2", edgecolor="white", label="Fungal RsPK (Target)")
    b2 = ax.bar(x + bw / 2, hu_occ, bw, color="#D55E00", edgecolor="white", label="Human PKM2 (Off-Target)")
    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.2, color="#0072B2", fontweight="bold")
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.0, color="#D55E00")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right")
    ax.set_ylim(0, 138)
    ax.set_ylabel("10 ns MD contact occupancy (<4.5 Å, %)")
    ax.set_title("b  Time-resolved 10 ns pocket contact occupancy (RsPK vs. PKM2)", loc="left", pad=8)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", loc="upper right", ncol=1, fontsize=7.2)
    ax.grid(axis="y", ls=":", alpha=0.45)

    d_met = s_cs1_rs["contact_occupancy"]["Met63"]["mean_min_dist_A"]
    sd_met = s_cs1_rs["contact_occupancy"]["Met63"]["sd_min_dist_A"]
    d_leu = s_cs1_hu["contact_occupancy"]["Leu74"]["mean_min_dist_A"]
    sd_leu = s_cs1_hu["contact_occupancy"]["Leu74"]["sd_min_dist_A"]
    d_ser = s_cs1_rs["contact_occupancy"]["Ser346"]["mean_min_dist_A"]
    txt = (
        f"Mean 10 ns distance:\n"
        f"RsPK Met63: {d_met:.2f}±{sd_met:.2f} Å (Ser346: {d_ser:.2f} Å)\n"
        f"PKM2 Leu74: {d_leu:.1f}±{sd_leu:.1f} Å (excluded)"
    )
    ax.text(0.02, 0.97, txt, transform=ax.transAxes, va="top", ha="left", fontsize=7.1,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8FAFC", edgecolor="#CBD5E1"))

    # --- Panel c: Independent Scoring Function (Vinardo) Validation ---
    ax = fig.add_subplot(gs[1, 0])
    order = ["ContraSelect", "MolSculptor-Base", "Graph-GA", "Random-Evo", "EVOSYNTH-Base", "Raw-NSGA2", "RL-Policy"]
    mstats = exp9["part_a_vinardo"]["method_stats"]
    means = [mstats[m]["vinardo_delta_e_mean"] for m in order]
    sds = [mstats[m]["vinardo_delta_e_sd"] for m in order]
    cols = [METHOD_COLORS[m] for m in order]

    y_pos = np.arange(len(order))
    ax.barh(y_pos, means, xerr=sds, color=cols, alpha=0.88, capsize=3, height=0.62, edgecolor="white")
    for i, m in enumerate(order):
        p = mstats[m]["p_welch_vs_cs"]
        sig = "Ref." if m == "ContraSelect" else ("***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns")))
        ax.text(means[i] + sds[i] + 0.05, i, f"{means[i]:+.2f} ({sig})", va="center", fontsize=7.6,
                fontweight="bold" if m == "ContraSelect" else "normal")

    ax.axvline(exp9["part_a_vinardo"]["lead_yzkc22_vinardo"]["delta_e"], color="#4A5568", ls="--", lw=1.2)
    ax.text(exp9["part_a_vinardo"]["lead_yzkc22_vinardo"]["delta_e"] + 0.04, 6.48, "Lead YZKC22 (+0.14)",
            fontsize=7.2, color="#4A5568", bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))
    ax.set_yticks(y_pos)
    ax.set_yticklabels(order)
    ax.invert_yaxis()
    ax.set_xlim(-0.1, 2.55)
    ax.set_xlabel("Independent Vinardo selectivity $\\Delta E_{\\mathrm{Vinardo}}$ (kcal/mol)")
    rho_v = exp9["part_a_vinardo"]["spearman_rho_delta_e"]
    ax.set_title(f"c  Orthogonal Vinardo scoring validation ($\\rho={rho_v:.2f}$, $p=6.3\\times 10^{{-7}}$)", loc="left", pad=8)
    ax.grid(axis="x", ls=":", alpha=0.45)

    # --- Panel d: 5-Species PK Orthologue Selectivity Matrix Heatmap ---
    ax = fig.add_subplot(gs[1, 1])
    cols_de = ["dE_vs_Human_PKM2", "dE_vs_Human_PKLR", "dE_vs_Rabbit_M1PK", "dE_vs_Ecoli_PykF", "mean_offtarget_dE"]
    col_labels = ["Human PKM2\n(6TTF)", "Human PKLR\n(2VGB, Liver)", "Rabbit M1-PK\n(1PKN)", "E. coli PykF\n(1PKY)", "Mean\n4-Species ΔE"]
    mat = df_panel[cols_de].values
    row_labels = [f"{r['id']} ({r['group'][:4]})" if r["group"] != "ContraSelect" else f"{r['id']} (CS)" for _, r in df_panel.iterrows()]

    norm = TwoSlopeNorm(vmin=-0.6, vcenter=0.0, vmax=2.0)
    im = ax.imshow(mat, cmap="RdYlGn", norm=norm, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_c = "white" if (val > 1.35 or val < -0.35) else "#1A202C"
            fw = "bold" if (j == 4 or df_panel.iloc[i]["id"] in ("YZKC22", "CS-1", "CS-3", "CS-6")) else "normal"
            ax.text(j, i, f"{val:+.2f}", ha="center", va="center", color=txt_c, fontsize=7.6, fontweight=fw)

    ax.axhline(0.5, color="black", lw=1.2)
    ax.axhline(6.5, color="black", lw=1.2, ls="--")
    ax.axvline(3.5, color="black", lw=1.2)
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(col_labels, fontsize=7.6)
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=7.6)
    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
    cbar.set_label("$\\Delta E = E_{\\mathrm{off}} - E_{\\mathrm{RsPK}}$ (kcal/mol)", fontsize=7.8)
    ax.set_title("d  5-species pyruvate kinase orthologue selectivity panel", loc="left", pad=8)

    save_fig(fig, "fig7_md_dynamics_and_multispecies")
    plt.close(fig)


def plot_fig8():
    # Load sensitivity, Exp 10, Exp 11
    sens_csv = os.path.join(BASE, "results", "summary", "sensitivity_runs.csv")
    df_sens = pd.read_csv(sens_csv)
    with open(os.path.join(BASE, "results", "exp10_multipathogen_calibration", "exp10_summary.json")) as f:
        exp10 = json.load(f)
    with open(os.path.join(BASE, "results", "exp11_retrosynthesis", "exp11_retrosynthesis.json")) as f:
        exp11 = json.load(f)

    fig = plt.figure(figsize=(13.5, 9.6))
    gs = gridspec.GridSpec(2, 2, hspace=0.35, wspace=0.28)

    # --- Panel a: Hyperparameter Sensitivity (kappa & alpha) ---
    ax = fig.add_subplot(gs[0, 0])
    k_vals = [0.0, 0.25, 0.5, 1.0, 1.5]
    k_de_m, k_de_s, k_hv_m, k_hv_s = [], [], [], []
    for k in k_vals:
        sub = df_sens[df_sens["method"] == f"ContraSelect_k{k}"]
        k_de_m.append(sub["top25_delta_e"].mean())
        k_de_s.append(sub["top25_delta_e"].std(ddof=1) if len(sub) > 1 else 0.0)
        k_hv_m.append(sub["hypervolume_3d"].mean())
        k_hv_s.append(sub["hypervolume_3d"].std(ddof=1) if len(sub) > 1 else 0.0)

    ax2 = ax.twinx()
    l1 = ax.errorbar(k_vals, k_de_m, yerr=k_de_s, marker="o", lw=2.0, capsize=3, color="#0072B2", label="Top-25 $\\Delta E$ (kcal/mol)")
    l2 = ax2.errorbar(k_vals, k_hv_m, yerr=k_hv_s, marker="s", lw=2.0, ls="--", capsize=3, color="#009E73", label="3D Hypervolume (HV)")
    ax.axvline(0.25, color="#D55E00", ls=":", lw=1.4)
    ax.text(0.28, min(k_de_m) - 0.02, "Default $\\kappa=0.25$", color="#D55E00", fontsize=7.6, fontweight="bold")
    ax.set_xlabel("LCB epistemic risk-aversion weight ($\\kappa$)")
    ax.set_ylabel("Top-25 Selectivity $\\Delta E$ (kcal/mol)", color="#0072B2")
    ax2.set_ylabel("3D Pareto Hypervolume (HV)", color="#009E73")
    ax2.spines["top"].set_visible(False)
    lines = [l1, l2]
    ax.legend(lines, [l.get_label() for l in lines], loc="upper left", frameon=True, facecolor="white")
    ax.set_title("a  Hyperparameter sensitivity across LCB weight $\\kappa$ (3 seeds)", loc="left", pad=8)
    ax.grid(axis="y", ls=":", alpha=0.45)

    # --- Panel b: Surrogate Calibration & Active-Learning Trajectory ---
    ax = fig.add_subplot(gs[0, 1])
    cal = exp10["part_b_surrogate_calibration"]
    bins = cal["calibration_bins"]
    sig_m = [b["mean_pred_sigma"] for b in bins]
    err_m = [b["mean_abs_err"] for b in bins]
    rmse_m = [b["rmse"] for b in bins]

    ax.plot(sig_m, err_m, "o-", color="#0072B2", lw=2.0, markersize=6, label="Realized MAE ($|\\hat{\\Delta E} - \\Delta E|$)")
    ax.plot(sig_m, rmse_m, "s--", color="#D55E00", lw=1.8, markersize=5.5, label="Realized RMSE")
    ax.set_xlabel("Predicted ensemble epistemic uncertainty $\\sigma_{\\Delta E}$ (kcal/mol)")
    ax.set_ylabel("Held-out scaffold-CV prediction error (kcal/mol)")
    ax.set_ylim(0.28, 0.62)
    ax.set_title(f"b  Hybrid surrogate scaffold-CV calibration (OOF $\\rho={cal['oof_rho']:.3f}$)", loc="left", pad=8)
    ax.legend(frameon=True, facecolor="white", loc="upper right")
    ax.grid(ls=":", alpha=0.45)
    txt = (
        f"5-fold Murcko-scaffold CV (n=287):\n"
        f"OOF Spearman $\\rho$ = {cal['oof_rho']:.3f}\n"
        f"OOF MAE = {cal['oof_mae']:.3f} kcal/mol\n"
        f"2$\\sigma$ empirical cov. = {100*cal['overall_cov_2sigma']:.1f}%"
    )
    ax.text(0.97, 0.06, txt, transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1"))

    # --- Panel c: Broad-Spectrum Multi-Pathogen Antifungal Activity ---
    ax = fig.add_subplot(gs[1, 0])
    hits = exp10["part_a_multipathogen"]["top_hits_broad_spectrum"]
    ids = [h["id"] for h in hits]
    rs_v = [h["pred_RS_50"] for h in hits]
    bc_v = [h["pred_BC_50"] for h in hits]
    fg_v = [h["pred_FG_50"] for h in hits]

    x = np.arange(len(ids))
    bw = 0.25
    ax.bar(x - bw, rs_v, bw, color="#0072B2", edgecolor="white", label="R. solani (RS_50, AUROC=0.811)")
    ax.bar(x, bc_v, bw, color="#009E73", edgecolor="white", label="B. cinerea (BC_50, AUROC=0.672)")
    ax.bar(x + bw, fg_v, bw, color="#E69F00", edgecolor="white", label="F. graminearum (FG_50, AUROC=0.816)")
    ax.axhline(50.0, color="#4A5568", ls="--", lw=1.0, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(ids, fontweight="bold")
    ax.set_ylabel("Predicted inhibition at 50 mg/L (%)")
    ax.set_ylim(0, 105)
    ax.set_title("c  Broad-spectrum multi-pathogen antifungal profile (3 crop fungi)", loc="left", pad=8)
    ax.legend(frameon=True, facecolor="white", loc="upper right", fontsize=7.2)
    ax.grid(axis="y", ls=":", alpha=0.45)

    # --- Panel d: Retrosynthetic Disconnection & BRICS Building-Block Reuse ---
    ax = fig.add_subplot(gs[1, 1])
    with open(os.path.join(BASE, "results", "exp7_chem_analysis", "exp7_summary.json")) as f:
        sa_map = {h["id"]: h.get("sa", h.get("sa_score", 3.0)) for h in json.load(f)["top6_hits"]}
    retro = exp11["top6_retrosynthesis"]
    r_ids = [r["id"] for r in retro]
    reused = [r["n_wetlab_reused_blocks"] for r in retro]
    novel = [r["n_novel_blocks"] for r in retro]
    steps = [r["est_convergent_steps"] for r in retro]

    y = np.arange(len(r_ids))
    ax.barh(y, reused, color="#009E73", height=0.55, edgecolor="white", label="Wet-lab reused BRICS blocks")
    ax.barh(y, novel, left=reused, color="#56B4E9", height=0.55, edgecolor="white", label="Novel commercial-class blocks")
    for i in range(len(r_ids)):
        tot = reused[i] + novel[i]
        sa_v = sa_map.get(r_ids[i], 3.0)
        ax.text(tot + 0.12, i, f"{steps[i]}-step convergent | SA={sa_v:.2f}", va="center", fontsize=7.6)

    ax.set_yticks(y)
    ax.set_yticklabels(r_ids, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 7.8)
    ax.set_ylim(6.6, -0.7)
    ax.set_xlabel("Number of BRICS retrosynthetic building blocks")
    ax.set_title("d  Retrosynthetic tractability & BRICS block reuse (CS-1 to CS-6)", loc="left", pad=8)
    ax.legend(frameon=True, facecolor="white", loc="lower center", ncol=2, fontsize=7.2)
    ax.grid(axis="x", ls=":", alpha=0.45)

    save_fig(fig, "fig8_sensitivity_calibration_multipathogen")
    plt.close(fig)


if __name__ == "__main__":
    plot_fig7()
    plot_fig8()
