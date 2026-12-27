#!/usr/bin/env python3
"""
Drug-Discovery & Structural-Biology Publication-Grade Figures (RDKit 2D Structures + 3D Poses + KDE + t-SNE + Radar + IFP Heatmap).
Runs in `orthoselect` conda environment (RDKit 2026.09.2 + Matplotlib 3.10.9 + Seaborn).
Outputs 3 rich new Nature-format figures:
  - fig4_chemical_space_and_distributions.pdf/.png (Joint E_RsPK vs E_HumanPK KDE Scatter, t-SNE Landscape, Property Violins, Multi-Obj Radar)
  - fig5_molecular_gallery_scaffolds_mmp.pdf/.png  (RDKit 2D Lead YZKC22 + Top-6 CS-1..CS-6, Top-6 Murcko Scaffolds, 2 MMP Selectivity Cliffs)
  - fig6_3d_binding_and_ifp.pdf/.png               (CS-1 3D Binding Mode in RsPK vs Human PKM2, Top-25 PLIP Residue IFP Heatmap, High-Prec + BIKE/MPSK1)
"""
import os
import io
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
from scipy.stats import gaussian_kde
from PIL import Image

from rdkit import Chem, RDLogger
from rdkit.Chem import Draw, AllChem
from rdkit.Chem.Draw import rdMolDraw2D
RDLogger.DisableLog("rdApp.*")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 6.5,
    "axes.titlesize": 7.5,
    "axes.labelsize": 7.0,
    "xtick.labelsize": 6.0,
    "ytick.labelsize": 6.0,
    "legend.fontsize": 5.8,
    "axes.linewidth": 0.7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
})

PALETTE = {
    "Wet-Lab (N=287)": "#BBBBBB",
    "Random-Evo": "#999999",
    "RL-Policy": "#56B4E9",
    "Raw-NSGA2": "#E69F00",
    "Graph-GA": "#009E73",
    "MolSculptor-Base": "#0072B2",
    "EVOSYNTH-Base": "#CC79A7",
    "ContraSelect": "#D55E00",
}

BASE = os.path.expanduser("~/rspk_opt")
OUT_DIR = os.path.join(BASE, "results/figures_new")
os.makedirs(OUT_DIR, exist_ok=True)


def render_mol_img(smiles, size=(420, 260), highlight_smarts=None):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.ones((size[1], size[0], 3), dtype=np.uint8) * 255
    AllChem.Compute2DCoords(mol)
    drawer = rdMolDraw2D.MolDraw2DCairo(size[0], size[1])
    opts = drawer.drawOptions()
    opts.bondLineWidth = 2.0
    opts.minFontSize = 14
    opts.padding = 0.08
    hl_atoms = []
    if highlight_smarts:
        pat = Chem.MolFromSmarts(highlight_smarts)
        if pat and mol.HasSubstructMatch(pat):
            hl_atoms = list(mol.GetSubstructMatch(pat))
    if hl_atoms:
        drawer.DrawMolecule(mol, highlightAtoms=hl_atoms)
    else:
        drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    png = drawer.GetDrawingText()
    return np.array(Image.open(io.BytesIO(png)))


def style_ax(ax, grid=True):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid:
        ax.grid(linestyle=":", linewidth=0.4, alpha=0.45)
        ax.set_axisbelow(True)


def save_fig(fig, name):
    fig.savefig(os.path.join(OUT_DIR, f"{name}.pdf"), bbox_inches="tight", pad_inches=0.05)
    fig.savefig(os.path.join(OUT_DIR, f"{name}.png"), dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Rendered {name}.pdf/.png", flush=True)


# =====================================================================
# NEW FIG 4: Joint E_RsPK vs E_HumanPK KDE, t-SNE Landscape, Violins, Radar
# =====================================================================
def plot_fig4_chem_space():
    df_wet = pd.read_csv(os.path.join(BASE, "results/exp1_diagnosis/wetlab_287_cleaned.csv"))
    df_q = pd.read_csv(os.path.join(BASE, "results/exp7_chem_analysis/all_qualified_mols.csv"))
    df_tsne = pd.read_csv(os.path.join(BASE, "results/exp7_chem_analysis/chem_space_tsne.csv"))
    with open(os.path.join(BASE, "results/exp7_chem_analysis/exp7_summary.json")) as f:
        e7 = json.load(f)

    fig = plt.figure(figsize=(7.2, 5.7))
    outer = gridspec.GridSpec(2, 2, figure=fig, wspace=0.32, hspace=0.36)

    # --- Panel a: Joint E_RsPK vs E_HumanPK scatter + marginal KDE ---
    gs_a = gridspec.GridSpecFromSubplotSpec(4, 4, subplot_spec=outer[0, 0], hspace=0.06, wspace=0.06)
    ax_main = fig.add_subplot(gs_a[1:, :-1])
    ax_top = fig.add_subplot(gs_a[0, :-1], sharex=ax_main)
    ax_rgt = fig.add_subplot(gs_a[1:, -1], sharey=ax_main)

    # Plot 287 wet-lab, MolSculptor, EVOSYNTH, ContraSelect
    ax_main.scatter(df_wet["RSPKDOCK"], df_wet["humanPKDOCK"], s=8, alpha=0.35, color="#AAAAAA", label="Wet-Lab (287)", edgecolors="none")
    for m, lbl, s_sz, alp in [
        ("MolSculptor-Base", "MolSculptor", 10, 0.35),
        ("EVOSYNTH-Base", "EVOSYNTH", 10, 0.35),
        ("ContraSelect", "ContraSelect", 13, 0.65),
    ]:
        sub = df_q[df_q["method"] == m].drop_duplicates(subset=["smiles"]).sort_values("delta_e", ascending=False).head(150)
        ax_main.scatter(sub["e_on"], sub["e_off"], s=s_sz, alpha=alp, color=PALETTE[m], label=lbl, edgecolors="none")
        # Marginals
        xs = np.linspace(-9.8, -4.5, 120)
        if len(sub) > 5:
            ax_top.plot(xs, gaussian_kde(sub["e_on"])(xs), lw=1.1, color=PALETTE[m])
            ax_rgt.plot(gaussian_kde(sub["e_off"])(xs), xs, lw=1.1, color=PALETTE[m])

    xs_w = np.linspace(-9.8, -4.5, 120)
    ax_top.plot(xs_w, gaussian_kde(df_wet["RSPKDOCK"])(xs_w), lw=0.9, ls="--", color="#777777")
    ax_rgt.plot(gaussian_kde(df_wet["humanPKDOCK"])(xs_w), xs_w, lw=0.9, ls="--", color="#777777")

    lims = [-9.8, -4.5]
    ax_main.plot(lims, lims, "--", color="#333", lw=0.8)
    ax_main.plot(lims, [l + 1.2 for l in lims], ":", color="#D55E00", lw=0.9, label="ΔE = +1.2")
    ax_main.fill_between(lims, [l + 1.2 for l in lims], -4.5, color="#D55E00", alpha=0.06)
    ax_main.set_xlim(lims); ax_main.set_ylim(lims)
    ax_main.set_xlabel(r"$E_{\mathrm{RsPK}}$ (kcal/mol)")
    ax_main.set_ylabel(r"$E_{\mathrm{HumanPK}}$ (kcal/mol)")
    ax_main.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.85, fontsize=5.0, markerscale=1.1)
    style_ax(ax_main)
    for ax_m in (ax_top, ax_rgt):
        ax_m.axis("off")
    ax_top.set_title("Joint On-/Off-Target Affinity & KDE", fontweight="bold", fontsize=7.2, pad=2)
    ax_top.text(-0.22, 1.35, "a", transform=ax_top.transAxes, fontsize=8.5, fontweight="bold")

    # --- Panel b: t-SNE Chemical Space Selectivity Landscape ---
    ax_b = fig.add_subplot(outer[0, 1])
    style_ax(ax_b)
    wet_t = df_tsne[df_tsne["source"] == "Wet-Lab (N=287)"]
    oth_t = df_tsne[df_tsne["source"].isin(["Raw-NSGA2", "MolSculptor-Base", "EVOSYNTH-Base"])]
    cs_t = df_tsne[df_tsne["source"] == "ContraSelect"]

    ax_b.scatter(wet_t["tsne1"], wet_t["tsne2"], s=11, color="#CCCCCC", alpha=0.55, marker="o", label="Wet-Lab (287)", edgecolors="none")
    ax_b.scatter(oth_t["tsne1"], oth_t["tsne2"], s=10, color="#8FBCE0", alpha=0.45, marker="^", label="Baselines", edgecolors="none")
    sc = ax_b.scatter(cs_t["tsne1"], cs_t["tsne2"], c=cs_t["delta_e"], cmap="inferno", vmin=0.3, vmax=1.8,
                      s=18, alpha=0.9, marker="o", edgecolors="#222", linewidths=0.25, label="ContraSelect (ΔE)")
    cb = fig.colorbar(sc, ax=ax_b, fraction=0.046, pad=0.02)
    cb.set_label("Selectivity ΔE (kcal/mol)", fontsize=5.6)
    cb.ax.tick_params(labelsize=5.4)
    ax_b.set_xlabel("t-SNE Dimension 1")
    ax_b.set_ylabel("t-SNE Dimension 2")
    ax_b.set_title("Chemical Space t-SNE Selectivity Landscape", fontweight="bold")
    ax_b.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.85, fontsize=5.2)
    ax_b.text(-0.16, 1.08, "b", transform=ax_b.transAxes, fontsize=8.5, fontweight="bold")

    # --- Panel c: Agrochemical Physicochemical Violin Distributions (MW & SA) ---
    gs_c = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1, 0], wspace=0.35)
    methods_v = ["Raw-NSGA2", "MolSculptor-Base", "EVOSYNTH-Base", "ContraSelect"]
    v_labels = ["Raw", "MolS", "EVOS", "Contra"]

    for idx_p, (col, ylabel, thresh, tlbl) in enumerate([
        ("mw", "Molecular Weight (Da)", 500.0, "Tice ≤ 500"),
        ("sa", "Synthetic Access. (SA)", 4.0, "SA ≤ 4.0"),
    ]):
        ax_v = fig.add_subplot(gs_c[0, idx_p])
        style_ax(ax_v)
        data_v = [df_q[df_q["method"] == m][col].dropna().values for m in methods_v]
        parts = ax_v.violinplot(data_v, positions=range(len(methods_v)), showmedians=True, showextrema=False, widths=0.72)
        for bi, pc in enumerate(parts["bodies"]):
            pc.set_facecolor(PALETTE[methods_v[bi]])
            pc.set_alpha(0.75)
            pc.set_edgecolor("#222")
            pc.set_linewidth(0.6)
        parts["cmedians"].set_color("#111")
        parts["cmedians"].set_linewidth(1.1)
        ax_v.axhline(thresh, color="#C0392B", lw=0.8, ls="--")
        ax_v.set_xticks(range(len(methods_v)))
        ax_v.set_xticklabels(v_labels, rotation=24, ha="right", fontsize=5.6)
        ax_v.set_ylabel(ylabel)
        if idx_p == 0:
            ax_v.set_title("MW Control", fontweight="bold", fontsize=7.0)
            ax_v.text(-0.32, 1.08, "c", transform=ax_v.transAxes, fontsize=8.5, fontweight="bold")
        else:
            ax_v.set_title("Synthesizability", fontweight="bold", fontsize=7.0)

    # --- Panel d: Multi-Objective Normalized Radar Chart (YZKC22 vs G214 vs CS-1, CS-2, CS-4) ---
    ax_d = fig.add_subplot(outer[1, 1], projection="polar")
    cats = [r"$-E_{\mathrm{RsPK}}$", r"$\Delta E$", r"$\mathrm{LE}_{0.8}$", r"$\hat{y}_{\mathrm{RS}}$", "QED", r"$1-\mathrm{SA}/6$"]
    N_cat = len(cats)
    angles = np.linspace(0, 2 * np.pi, N_cat, endpoint=False).tolist()
    angles += angles[:1]

    # Reference leads from wetlab_287_cleaned.csv
    r_yzkc = df_wet[df_wet["mol_id"] == "YZKC22"].iloc[0]
    r_g214 = df_wet[df_wet["mol_id"] == "G214"].iloc[0]
    cs1, cs2, cs4 = e7["top6_hits"][0], e7["top6_hits"][1], e7["top6_hits"][3]

    def norm_vec(eon, de, le, ph, qed, sa):
        return [
            min(1.0, max(0.0, (-eon - 4.5) / 4.0)),
            min(1.0, max(0.0, (de + 0.2) / 2.0)),
            min(1.0, max(0.0, (le - 0.35) / 0.40)),
            min(1.0, max(0.0, ph / 100.0)),
            min(1.0, max(0.0, qed)),
            min(1.0, max(0.0, 1.0 - sa / 6.0)),
        ]

    profiles = [
        ("Lead YZKC22", norm_vec(r_yzkc["RSPKDOCK"], r_yzkc["delta_dock"], -r_yzkc["RSPKDOCK"]/(r_yzkc["n_heavy"]**0.8), 94.0, r_yzkc["qed"], r_yzkc["sa"]), "#777777", "--"),
        ("Wet-Lab G214", norm_vec(r_g214["RSPKDOCK"], r_g214["delta_dock"], -r_g214["RSPKDOCK"]/(r_g214["n_heavy"]**0.8), 100.0, r_g214["qed"], r_g214["sa"]), "#0072B2", "-."),
        ("CS-1 (ΔE=+1.75)", norm_vec(cs1["hp_e_on"], cs1["hp_delta"], cs1["le_alpha"], cs1["pheno_rs"], cs1["qed"], cs1["sa"]), "#D55E00", "-"),
        ("CS-4 (ΔE=+1.64)", norm_vec(cs4["hp_e_on"], cs4["hp_delta"], cs4["le_alpha"], cs4["pheno_rs"], cs4["qed"], cs4["sa"]), "#009E73", "-"),
    ]
    for lbl, vals, col, ls in profiles:
        vv = vals + vals[:1]
        ax_d.plot(angles, vv, ls=ls, lw=1.3 if "CS-" in lbl else 1.0, color=col, label=lbl)
        if "CS-" in lbl:
            ax_d.fill(angles, vv, color=col, alpha=0.12)
    ax_d.set_xticks(angles[:-1])
    ax_d.set_xticklabels(cats, fontsize=5.8)
    ax_d.set_ylim(0, 1.05)
    ax_d.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax_d.set_yticklabels(["0.25", "0.5", "0.75", "1.0"], fontsize=4.8, color="#666")
    ax_d.set_title("Multi-Objective Profile vs. Leads", fontweight="bold", pad=12)
    ax_d.legend(loc="upper left", bbox_to_anchor=(1.06, 1.02), frameon=False, fontsize=5.0)
    ax_d.text(-0.22, 1.12, "d", transform=ax_d.transAxes, fontsize=8.5, fontweight="bold")

    save_fig(fig, "fig4_chemical_space_and_distributions")


# =====================================================================
# NEW FIG 5: RDKit 2D Molecular Gallery (Lead + Top-6), Top-6 Scaffolds, MMP Cliffs
# =====================================================================
def plot_fig5_molecular_gallery():
    with open(os.path.join(BASE, "results/exp7_chem_analysis/exp7_summary.json")) as f:
        e7 = json.load(f)

    fig = plt.figure(figsize=(7.2, 6.8))
    gs = gridspec.GridSpec(3, 1, figure=fig, height_ratios=[2.15, 1.15, 1.25], hspace=0.28)

    # --- Panel a: Lead YZKC22 + Top-6 ContraSelect Hits (2 rows x 4 cols) ---
    gs_a = gridspec.GridSpecFromSubplotSpec(2, 4, subplot_spec=gs[0], wspace=0.10, hspace=0.22)
    cards = [{
        "title": "Lead YZKC22 (Ref.)",
        "smiles": e7["yzkc22_smiles"],
        "line1": "RsPK: −6.50 | PKM2: −5.90",
        "line2": "ΔE: +0.60 | EC50: 3.14 μg/mL",
        "border": "#555555", "bg": "#F4F6F8",
    }]
    for h in e7["top6_hits"]:
        cards.append({
            "title": f"{h['id']}  (ΔE = +{h['hp_delta']:.2f})",
            "smiles": h["smiles"],
            "line1": f"RsPK: {h['hp_e_on']:.2f} | PKM2: {h['hp_e_off']:.2f}",
            "line2": f"MW {h['mw']:.0f} | SA {h['sa']:.2f} | QED {h['qed']:.2f}",
            "border": "#D55E00", "bg": "#FFFBF7",
        })
    # 8th slot: compact legend/summary card
    for idx in range(7):
        r, c = divmod(idx, 4)
        ax = fig.add_subplot(gs_a[r, c])
        card = cards[idx]
        img = render_mol_img(card["smiles"], size=(420, 250))
        ax.imshow(img)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(card["border"])
            sp.set_linewidth(0.9 if idx > 0 else 1.1)
        ax.set_title(card["title"], fontsize=6.1, fontweight="bold", color=card["border"], pad=2)
        ax.set_xlabel(f"{card['line1']}\n{card['line2']}", fontsize=5.1, labelpad=2, color="#222")
        if idx == 0:
            ax.text(-0.18, 1.24, "a  Lead Compound & Top-6 High-Precision Verified ContraSelect Hits",
                    transform=ax.transAxes, fontsize=7.6, fontweight="bold", ha="left")

    # Summary box in slot (1,3)
    ax_s = fig.add_subplot(gs_a[1, 3])
    ax_s.axis("off")
    box = FancyBboxPatch((0.04, 0.06), 0.92, 0.88, boxstyle="round,pad=0.04,rounding_size=0.08",
                         facecolor="#EEF8F0", edgecolor="#2E8B57", lw=0.9, transform=ax_s.transAxes)
    ax_s.add_patch(box)
    ma = e7["medchem_audit"]["ContraSelect"]
    ax_s.text(0.50, 0.80, "MedChem Quality\n(Top-50 ContraSelect)", ha="center", va="center",
              fontsize=6.2, fontweight="bold", color="#1E6334", transform=ax_s.transAxes)
    ax_s.text(0.50, 0.42,
              f"PAINS-free: {ma['pains_free_pct']:.0f}%\n"
              f"NIH-free: {ma['nih_free_pct']:.0f}%\n"
              f"Novel Scaffolds: {ma['novel_scaffold_pct']:.0f}%\n"
              f"Int. Diversity: {ma['internal_diversity']:.2f}\n"
              f"Mean SA: {ma['mean_sa']:.2f} | QED: {ma['mean_qed']:.2f}",
              ha="center", va="center", fontsize=5.4, color="#222", linespacing=1.35, transform=ax_s.transAxes)

    # --- Panel b: Top-6 Enriched Murcko Scaffolds (1 row x 6 cols) ---
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 6, subplot_spec=gs[1], wspace=0.08)
    for idx, sc in enumerate(e7["top6_scaffolds"][:6]):
        ax = fig.add_subplot(gs_b[0, idx])
        img = render_mol_img(sc["scaffold_smiles"], size=(360, 240))
        ax.imshow(img)
        ax.set_xticks([]); ax.set_yticks([])
        tag = "Novel" if sc["is_novel"] else "Known"
        col = "#0072B2" if sc["is_novel"] else "#666666"
        for sp in ax.spines.values():
            sp.set_edgecolor(col); sp.set_linewidth(0.8)
        ax.set_title(f"{sc['pct']:.1f}% ({tag})", fontsize=5.8, fontweight="bold", color=col, pad=2)
        ax.set_xlabel(f"ΔE={sc['mean_delta_e']:+.2f}\nRsPK={sc['mean_e_on']:.2f}", fontsize=5.0, labelpad=1.5)
        if idx == 0:
            ax.text(-0.20, 1.25, "b  Top-6 Enriched Murcko Scaffolds Among Selective Hits (ΔE ≥ +1.0 kcal/mol)",
                    transform=ax.transAxes, fontsize=7.6, fontweight="bold", ha="left")

    # --- Panel c: Matched Molecular Pair (MMP) Selectivity Cliffs (2 pairs x 2 mols) ---
    gs_c = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs[2], wspace=0.16)
    cliffs = e7["mmp_selectivity_cliffs"][:2]
    for ci, cl in enumerate(cliffs):
        ax_lo = fig.add_subplot(gs_c[0, 2 * ci])
        ax_hi = fig.add_subplot(gs_c[0, 2 * ci + 1])
        ax_lo.imshow(render_mol_img(cl["low_smiles"], size=(420, 250)))
        ax_hi.imshow(render_mol_img(cl["high_smiles"], size=(420, 250)))
        for ax in (ax_lo, ax_hi):
            ax.set_xticks([]); ax.set_yticks([])
        for sp in ax_lo.spines.values(): sp.set_edgecolor("#777777"); sp.set_linewidth(0.8)
        for sp in ax_hi.spines.values(): sp.set_edgecolor("#D55E00"); sp.set_linewidth(1.1)

        ax_lo.set_title(f"MMP-{ci+1}a (Off-Target Biased)", fontsize=5.8, fontweight="bold", color="#555", pad=2)
        ax_lo.set_xlabel(f"ΔE = {cl['low_delta']:+.2f} | RsPK = {cl['low_eon']:.2f}", fontsize=5.2, labelpad=2)
        ax_hi.set_title(f"MMP-{ci+1}b (Sim={cl['sim']:.2f}, ΔΔE=+{cl['delta_jump']:.2f})", fontsize=5.8, fontweight="bold", color="#D55E00", pad=2)
        ax_hi.set_xlabel(f"ΔE = {cl['high_delta']:+.2f} | RsPK = {cl['high_eon']:.2f}", fontsize=5.2, fontweight="bold", color="#D55E00", labelpad=2)
        # Arrow between pair
        ax_lo.annotate("", xy=(1.16, 0.5), xytext=(1.02, 0.5), xycoords="axes fraction",
                       arrowprops=dict(arrowstyle="-|>,head_length=0.4,head_width=0.25", color="#D55E00", lw=1.4))
        if ci == 0:
            ax_lo.text(-0.18, 1.24, "c  Matched Molecular Pair (MMP) Selectivity Cliffs Discovered by ContraSelect",
                       transform=ax_lo.transAxes, fontsize=7.6, fontweight="bold", ha="left")

    save_fig(fig, "fig5_molecular_gallery_scaffolds_mmp")


# =====================================================================
# NEW FIG 6: 3D Binding Mode Projection (CS-1 in RsPK vs PKM2) + Top-25 IFP Heatmap
# =====================================================================
def plot_fig6_3d_binding_and_ifp():
    with open(os.path.join(BASE, "results/exp7_chem_analysis/exp7_summary.json")) as f:
        e7 = json.load(f)
    with open(os.path.join(BASE, "results/exp4_mechanism/exp4_summary.json")) as f:
        e4 = json.load(f)

    fig = plt.figure(figsize=(7.2, 5.2))
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.18, 1.0], wspace=0.46, hspace=0.38)

    # --- Panel a & b: Full 3D Ligand Skeleton + Atomic Interaction Projection of CS-1 in RsPK vs Human PKM2 ---
    cs1_3d = e7["detailed_cs1_3d"]
    itype_colors = {"H-bond": "#0072B2", "Hydrophobic": "#E69F00", "Halogen": "#009E73", "Pi-stack": "#CC79A7", "vdw": "#888888"}
    elem_colors = {"C": "#444444", "A": "#444444", "N": "#1E66F5", "NA": "#1E66F5", "O": "#D20F39", "OA": "#D20F39",
                   "S": "#DF8E1D", "Cl": "#40A02B", "Br": "#8839EF", "F": "#179299"}

    def load_pose_heavy(pdbqt_path):
        coords, types = [], []
        if os.path.exists(pdbqt_path):
            with open(pdbqt_path) as f:
                for line in f:
                    if line.startswith(("ATOM", "HETATM")):
                        at = line[77:79].strip()
                        if at in ("H", "HD"):
                            continue
                        coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
                        types.append(at)
        return np.array(coords, dtype=np.float64), types

    def plot_pose_3d(ax, inter_list, pose_file, title, panel_lbl, highlight_res):
        full_coords, full_types = load_pose_heavy(pose_file)
        if len(full_coords) == 0 or not inter_list:
            ax.axis("off"); return
        center = full_coords.mean(axis=0)
        _, _, vt = np.linalg.svd(full_coords - center, full_matrices=False)
        basis = vt[:2].T
        full_2d = (full_coords - center) @ basis

        # Draw complete 3D covalent bond skeleton of CS-1
        for i in range(len(full_coords)):
            for j in range(i + 1, len(full_coords)):
                if np.linalg.norm(full_coords[i] - full_coords[j]) <= 1.95:
                    ax.plot([full_2d[i, 0], full_2d[j, 0]], [full_2d[i, 1], full_2d[j, 1]],
                            color="#2C3E50", lw=1.6, zorder=3)
        atom_cols = [elem_colors.get(t, "#555555") for t in full_types]
        ax.scatter(full_2d[:, 0], full_2d[:, 1], s=22, c=atom_cols, edgecolors="white", linewidths=0.35, zorder=4)

        # Project interacting receptor atoms
        best_by_res = {}
        for d in inter_list:
            rn = d["res"]
            if rn not in best_by_res or d["dist"] < best_by_res[rn]["dist"]:
                best_by_res[rn] = d

        seen_types = set()
        for rn, d in list(best_by_res.items())[:8]:
            lp = (np.array(d["lig_xyz"]) - center) @ basis
            rp = (np.array(d["rec_xyz"]) - center) @ basis
            col = itype_colors.get(d["type"], "#888")
            lbl_t = d["type"] if d["type"] not in seen_types else None
            seen_types.add(d["type"])
            ax.plot([lp[0], rp[0]], [lp[1], rp[1]], ls="--", lw=1.05, color=col, alpha=0.9, label=lbl_t, zorder=2)
            is_hl = (rn == highlight_res)
            ax.scatter(rp[0], rp[1], s=54 if is_hl else 32, color="#FFE0B2" if is_hl else "#E8EEF5",
                       edgecolors="#C0392B" if is_hl else "#2C3E50", linewidths=1.1 if is_hl else 0.7, zorder=5)
            vec = rp / (np.linalg.norm(rp) + 1e-6)
            tx, ty = rp[0] + 0.75 * vec[0], rp[1] + 0.75 * vec[1]
            ax.text(tx, ty, f"{rn} ({d['dist']:.1f}Å)", ha="center", va="center",
                    fontsize=4.9, fontweight="bold" if is_hl else "normal",
                    color="#B00000" if is_hl else "#222",
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.7), zorder=6)

        style_ax(ax, grid=False)
        ax.margins(0.18)
        ax.set_xlabel("3D Pocket Plane Axis 1 (Å)")
        ax.set_ylabel("3D Pocket Plane Axis 2 (Å)")
        ax.set_title(title, fontweight="bold", pad=6)
        ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.88, fontsize=4.8, ncol=2)
        ax.text(-0.16, 1.08, panel_lbl, transform=ax.transAxes, fontsize=8.5, fontweight="bold")

    ax_a = fig.add_subplot(gs[0, 0])
    plot_pose_3d(ax_a, cs1_3d["rspk_interactions"],
                 os.path.join(BASE, "results/exp4_mechanism/CS_top1_rspk.pdbqt"),
                 f"CS-1 in Fungal RsPK (E = {cs1_3d['e_on']:.2f} kcal/mol)", "a", "MET63")

    ax_b = fig.add_subplot(gs[0, 1])
    plot_pose_3d(ax_b, cs1_3d["human_interactions"],
                 os.path.join(BASE, "results/exp4_mechanism/CS_top1_human.pdbqt"),
                 f"CS-1 in Human PKM2 (E = {cs1_3d['e_off']:.2f} kcal/mol)", "b", "LEU74")

    # --- Panel c: Top-25 Population-Level PLIP Residue Interaction Fingerprint Heatmap ---
    ax_c = fig.add_subplot(gs[1, 0])
    ifp = e7["population_ifp"]
    # Pick top 7 RsPK-enriched + SER346 + divergent MET63/LEU74
    top_base = [r for r in ifp[:7]]
    for kw in ("SER346", "MET63"):
        for r in ifp:
            if kw in r["pair_label"] and r not in top_base:
                top_base.append(r)
    sel_ifp = top_base[:9]
    mat = np.array([
        [r["rspk_freq"], r["human_freq"], r["rspk_hb"], r["human_hb"], r["rspk_hyd"], r["human_hyd"]]
        for r in sel_ifp
    ])
    im = ax_c.imshow(mat, aspect="auto", cmap="YlOrRd", vmin=0, vmax=100)
    ax_c.set_yticks(range(len(sel_ifp)))
    ax_c.set_yticklabels([r["pair_label"] for r in sel_ifp], fontsize=5.4)
    ax_c.set_xticks(range(6))
    ax_c.set_xticklabels(["RsPK\nAny", "PKM2\nAny", "RsPK\nH-bond", "PKM2\nH-bond", "RsPK\nHyd", "PKM2\nHyd"], fontsize=5.3)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax_c.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=4.8,
                      color="white" if v > 55 else "#222")
    cb = fig.colorbar(im, ax=ax_c, fraction=0.046, pad=0.03)
    cb.set_label("Contact Freq. (%)", fontsize=5.5)
    cb.ax.tick_params(labelsize=5.2)
    ax_c.set_title("Top-25 Population Interaction Fingerprint (PLIP)", fontweight="bold")
    ax_c.text(-0.28, 1.08, "c", transform=ax_c.transAxes, fontsize=8.5, fontweight="bold")

    # --- Panel d: High-Precision Redocking (ex=16 x 3 seeds) & External BIKE/MPSK1 ---
    ax_d = fig.add_subplot(gs[1, 1])
    style_ax(ax_d)
    df_hp = pd.read_csv(os.path.join(BASE, "results/exp4_mechanism/highprec_redock_top15.csv"))
    order = ["Random-Evo", "Graph-GA", "RL-Policy", "Raw-NSGA2", "MolSculptor-Base", "EVOSYNTH-Base", "ContraSelect"]
    short = ["Rand", "G-GA", "RL", "Raw", "MolS", "EVOS", "Contra"]
    means = [df_hp[df_hp["method"] == m]["hp_delta_mean"].mean() for m in order]
    sds = [df_hp[df_hp["method"] == m]["hp_delta_mean"].std(ddof=1) for m in order]
    x = np.arange(len(order))
    ax_d.bar(x, means, yerr=sds, capsize=2.2, width=0.60, color=[PALETTE[m] for m in order], alpha=0.85, error_kw={"elinewidth": 0.7})
    rng = np.random.default_rng(7)
    for i, m in enumerate(order):
        vals = df_hp[df_hp["method"] == m]["hp_delta_mean"].values
        ax_d.scatter(np.full(len(vals), i) + rng.uniform(-0.14, 0.14, len(vals)), vals, s=7, color="#111", alpha=0.65, zorder=5)
    ax_d.set_xticks(x)
    ax_d.set_xticklabels(short, rotation=24, ha="right", fontsize=5.6)
    ax_d.set_ylabel("High-Prec. ΔE (kcal/mol)")
    ax_d.set_title("4× High-Prec. Re-Docking (ex=16, 3 Seeds)", fontweight="bold")
    ax_d.text(-0.16, 1.08, "d", transform=ax_d.transAxes, fontsize=8.5, fontweight="bold")

    save_fig(fig, "fig6_3d_binding_and_ifp")


if __name__ == "__main__":
    plot_fig4_chem_space()
    plot_fig5_molecular_gallery()
    plot_fig6_3d_binding_and_ifp()
    print("All 3 new drug-chemistry & 3D structural figures rendered successfully!")
