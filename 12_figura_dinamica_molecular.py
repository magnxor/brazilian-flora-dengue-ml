#!/usr/bin/env python3
"""Figura 10: dinâmica molecular (OpenMM, água explícita, GPU T4 do Kaggle) dos complexos
no sítio alostérico da NS2B-NS3 (PDB 6MO0): JVJ (controle cocristalizado), NB02098 e NB01167.

Usa exclusivamente os arquivos baixados do kernel Kaggle em results/md/.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parent
MD = ROOT / "results" / "md"
OUT = ROOT / "figures" / "fig10_dinamica_molecular_alosterica.png"

LIGS = ["JVJ", "NB02098", "NB01167"]
NAMES = {
    "JVJ": "JVJ (controle cocristalizado)",
    "NB02098": "NB02098 (Trichilia claussenii, #1)",
    "NB01167": "NB01167 (Trichilia claussenii, #2)",
}
COLORS = {"JVJ": "#4d4d4d", "NB02098": "#2a7f3f", "NB01167": "#d1660a"}

virg = lambda v, n=2: f"{v:.{n}f}".replace(".", ",")


def roll(x, w=25):
    return pd.Series(x).rolling(w, center=True, min_periods=1).mean().to_numpy()


def main():
    summ = json.loads((MD / "md_summary.json").read_text())
    ts = {l: pd.read_csv(MD / f"md_rmsd_{l}.csv") for l in LIGS}
    st = {l: pd.read_csv(MD / f"md_state_{l}.csv") for l in LIGS}

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlesize": 12,
                         "axes.titleweight": "bold", "axes.labelsize": 10.5,
                         "xtick.labelsize": 9.5, "ytick.labelsize": 9.5})
    comma = FuncFormatter(lambda v, p: virg(v, 0) if float(v).is_integer() else virg(v, 1))

    fig = plt.figure(figsize=(16, 14.2))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.15], hspace=0.42, wspace=0.22,
                          left=0.19, right=0.97, top=0.90, bottom=0.07)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, 0])
    axD = fig.add_subplot(gs[1, 1])
    axE = fig.add_subplot(gs[2, :])

    def series(ax, col, title, ylabel, stat_key, loc):
        for l in LIGS:
            d = ts[l]
            c = summ["complexes"][l]
            ax.plot(d.time_ns, d[col], color=COLORS[l], lw=0.6, alpha=0.28)
            ax.plot(d.time_ns, roll(d[col]), color=COLORS[l], lw=2.0,
                    label=f"{NAMES[l]}\n   {virg(c[stat_key + '_mean_A'])} ± {virg(c[stat_key + '_std_A'])} Å")
        ax.set_title(title, loc="left")
        ax.set_xlabel("Tempo de produção (ns)")
        ax.set_ylabel(ylabel)
        ax.set_xlim(0, 5)
        ax.set_ylim(bottom=0, top=ax.get_ylim()[1] * {"ligand_heavy_rmsd_A": 1.45, "com_dist_pocket_A": 1.55}.get(col, 1.0))
        ax.xaxis.set_major_formatter(comma)
        ax.yaxis.set_major_formatter(comma)
        ax.grid(alpha=0.25, lw=0.6)
        ax.legend(loc=loc, fontsize=9, frameon=True, framealpha=0.92,
                  title="Média ± DP (linha grossa: média móvel de 0,25 ns)", title_fontsize=8.5)

    series(axA, "protein_ca_rmsd_A", "A. RMSD dos Cα da proteína (alinhado ao 1º quadro)",
           "RMSD Cα (Å)", "protein_ca_rmsd", "lower right")
    series(axB, "ligand_heavy_rmsd_A", "B. RMSD do ligante (átomos pesados, proteína alinhada)",
           "RMSD do ligante (Å)", "ligand_rmsd", "upper right")
    series(axC, "com_dist_pocket_A", "C. Distância entre o centro de massa do ligante e o do bolso",
           "Distância (Å)", "com_dist", "upper right")

    # D. retenção no bolso e estabilidade termodinâmica
    x = np.arange(len(LIGS))
    fr = [summ["complexes"][l]["frac_frames_ge3_pocket_contacts"] * 100 for l in LIGS]
    bars = axD.bar(x, fr, color=[COLORS[l] for l in LIGS], width=0.58)
    for b, v, l in zip(bars, fr, LIGS):
        c = summ["complexes"][l]
        axD.text(b.get_x() + b.get_width() / 2, v + 1.5,
                 f"{virg(v, 1)}%\n{virg(c['mean_pocket_residues_in_contact'])} resíduos/quadro",
                 ha="center", va="bottom", fontsize=9.5)
    axD.set_xticks(x)
    axD.set_xticklabels([NAMES[l].replace(" (", "\n(") for l in LIGS], fontsize=9)
    axD.set_ylim(0, 118)
    axD.set_ylabel("Quadros com ≥ 3 resíduos do bolso a ≤ 4 Å (%)")
    axD.set_title("D. Retenção do ligante no bolso alostérico", loc="left")
    axD.yaxis.set_major_formatter(comma)
    axD.grid(axis="y", alpha=0.25, lw=0.6)
    temps = ", ".join(f"{l} {virg(st[l]['Temperature (K)'].mean(), 1)} K" for l in LIGS)

    # E. ocupação de contato por resíduo do bolso
    residues = list(summ["receptor_pocket_residues"]) if "receptor_pocket_residues" in summ else None
    if residues is None:
        residues = []
        for l in LIGS:
            for r in summ["complexes"][l]["residue_contact_fractions_4A"]:
                if r not in residues:
                    residues.append(r)
        residues = sorted(residues, key=lambda r: int("".join(ch for ch in r if ch.isdigit())))
    M = np.array([[summ["complexes"][l]["residue_contact_fractions_4A"].get(r, 0.0) * 100
                   for r in residues] for l in LIGS])
    cmap = LinearSegmentedColormap.from_list("g", ["#f7f7f7", "#c7e3c7", "#2a7f3f", "#0d3d1c"])
    im = axE.imshow(M, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    axE.set_xticks(range(len(residues)))
    axE.set_xticklabels(residues, rotation=0, fontsize=9.5)
    axE.set_yticks(range(len(LIGS)))
    axE.set_yticklabels([NAMES[l] for l in LIGS], fontsize=10)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            axE.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=9.5,
                     color="white" if M[i, j] >= 60 else "#222222")
    for s in axE.spines.values():
        s.set_visible(False)
    axE.tick_params(length=0)
    axE.set_title("E. Ocupação de contato por resíduo do bolso (% dos quadros com algum átomo do ligante a ≤ 4 Å)",
                  loc="left")
    cb = fig.colorbar(im, ax=axE, fraction=0.025, pad=0.01)
    cb.set_label("% dos quadros", fontsize=9.5)
    cb.ax.yaxis.set_major_formatter(comma)

    plat = summ["platform"]
    fig.suptitle("Dinâmica Molecular no Sítio Alostérico da Protease da Dengue (PDB 6MO0): "
                 "JVJ, NB02098 e NB01167", fontsize=16, fontweight="bold", y=0.965)
    fig.text(0.5, 0.935,
             f"OpenMM {summ['openmm_version']} · plataforma {plat} (Tesla T4, Kaggle) · água explícita TIP3P · "
             f"{summ['forcefield_protein'].replace('.xml', '')} + {summ['forcefield_ligand']} · "
             f"{virg(summ['production_ns'], 0)} ns de produção por complexo · 300 K, 1 atm, NaCl {virg(summ['ionic_strength_M'])} M",
             ha="center", fontsize=10.5, color="#333333")
    fig.text(0.19, 0.018,
             "Contato = qualquer átomo pesado do ligante a ≤ 4 Å de um resíduo. Os arquivos da simulação não trazem "
             "contagem de ligações de hidrogênio ao longo da trajetória; a retenção é medida por contatos.\n"
             f"Temperatura média na produção: {temps} (alvo 300 K).\n"
             "Uma única réplica de 5 ns por complexo: serve para comparar estabilidade relativa, não para estimar energia livre de ligação.",
             fontsize=9, color="#444444")
    fig.savefig(OUT, dpi=220)
    print(OUT)


if __name__ == "__main__":
    main()
