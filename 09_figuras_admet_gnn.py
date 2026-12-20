"""
09 - Figuras da Etapa 2A (PNG, 220 dpi, pt-BR).
fig4_gnn_vs_classico.png  GNN vs. modelos clássicos nos 3 splits (PR-AUC e ROC-AUC, média ± dp dos 5 folds)
fig5_perfil_admet.png     perfil ADMET previsto das top 12 candidatas limpas da flora brasileira
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
FIG = ROOT / "figures"
DPI = 220
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.7,
})
SPLITS = ["aleatorio", "scaffold", "cluster_tanimoto"]
SPLIT_LABEL = {"aleatorio": "Split aleatório", "scaffold": "Scaffold split", "cluster_tanimoto": "Cluster Tanimoto"}
MODELOS = ["RegressaoLogistica", "RandomForest", "LightGBM", "MLP", "GNN_GINE"]
CORES = {"RegressaoLogistica": "#4c72b0", "RandomForest": "#dd8452", "LightGBM": "#55a868",
         "MLP": "#c44e52", "GNN_GINE": "#8172b3"}
NOME = {"RegressaoLogistica": "Regressão logística", "RandomForest": "Random Forest", "LightGBM": "LightGBM",
        "MLP": "MLP", "GNN_GINE": "GNN (GINE)"}

import sys
if "--fig5" not in sys.argv:
    comp = pd.read_csv(RES / "gnn" / "gnn_vs_classical_comparison.csv")
    base_pr = float(pd.read_csv(ROOT / "data" / "chembl_dengue_clean.csv")["active"].mean())
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    w = 0.16
    x = np.arange(len(SPLITS))
    for ax, met, titulo in [(axes[0], "pr_auc", "PR-AUC (média dos 5 folds)"),
                            (axes[1], "roc_auc", "ROC-AUC (média dos 5 folds)")]:
        for j, m in enumerate(MODELOS):
            vals, errs = [], []
            for s in SPLITS:
                r = comp[(comp["split"] == s) & (comp["modelo"] == m)].iloc[0]
                vals.append(r[f"{met}_media"]); errs.append(r[f"{met}_dp"])
            pos = x + (j - 2) * w
            ax.bar(pos, vals, w * 0.92, yerr=errs, capsize=2.5, color=CORES[m], label=NOME[m],
                   edgecolor="black" if m == "GNN_GINE" else "none", linewidth=0.8,
                   error_kw={"elinewidth": 0.8})
            for p, v, e in zip(pos, vals, errs):
                ax.text(p, v + e + 0.012, f"{v:.3f}".replace(".", ","), ha="center", va="bottom",
                        fontsize=6.8, rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels([SPLIT_LABEL[s] for s in SPLITS])
        ax.set_title(titulo, fontsize=11)
        ax.set_ylim(0, 1.16)
        ax.grid(axis="x", visible=False)
    if True:
        axes[0].axhline(base_pr, color="#555555", ls="--", lw=1)
        axes[0].text(2.48, base_pr + 0.012, f"acaso = {base_pr:.3f}".replace(".", ","), ha="right",
                     va="bottom", fontsize=8, color="#555555")
        axes[1].axhline(0.5, color="#555555", ls="--", lw=1)
        axes[1].text(0.5, -0.11, "linha tracejada: acaso = 0,500", ha="center", va="top", fontsize=8.5,
                 color="#555555", transform=axes[1].transAxes)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("GNN contra modelos clássicos na classificação de ativos da protease da Dengue\n"
                 "mesmos 5 folds em cada split; barras de erro = desvio-padrão entre folds", fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(FIG / "fig4_gnn_vs_classico.png", dpi=DPI)
    plt.close(fig)
    

# ---------------- fig 5
top = pd.read_csv(RES / "admet" / "top_candidates_admet_profile.csv").sort_values("rank").head(12)
labels = []
for _, r in top.iterrows():
    nome = r["nome"] if isinstance(r["nome"], str) else r["nubbe_id"]
    nome = nome.split(";")[0].strip()
    if len(nome) > 34:
        nome = nome[:32] + "…"
    org = str(r["organismos"]).split(";")[0].strip()
    labels.append(f"{int(r['rank'])}. {nome}\n     {org}")

cols = [("prob_ativo_media", "Atividade\nDengue", False),
        ("DILI_prob", "DILI\n(fígado)", True),
        ("AMES_prob", "AMES\n(mutagênico)", True),
        ("hERG_prob", "hERG\n(coração)", True),
        ("HIA_Hou_prob", "HIA\n(absorção)", False),
        ("QED", "QED", False)]
M = top[[c for c, _, _ in cols]].values.astype(float)
# matriz de "risco": para endpoints de toxicidade é a própria probabilidade;
# para atividade/absorção/QED, valores altos são bons (cor invertida só na leitura, não no número)
fig, ax = plt.subplots(figsize=(10.5, 8.2))
for i in range(M.shape[0]):
    for j, (c, _, risco) in enumerate(cols):
        v = M[i, j]
        # escala de cor: vermelho = pior, verde = melhor
        score = v if risco else 1 - v
        cmap = plt.get_cmap("RdYlGn_r")
        ax.add_patch(plt.Rectangle((j, i), 1, 1, color=cmap(0.15 + 0.7 * score), ec="white", lw=2))
        txt = f"{v:.2f}".replace(".", ",")
        flag = ""
        if c.endswith("_prob") and c.split("_")[0] in ("DILI", "AMES", "hERG", "HIA") or c == "HIA_Hou_prob":
            key = c.replace("_prob", "")
            if bool(top.iloc[i].get(f"{key}_no_dataset", False)):
                flag = "*"
        peso = "bold" if (risco and v >= 0.5) or (c == "HIA_Hou_prob" and v < 0.5) else "normal"
        ax.text(j + 0.5, i + 0.5, txt + flag, ha="center", va="center", fontsize=10, fontweight=peso)
ax.set_xlim(0, len(cols))
ax.set_ylim(M.shape[0], 0)
ax.set_xticks(np.arange(len(cols)) + 0.5)
ax.set_xticklabels([t for _, t, _ in cols], fontsize=10)
ax.xaxis.tick_top()
ax.set_yticks(np.arange(M.shape[0]) + 0.5)
ax.set_yticklabels(labels, fontsize=8.8)
ax.tick_params(length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.grid(False)
ax.set_title("Perfil ADMET previsto das 12 primeiras candidatas limpas da flora brasileira\n"
             "probabilidade média de 6 modelos (3 seeds × Random Forest e LightGBM) treinados nos dados do TDC",
             fontsize=11.5, pad=34)
nota = ("Verde = favorável, vermelho = desfavorável. Em negrito: probabilidade ≥ 0,50 de toxicidade (DILI, AMES, hERG) ou < 0,50 de absorção.\n"
        "Atividade Dengue = probabilidade prevista de inibir a protease NS2B-NS3 (Etapa 1). * = a molécula está no próprio dataset do endpoint "
        "(predição feita pelo modelo final, não é teste cego).\nPredições computacionais; a maioria das plantas tem Tanimoto < 0,4 com os dados de DILI, hERG e HIA.")
fig.text(0.01, 0.01, nota, fontsize=8, va="bottom", color="#333333")
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(FIG / "fig5_perfil_admet.png", dpi=DPI)
plt.close(fig)
print("ok")
