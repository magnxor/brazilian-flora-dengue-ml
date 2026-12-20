"""
05 - Gera os gráficos em pt-BR (PNG, 220 dpi) em figures/.

fig1_vazamento_validacao.png       queda das métricas do split aleatório para scaffold e cluster Tanimoto
fig2_triagem_flora_brasileira.png  dispersão das moléculas isoladas de plantas do NuBBE_DB
fig3_top_candidatas_2d.png         estruturas 2D das top 6 candidatas limpas
"""
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image, ImageDraw, ImageFont
from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem.Draw import rdMolDraw2D

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
DPI = 220

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#e3e3e3",
    "grid.linewidth": 0.7,
})

SPLITS = ["aleatorio", "scaffold", "cluster_tanimoto"]
SPLIT_LABEL = {"aleatorio": "Split\naleatório", "scaffold": "Scaffold\nsplit", "cluster_tanimoto": "Cluster\nTanimoto"}
CORES = {
    "RegressaoLogistica": "#4c72b0",
    "Ridge": "#4c72b0",
    "RandomForest": "#dd8452",
    "LightGBM": "#55a868",
    "MLP": "#c44e52",
}
NOME = {"RegressaoLogistica": "Regressão logística", "Ridge": "Ridge", "RandomForest": "Random Forest",
        "LightGBM": "LightGBM", "MLP": "MLP"}


def virg(x, casas=2):
    return f"{x:.{casas}f}".replace(".", ",")


# ====================================================================== Figura 1
summ = pd.read_csv(RES / "validation_summary.csv")


def barras(ax, tarefa, metrica, modelos, titulo, ylabel, ymin=None):
    df = summ[summ.tarefa == tarefa]
    larg = 0.8 / len(modelos)
    x = np.arange(len(SPLITS))
    for i, m in enumerate(modelos):
        vals = [float(df[(df.split == s) & (df.modelo == m)][f"{metrica}_media"].iloc[0]) for s in SPLITS]
        dps = [float(df[(df.split == s) & (df.modelo == m)][f"{metrica}_dp"].iloc[0]) for s in SPLITS]
        pos = x + (i - (len(modelos) - 1) / 2) * larg
        ax.bar(pos, vals, larg * 0.92, yerr=dps, capsize=2.5, color=CORES[m], label=NOME[m],
               error_kw={"elinewidth": 0.8, "ecolor": "#444444"})
        for p, v, d in zip(pos, vals, dps):
            if v >= 0:
                ax.text(p, v + d + 0.015, virg(v), ha="center", va="bottom", fontsize=6.8)
            else:
                ax.text(p, v - d - 0.015, virg(v), ha="center", va="top", fontsize=6.8)
    ax.set_xticks(x)
    ax.set_xticklabels([SPLIT_LABEL[s] for s in SPLITS])
    ax.set_title(titulo, loc="left", fontsize=11, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)
    if ymin is not None:
        ax.set_ylim(bottom=ymin)


fig, (a, b) = plt.subplots(1, 2, figsize=(13, 6.2))
barras(a, "classificacao", "pr_auc", ["RegressaoLogistica", "RandomForest", "LightGBM", "MLP"],
       "A  Classificação: ativo se IC50 ≤ 10 µM", "PR-AUC (média de 5 folds ± desvio)", ymin=0)
prev = 252 / 3070
a.axhline(prev, color="#555555", ls="--", lw=1)
a.text(2.48, prev + 0.012, f"acaso = {virg(prev, 3)}", ha="right", va="bottom", fontsize=8, color="#555555")
a.set_ylim(0, 1.0)
a.legend(frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(0.0, 1.0), fontsize=9,
         borderaxespad=0.2, handlelength=1.4, columnspacing=1.2)
a.set_title("A  Classificação: ativo se IC50 ≤ 10 µM", loc="left", fontsize=11, fontweight="bold", pad=24)

barras(b, "regressao", "r2", ["Ridge", "RandomForest", "LightGBM"],
       "B  Regressão de pIC50 (947 moléculas com medida exata)", "R² (média de 5 folds ± desvio)")
b.axhline(0, color="#555555", lw=0.8)
b.set_ylim(-0.05, 0.8)
b.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0.0, 1.0), fontsize=9,
         borderaxespad=0.2, handlelength=1.4, columnspacing=1.2)
b.set_title("B  Regressão de pIC50 (947 moléculas com medida exata)", loc="left", fontsize=11, fontweight="bold", pad=24)

fig.suptitle("O split aleatório infla as métricas: a queda aparece quando moléculas parecidas\nnão podem ficar ao mesmo tempo no treino e no teste",
             fontsize=12.5, y=0.985)
fig.text(0.01, 0.012,
         "Dados: ChEMBL 37, protease NS2B-NS3 do vírus da Dengue. Cluster Tanimoto = agrupamento de Butina com similaridade 0,6.\n"
         "A MLP da regressão ficou com R² ≤ 0 em todos os splits e foi omitida do painel B.",
         fontsize=8, color="#444444", va="bottom")
fig.tight_layout(rect=(0, 0.055, 1, 0.93))
fig.savefig(FIG / "fig1_vazamento_validacao.png", dpi=DPI)
plt.close(fig)

# ====================================================================== Figura 2
scr = pd.read_csv(RES / "nubbe_screening_all.csv")
top = pd.read_csv(RES / "nubbe_top_candidates.csv")
pl = scr[scr.isolado_de_planta.astype(bool)].copy()

pains = pl.pains.astype(bool)
limpa = (~pains) & pl.passa_filtros.astype(bool) & pl.dentro_dominio.astype(bool) & ~pl.identica_ao_treino.astype(bool)
fora = ~pains & ~limpa

fig, ax = plt.subplots(figsize=(11, 7.2))
ax.scatter(pl.loc[fora, "tanimoto_max_treino"], pl.loc[fora, "prob_ativo_media"], s=16, c="#b0b0b0", alpha=0.55,
           linewidths=0, label=f"Sem alerta PAINS, mas fora do domínio ou reprovada nos filtros ({int(fora.sum())})")
ax.scatter(pl.loc[pains, "tanimoto_max_treino"], pl.loc[pains, "prob_ativo_media"], s=26, c="#d62728", alpha=0.75,
           marker="x", linewidths=1.1, label=f"Com alerta PAINS ({int(pains.sum())})")
ax.scatter(pl.loc[limpa, "tanimoto_max_treino"], pl.loc[limpa, "prob_ativo_media"], s=42, c="#1f77b4", alpha=0.9,
           edgecolors="white", linewidths=0.5, label=f"Candidata limpa dentro do domínio ({int(limpa.sum())})")

# moléculas que já estão no conjunto de treino
no_treino = pl[pl.identica_ao_treino.astype(bool)]
ax.scatter(no_treino.tanimoto_max_treino, no_treino.prob_ativo_media, s=90, facecolors="none", edgecolors="#222222",
           linewidths=1.3, label=f"Já presente no treino do ChEMBL ({len(no_treino)})")

ax.axvline(0.4, color="#1f77b4", ls=":", lw=1.2)
ax.text(0.41, 0.62, "limite do domínio\nde aplicabilidade\n(Tanimoto ≥ 0,4)", fontsize=8.5, color="#1f77b4", va="top")

# anotações: top 4 do ranking + miricetina e quercetina (PAINS)
anot = [
    ("NB02319", "Kaempferol", (12, 6)),
    ("NB01558", "Rhamnocitrin", (14, 10)),
    ("NB01478", "Isorhamnetin", (14, -4)),
    ("NB02320", "3,7,4'-tri-hidroxiflavona", (-10, 16)),
    ("NB02317", "Miricetina (no treino, PAINS)", (-12, 8)),
    ("NB02318", "Quercetina (PAINS)", (-12, -14)),
]
for nid, rotulo, (dx, dy) in anot:
    r = pl[pl.nubbe_id == nid]
    if r.empty:
        continue
    xx, yy = float(r.tanimoto_max_treino.iloc[0]), float(r.prob_ativo_media.iloc[0])
    ha = "left" if dx > 0 else "right"
    ax.annotate(rotulo, (xx, yy), xytext=(dx, dy), textcoords="offset points", fontsize=9, ha=ha,
                arrowprops={"arrowstyle": "-", "color": "#333333", "lw": 0.7})

ax.set_xlim(0.03, 1.04)
ax.set_ylim(-0.03, 1.0)
ax.set_xlabel("Similaridade de Tanimoto máxima com alguma molécula do treino (ECFP4)")
ax.set_ylabel("Probabilidade prevista de atividade (média do ensemble)")
fig.suptitle(f"Triagem de {len(pl)} moléculas isoladas de plantas do NuBBE_DB contra a protease NS2B-NS3 da Dengue",
             x=0.01, ha="left", fontsize=12, fontweight="bold")
ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=9, borderaxespad=0.3)
fig.text(0.01, 0.012,
         "Candidata limpa = sem alerta PAINS, no máximo 1 violação de Lipinski, QED ≥ 0,4, Tanimoto máximo ≥ 0,4 e ausente do treino.\n"
         "Triagem computacional de hipóteses para testar em bancada; não é validação clínica.",
         fontsize=8, color="#444444", va="bottom")
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(FIG / "fig2_triagem_flora_brasileira.png", dpi=DPI)
plt.close(fig)

# ====================================================================== Figura 3
top6 = top.head(6)
NOMES_PT = {
    "Kaempferol": "Kaempferol",
    "Rhamnocitrin, 7-O-methylkaempferol": "Rhamnocitrin",
    "3,7,4'-trihydroxyflavone": "3,7,4'-tri-hidroxiflavona",
    "Isorhamnetin": "Isorhamnetin",
    "3,7-dihydroxyflavone": "3,7-di-hidroxiflavona",
    "Chrysin": "Chrysin",
}


def nome_curto(n, nid):
    if not isinstance(n, str) or not n.strip():
        return nid
    return NOMES_PT.get(n, n.split(";")[0].strip())


def especie(o):
    if not isinstance(o, str) or not o.strip():
        return "espécie não informada"
    partes = [p.strip() for p in o.split(";") if p.strip()]
    s = partes[0]
    if len(partes) > 1:
        s += f" (+{len(partes) - 1})"
    return s


COLS, LARG, ALT, LEG = 3, 520, 400, 150
rows = int(np.ceil(len(top6) / COLS))
W, H = COLS * LARG, rows * (ALT + LEG) + 90 + 40
canvas = Image.new("RGB", (W, H), "white")
dr = ImageDraw.Draw(canvas)
f_tit = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 30)
f_nome = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
f_txt = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 21)
f_esp = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 21)
f_rod = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)

dr.text((W / 2, 22), "Top 6 candidatas limpas da flora brasileira (NuBBE_DB)", font=f_tit, fill="#111111", anchor="ma")

for i, (_, r) in enumerate(top6.iterrows()):
    c, l = i % COLS, i // COLS
    x0 = c * LARG
    y0 = 90 + l * (ALT + LEG)
    mol = Chem.MolFromSmiles(r.smiles)
    d = rdMolDraw2D.MolDraw2DCairo(LARG - 20, ALT)
    opt = d.drawOptions()
    opt.bondLineWidth = 2.0
    opt.padding = 0.08
    rdMolDraw2D.PrepareAndDrawMolecule(d, mol)
    d.FinishDrawing()
    import io
    img = Image.open(io.BytesIO(d.GetDrawingText())).convert("RGB")
    canvas.paste(img, (x0 + 10, y0))

    cx = x0 + LARG / 2
    yl = y0 + ALT + 4
    dr.text((cx, yl), f"{int(r['rank'])}. {nome_curto(r.nome, r.nubbe_id)}  ({r.nubbe_id})", font=f_nome, fill="#111111", anchor="ma")
    dr.text((cx, yl + 34), especie(r.organismos), font=f_esp, fill="#333333", anchor="ma")
    dr.text((cx, yl + 64),
            f"prob. prevista {virg(r.prob_ativo_media)} ± {virg(r.prob_ativo_dp_ensemble)}    ·    QED {virg(r.QED)}",
            font=f_txt, fill="#111111", anchor="ma")
    dr.text((cx, yl + 92), f"Tanimoto máx. ao treino {virg(r.tanimoto_max_treino)}", font=f_txt, fill="#444444", anchor="ma")
    dr.text((cx, yl + 120), f"pIC50 previsto {virg(r.pIC50_previsto_media)}", font=f_txt, fill="#444444", anchor="ma")

dr.text((W / 2, H - 8), "Triagem computacional de hipóteses para testar em bancada; não é validação clínica.",
        font=f_rod, fill="#555555", anchor="md")
canvas.save(FIG / "fig3_top_candidatas_2d.png", dpi=(DPI, DPI))

for f in ["fig1_vazamento_validacao.png", "fig2_triagem_flora_brasileira.png", "fig3_top_candidatas_2d.png"]:
    im = Image.open(FIG / f)
    print(f, im.size)
