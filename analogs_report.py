"""Monta results/analogs/analogs_top10_docked.csv, analogs_summary.json e figures/fig8_otimizacao_analogos.png."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
from PIL import Image
import io

from analogs_common import PARENTS

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "analogs"
FIG = ROOT / "figures"

CORES_PAR = {"NB01478": "#1b6ca8", "NB02320": "#2a9d5c", "NB02372": "#d9822b"}
COR_PAR_CLARO = {"NB01478": "#9cc3e0", "NB02320": "#a5d6b8", "NB02372": "#f2c28f"}


def rel(p):
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except Exception:
        return p


def build():
    a = pd.read_csv(OUT / "analogs_all_scored.csv")
    d = pd.read_csv(OUT / "docking_analogos_raw.csv")
    chk = json.load(open(OUT / "_scoring_check.json"))
    dock_cols = ["id", "affinity_kcal_mol", "n_modes", "posebusters_all_pass", "posebusters_passed", "posebusters_total",
                 "posebusters_failed", "min_protein_ligand_dist_A", "n_severe_clashes_lt_1_5A", "n_contact_residues_4A",
                 "n_hbond_residues_3_5A", "dist_HIS51_B_A", "dist_ASP75_B_A", "dist_SER135_B_A",
                 "triad_residues_touched_4A", "exhaustiveness", "seed", "pdbqt_path", "sdf_path"]
    d = d[[c for c in dock_cols if c in d.columns]].copy()
    for c in ("pdbqt_path", "sdf_path"):
        d[c] = d[c].map(lambda p: rel(p) if isinstance(p, str) else p)
    m = a.merge(d, on="id", how="inner")
    orig = pd.read_csv(ROOT / "results" / "docking" / "docking_brazilian_candidates.csv").set_index("nubbe_id")
    m["afinidade_script08_parental"] = [float(orig.loc[i, "affinity_kcal_mol"]) if t == "parental" else np.nan
                                       for i, t in zip(m["id"], m["tipo_molecula"])]
    par_aff = m[m["tipo_molecula"] == "parental"].set_index("id")["affinity_kcal_mol"].to_dict()
    m["delta_afinidade_vs_parental"] = [r["affinity_kcal_mol"] - par_aff[r["parental"]] for _, r in m.iterrows()]

    keep = ["rank_top10", "id", "tipo_molecula", "parental", "nome_parental", "modificacao", "tipo", "smiles",
            "prob_ativo_media", "prob_ativo_dp_ensemble", "pIC50_previsto_media", "tanimoto_max_treino_dengue",
            "QED", "MW", "LogP", "TPSA", "lipinski_violacoes", "pains",
            "DILI_prob", "AMES_prob", "AMES_rotulo_real", "hERG_prob", "HIA_Hou_prob", "alertas_admet",
            "pontuacao_equilibrio", "affinity_kcal_mol", "delta_afinidade_vs_parental", "afinidade_script08_parental",
            "posebusters_all_pass", "posebusters_passed", "posebusters_total", "posebusters_failed",
            "min_protein_ligand_dist_A", "n_severe_clashes_lt_1_5A", "n_contact_residues_4A", "n_hbond_residues_3_5A",
            "dist_HIS51_B_A", "dist_ASP75_B_A", "dist_SER135_B_A", "triad_residues_touched_4A",
            "exhaustiveness", "seed", "pdbqt_path", "sdf_path"]
    keep = [c for c in keep if c in m.columns]
    m = m.sort_values(["tipo_molecula", "rank_top10"], ascending=[False, True])
    m[keep].to_csv(OUT / "analogs_top10_docked.csv", index=False)
    return a, m, chk


def resumo(a, m, chk):
    an = a[a["tipo_molecula"] == "analogo"]
    par = m[m["tipo_molecula"] == "parental"]
    top = m[m["tipo_molecula"] == "analogo"].sort_values("rank_top10")
    met = an[an["tipo"] == "metilacao_hidroxila"]
    dup = pd.read_csv(OUT / "analogs_duplicatas_removidas.csv")
    cols = ["rank_top10", "id", "parental", "nome_parental", "modificacao", "prob_ativo_media", "pIC50_previsto_media",
            "QED", "DILI_prob", "AMES_prob", "hERG_prob", "HIA_Hou_prob", "pontuacao_equilibrio",
            "affinity_kcal_mol", "delta_afinidade_vs_parental", "posebusters_passed", "posebusters_total",
            "triad_residues_touched_4A", "dist_HIS51_B_A", "dist_ASP75_B_A", "dist_SER135_B_A"]

    def recs(df):
        out = []
        for r in df[cols].to_dict("records"):
            out.append({k: (None if (isinstance(v, float) and np.isnan(v)) else (round(v, 4) if isinstance(v, float) else v))
                        for k, v in r.items()})
        return out

    s = {
        "aviso": "Triagem computacional de hipóteses para bancada; nenhum análogo foi sintetizado ou testado.",
        "parentais": {pid: {"nome": p["nome"], "especie": p["especie"]} for pid, p in PARENTS.items()},
        "geracao": {**chk["geracao"], "duplicatas_registradas": int(len(dup)),
                    "por_parental": an.groupby("parental").size().to_dict(),
                    "por_tipo": an.groupby("tipo").size().to_dict(),
                    "analogos_com_alerta_pains": int(an["pains"].sum()),
                    "analogos_que_existem_no_nubbe": an[an["nubbe_id_se_natural"].notna()][
                        ["id", "modificacao", "nubbe_id_se_natural"]].to_dict("records"),
                    "analogos_no_treino_dengue": int(an["no_treino_dengue"].sum())},
        "conferencia_reproducao": {
            "maior_diferenca_parentais_vs_scripts_04_06": chk["max_dif_conferencia"],
            "afinidade_parentais_script08_vs_redock_script10": {
                r["id"]: {"script08": r["afinidade_script08_parental"], "script10": r["affinity_kcal_mol"]}
                for _, r in par.iterrows()},
        },
        "selecao_top10": {
            "regra": "elegível: sem PAINS, AMES previsto < 0,5 (e sem AMES experimental = 1), hERG previsto < 0,5, "
                     "Lipinski <= 1. Pontuação de equilíbrio = média de três postos percentis entre os análogos: "
                     "(1) probabilidade de atividade contra a Dengue; (2) média dos postos de menor DILI, menor AMES e "
                     "menor hERG; (3) QED. Top 10 = maiores pontuações entre os elegíveis.",
            "n_elegiveis": int(a["elegivel_top10"].sum()),
        },
        "dili": {
            "faixa_analogos": [round(float(an["DILI_prob"].min()), 4), round(float(an["DILI_prob"].max()), 4)],
            "parentais": {r["id"]: round(float(r["DILI_prob"]), 4) for _, r in par.iterrows()},
            "metilacao_delta_dili_vs_parental": {f"{r['parental']} {r['modificacao']}": round(float(r["delta_DILI_prob_vs_parental"]), 4)
                                                for _, r in met.iterrows()},
            "leitura": "Nenhuma modificação testada tirou o risco previsto de DILI da faixa alta; a metilação de hidroxila "
                       "mudou o DILI previsto em no máximo ~0,02 e derrubou a atividade prevista.",
        },
        "parentais_docking": recs(par),
        "top10_docking": recs(top),
        "docking": {
            "protocolo": "AutoDock Vina 1.2.5, exhaustiveness=16, seed 42, receptor PDB 3U1I, mesma caixa do script 08",
            "n_docados": int(len(m)),
            "posebusters_todas_checagens_ok": int(m["posebusters_all_pass"].sum()),
            "melhor_afinidade_analogo": {"id": top.loc[top["affinity_kcal_mol"].idxmin(), "id"],
                                         "kcal_mol": float(top["affinity_kcal_mol"].min())},
            "analogos_top10_melhores_que_o_proprio_parental": int((top["delta_afinidade_vs_parental"] < 0).sum()),
        },
    }
    json.dump(s, open(OUT / "analogs_summary.json", "w"), indent=2, ensure_ascii=False)
    return s


def mol_png(smiles, w=520, h=400):
    m = Chem.MolFromSmiles(smiles)
    rdDepictor.SetPreferCoordGen(True)
    rdDepictor.Compute2DCoords(m)
    dr = rdMolDraw2D.MolDraw2DCairo(w, h)
    opt = dr.drawOptions()
    opt.bondLineWidth = 2.0
    opt.padding = 0.06
    dr.DrawMolecule(m)
    dr.FinishDrawing()
    return Image.open(io.BytesIO(dr.GetDrawingText()))


def figura(m):
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 10})
    par = m[m["tipo_molecula"] == "parental"].set_index("id").loc[list(PARENTS)].reset_index()
    top = m[m["tipo_molecula"] == "analogo"].sort_values("rank_top10")
    rows = pd.concat([par, top], ignore_index=True)

    def rotulo(r):
        if r["tipo_molecula"] == "parental":
            return f"{r['nome_parental']} (parental)"
        return f"#{int(r['rank_top10'])}  {r['nome_parental'].replace('3,7,4-tri-hidroxiflavona', 'tri-hidroxiflavona')} {r['modificacao']}"
    labels = [rotulo(r) for _, r in rows.iterrows()]
    labels = [l.replace("3,7,4'-tri-hidroxiflavona", "3,7,4'-tri-OH-flavona") for l in labels]
    cores = [(CORES_PAR[r["parental"]] if r["tipo_molecula"] == "parental" else COR_PAR_CLARO[r["parental"]])
             for _, r in rows.iterrows()]
    y = np.arange(len(rows))[::-1]

    fig = plt.figure(figsize=(17, 14.2))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.75], hspace=0.22, wspace=0.10,
                          left=0.16, right=0.985, top=0.90, bottom=0.10)
    fig.suptitle("Otimização de análogos: três flavonoides da flora brasileira e seus melhores derivados", 
                 fontsize=17, fontweight="bold", y=0.975)
    fig.text(0.5, 0.945, "Top 4 análogos pela pontuação de equilíbrio (atividade prevista + segurança ADMET + QED). "
             "Hipóteses computacionais, sem teste em bancada.", ha="center", fontsize=11, color="#333333")

    top4 = top.head(4)
    for k, (_, r) in enumerate(top4.iterrows()):
        ax = fig.add_subplot(gs[0, k])
        ax.imshow(mol_png(r["smiles"]))
        ax.axis("off")
        p = par.set_index("id").loc[r["parental"]]
        ax.set_title(f"#{int(r['rank_top10'])}  {r['id']}  ({r['modificacao']} da {r['nome_parental']})", fontsize=11.5,
                     fontweight="bold", color=CORES_PAR[r["parental"]], pad=6)
        txt = (f"Vina {r['affinity_kcal_mol']:.2f} kcal/mol (parental {p['affinity_kcal_mol']:.2f})\n"
               f"Prob. atividade {r['prob_ativo_media']:.3f} (parental {p['prob_ativo_media']:.3f})\n"
               f"QED {r['QED']:.3f} · AMES {r['AMES_prob']:.3f} · hERG {r['hERG_prob']:.3f} · DILI {r['DILI_prob']:.3f}\n"
               f"PoseBusters {int(r['posebusters_passed'])}/{int(r['posebusters_total'])} · tríade: "
               f"{str(r['triad_residues_touched_4A']).replace('_B', '')}")
        ax.text(0.5, -0.02, txt, transform=ax.transAxes, ha="center", va="top", fontsize=9.5)

    def painel(col, titulo, vals, xlabel, xlim=None, errs=None, vline=None, fmt="{:.2f}", invert=False):
        ax = fig.add_subplot(gs[1, col])
        ax.barh(y, vals, color=cores, edgecolor=[CORES_PAR[r["parental"]] for _, r in rows.iterrows()], linewidth=0.8,
                height=0.72)
        if errs is not None:
            ax.errorbar(vals, y, xerr=errs, fmt="none", ecolor="#444444", capsize=2.5, lw=0.9)
        ax.set_yticks(y)
        if col == 0:
            ax.set_yticklabels(labels, fontsize=10)
            for tick, (_, r) in zip(ax.get_yticklabels(), rows.iterrows()):
                if r["tipo_molecula"] == "parental":
                    tick.set_fontweight("bold")
        else:
            ax.set_yticklabels([])
        ax.axhline(y[2] - 0.5, color="#888888", lw=0.8, ls=":")
        ax.set_title(titulo, fontsize=12, fontweight="bold", pad=8)
        ax.set_xlabel(xlabel, fontsize=10)
        if xlim:
            ax.set_xlim(*xlim)
        if invert:
            ax.invert_xaxis()
        if vline is not None:
            ax.axvline(vline, color="#b00020", lw=1, ls="--")
        x0, x1 = ax.get_xlim()
        span = abs(x1 - x0)
        for yi, v, e in zip(y, vals, errs if errs is not None else [0] * len(vals)):
            off = (e or 0) + 0.015 * span
            if invert:
                ax.text(v - off, yi, fmt.format(v), va="center", ha="right", fontsize=8.8)
            else:
                ax.text(v + off, yi, fmt.format(v), va="center", ha="left", fontsize=8.8)
        ax.grid(axis="x", color="#dddddd", lw=0.6)
        ax.set_axisbelow(True)
        return ax

    painel(0, "A. Afinidade 3D (Vina)", rows["affinity_kcal_mol"].values, "kcal/mol (mais negativo = melhor)",
           xlim=(0, -8.6), invert=True, fmt="{:.2f}")
    painel(1, "B. Probabilidade de atividade\ncontra a protease da Dengue",
           rows["prob_ativo_media"].values, "média do ensemble (9 modelos)", xlim=(0, 0.95),
           errs=rows["prob_ativo_dp_ensemble"].values, vline=0.5, fmt="{:.3f}")
    # rótulos do painel B depois do fim da barra de erro
    axB = fig.axes[-1]
    for txt_ in list(axB.texts):
        txt_.remove()
    for yi, v, e in zip(y, rows["prob_ativo_media"].values, rows["prob_ativo_dp_ensemble"].values):
        axB.text(v + e + 0.015, yi, f"{v:.3f}", va="center", ha="left", fontsize=8.8)
    painel(2, "C. QED\n(semelhança com fármaco)", rows["QED"].values, "0 a 1", xlim=(0, 0.95), fmt="{:.3f}")

    ax = fig.add_subplot(gs[1, 3])
    h = 0.25
    for j, (colname, cor, nome) in enumerate([("AMES_prob", "#7b4fa3", "AMES (mutagenicidade)"),
                                              ("DILI_prob", "#c0392b", "DILI (fígado)"),
                                              ("hERG_prob", "#2c7fb8", "hERG (coração)")]):
        yy = y + (1 - j) * h
        ax.barh(yy, rows[colname].values, height=h, color=cor, label=nome)
        for yi, v in zip(yy, rows[colname].values):
            ax.text(v + 0.012, yi, f"{v:.2f}", va="center", fontsize=7.6)
    ax.axvline(0.5, color="#b00020", lw=1, ls="--")
    ax.text(0.5, y[0] + 0.62, "limiar 0,5", color="#b00020", fontsize=8.5, ha="center")
    ax.set_yticks(y); ax.set_yticklabels([])
    ax.axhline(y[2] - 0.5, color="#888888", lw=0.8, ls=":")
    ax.set_xlim(0, 1.12)
    ax.set_ylim(y[-1] - 0.6, y[0] + 0.95)
    ax.set_title("D. Riscos ADMET previstos\n(modelos treinados no TDC)", fontsize=12, fontweight="bold", pad=8)
    ax.set_xlabel("probabilidade prevista", fontsize=10)
    ax.grid(axis="x", color="#dddddd", lw=0.6); ax.set_axisbelow(True)
    for a_ in fig.axes[4:7]:
        a_.set_ylim(y[-1] - 0.6, y[0] + 0.95)
    ax.legend(loc="upper center", fontsize=8.6, frameon=False, ncol=3, bbox_to_anchor=(0.5, -0.075),
              columnspacing=1.0, handlelength=1.2)

    handles = [Patch(facecolor=CORES_PAR[p], label=f"{PARENTS[p]['nome']} e seus análogos") for p in PARENTS]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=10.5, bbox_to_anchor=(0.57, 0.012))
    fig.text(0.16, 0.012, "Barras escuras = parentais; claras = análogos.", fontsize=9.5, color="#333333", va="center")
    out = FIG / "fig8_otimizacao_analogos.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


if __name__ == "__main__":
    a, m, chk = build()
    s = resumo(a, m, chk)
    print(json.dumps(s["docking"], indent=2, ensure_ascii=False))
    print(figura(m))
