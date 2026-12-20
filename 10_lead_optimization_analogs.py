"""
10 - Etapa 3: otimização de análogos (lead optimization) de três flavonoides da flora brasileira.

Parentais (cruzamento ML + Docking 3D + ADMET da Etapa 2):
  Isorhamnetin (NB01478), 3,7,4'-tri-hidroxiflavona (NB02320), Crisina (NB02372).

1. Gera 50 análogos únicos com RDKit (analogs_common.py): substituição de C-H do anel B por
   -F, -Cl, -CH3, -OCH3 (todas as posições livres) e -CF3, -CN, -NH2 (posição representativa),
   mais metilação seletiva de uma hidroxila fenólica por vez.
2. Pontua todos com o mesmo ensemble de atividade contra a Dengue do script 04, os mesmos modelos
   ADMET (DILI, AMES, hERG, HIA_Hou) do script 06 e os filtros RDKit (QED, Lipinski, PAINS, MW, LogP, TPSA).
3. Escolhe os top 10 por uma pontuação de equilíbrio (definida abaixo) e chama o docking 3D
   (AutoDock Vina, exhaustiveness=16) + PoseBusters no ambiente .venv_docking.
4. Gera results/analogs/analogs_top10_docked.csv, analogs_summary.json e figures/fig8_otimizacao_analogos.png
   (analogs_report.py).

Uso: .venv/bin/python 10_lead_optimization_analogs.py
ATENÇÃO: hipóteses computacionais para bancada, não validação clínica.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, Crippen, rdMolDescriptors, QED
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

from common import standardize, featurize, morgan_fp
from analogs_common import PARENTS, generate

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
OUT = RES / "analogs"
OUT.mkdir(parents=True, exist_ok=True)
TDC = ROOT / "data" / "tdc"
SEEDS = [0, 1, 2]
LIMIAR = 0.5
ENDPOINTS = ["DILI", "AMES", "hERG", "HIA_Hou"]
DOCK_PY = ROOT / ".venv_docking" / "bin" / "python"


def rf_c(seed):
    return RandomForestClassifier(n_estimators=500, class_weight="balanced_subsample", n_jobs=-1, random_state=seed)


def lgbm_c(seed):
    return lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=31, class_weight="balanced",
                             random_state=seed, n_jobs=-1, verbose=-1)


def load_tdc(name):
    """Mesma limpeza do script 06."""
    raw = pd.read_csv(TDC / f"{name.lower()}.tab", sep="\t")
    rows = []
    for _, r in raw.iterrows():
        mol, can = standardize(r["Drug"])
        if mol is None or pd.isna(r["Y"]):
            continue
        rows.append((can, int(float(r["Y"]))))
    d = pd.DataFrame(rows, columns=["smiles", "y"])
    g = d.groupby("smiles")["y"].agg(["mean", "nunique"]).reset_index()
    ok = g[g["nunique"] == 1].copy()
    ok["y"] = ok["mean"].round().astype(int)
    return ok[["smiles", "y"]].reset_index(drop=True)


def pains_catalog():
    params = FilterCatalogParams()
    for c in (FilterCatalogParams.FilterCatalogs.PAINS_A, FilterCatalogParams.FilterCatalogs.PAINS_B,
              FilterCatalogParams.FilterCatalogs.PAINS_C):
        params.AddCatalog(c)
    return FilterCatalog(params)


def main():
    t0 = time.time()
    # ---------------- moléculas: 3 parentais + análogos
    analogs, dup_log, gen_stats = generate()
    rows = []
    for pid, p in PARENTS.items():
        rows.append({"id": pid, "tipo_molecula": "parental", "parental": pid, "nome_parental": p["nome"],
                     "modificacao": "-", "tipo": "parental", "smiles": Chem.MolToSmiles(Chem.MolFromSmiles(p["smiles"]))})
    counters = {}
    for a in analogs:
        counters[a["parental"]] = counters.get(a["parental"], 0) + 1
        rows.append({"id": f"{a['parental']}_A{counters[a['parental']]:02d}", "tipo_molecula": "analogo",
                     "parental": a["parental"], "nome_parental": PARENTS[a["parental"]]["nome"],
                     "modificacao": a["modificacao"], "tipo": a["tipo"], "smiles": a["smiles"]})
    df = pd.DataFrame(rows)
    df["smiles"] = [standardize(s)[1] for s in df["smiles"]]
    assert df["smiles"].notna().all(), "SMILES inválido"
    assert df["smiles"].duplicated().sum() == 0, "duplicata"
    n_analog = int((df["tipo_molecula"] == "analogo").sum())
    print(f"[geração] {gen_stats} -> análogos únicos válidos: {n_analog}", flush=True)

    X, fps, _ = featurize(df["smiles"])

    # ---------------- ensemble de atividade contra a Dengue (igual ao script 04)
    train = pd.read_csv(ROOT / "data" / "chembl_dengue_clean.csv")
    reg = pd.read_csv(ROOT / "data" / "chembl_dengue_regression.csv")
    Xtr, fp_tr, _ = featurize(train["smiles"])
    ytr = train["active"].values.astype(int)
    Xrg, _, _ = featurize(reg["smiles"])
    yrg = reg["pIC50_median"].values.astype(float)
    sc = StandardScaler().fit(Xtr[:, 2048:])

    def scaled(Z0, scaler):
        Z = Z0.copy(); Z[:, 2048:] = scaler.transform(Z0[:, 2048:]); return Z

    probs = []
    for seed in SEEDS:
        probs.append(rf_c(seed).fit(Xtr, ytr).predict_proba(X)[:, 1])
        probs.append(lgbm_c(seed).fit(Xtr, ytr).predict_proba(X)[:, 1])
        probs.append(MLPClassifier(hidden_layer_sizes=(256, 64), alpha=1e-3, max_iter=300, early_stopping=True,
                                   random_state=seed).fit(scaled(Xtr, sc), ytr).predict_proba(scaled(X, sc))[:, 1])
    P = np.vstack(probs)
    df["prob_ativo_media"] = P.mean(axis=0)
    df["prob_ativo_dp_ensemble"] = P.std(axis=0)
    regs = []
    for seed in SEEDS:
        regs.append(RandomForestRegressor(n_estimators=500, n_jobs=-1, random_state=seed).fit(Xrg, yrg).predict(X))
        regs.append(lgb.LGBMRegressor(n_estimators=500, learning_rate=0.05, num_leaves=31, random_state=seed,
                                      n_jobs=-1, verbose=-1).fit(Xrg, yrg).predict(X))
    R = np.vstack(regs)
    df["pIC50_previsto_media"] = R.mean(axis=0)
    df["pIC50_previsto_dp"] = R.std(axis=0)
    df["tanimoto_max_treino_dengue"] = [float(max(DataStructs.BulkTanimotoSimilarity(f, fp_tr))) for f in fps]
    df["no_treino_dengue"] = df["smiles"].isin(set(train["smiles"]))
    print(f"[dengue] ensemble pontuado ({time.time()-t0:.0f}s)", flush=True)

    # ---------------- ADMET (igual ao script 06: 3 seeds x RF/LightGBM por endpoint)
    for name in ENDPOINTS:
        d = load_tdc(name)
        Xe, fps_e, _ = featurize(d["smiles"])
        ye = d["y"].values
        Pm = []
        for s in SEEDS:
            Pm.append(rf_c(s).fit(Xe, ye).predict_proba(X)[:, 1])
            Pm.append(lgbm_c(s).fit(Xe, ye).predict_proba(X)[:, 1])
        Pm = np.vstack(Pm)
        df[f"{name}_prob"] = Pm.mean(axis=0)
        df[f"{name}_dp"] = Pm.std(axis=0, ddof=0)
        df[f"{name}_tanimoto_max"] = [float(max(DataStructs.BulkTanimotoSimilarity(f, fps_e))) for f in fps]
        lab = dict(zip(d["smiles"], d["y"]))
        df[f"{name}_no_dataset"] = df["smiles"].isin(lab)
        df[f"{name}_rotulo_real"] = df["smiles"].map(lab)
        print(f"[admet] {name}: n={len(d)} ({time.time()-t0:.0f}s)", flush=True)

    # ---------------- filtros RDKit
    pains = pains_catalog()
    props = []
    for s in df["smiles"]:
        m = Chem.MolFromSmiles(s)
        mw = Descriptors.MolWt(m); lp = Crippen.MolLogP(m)
        hd = rdMolDescriptors.CalcNumHBD(m); ha = rdMolDescriptors.CalcNumHBA(m)
        props.append({"MW": mw, "LogP": lp, "TPSA": rdMolDescriptors.CalcTPSA(m), "HBD": hd, "HBA": ha,
                      "lipinski_violacoes": int(mw > 500) + int(lp > 5) + int(hd > 5) + int(ha > 10),
                      "QED": QED.qed(m),
                      "pains_alertas": "; ".join(e.GetDescription() for e in pains.GetMatches(m))})
    df = pd.concat([df, pd.DataFrame(props)], axis=1)
    df["pains"] = df["pains_alertas"] != ""
    df["passa_filtros"] = (~df["pains"]) & (df["lipinski_violacoes"] <= 1) & (df["QED"] >= 0.4)

    nb = pd.read_csv(ROOT / "data" / "nubbe_clean.csv")
    nb_map = dict(zip(nb["smiles"], nb["nubbe_id"]))
    df["nubbe_id_se_natural"] = df["smiles"].map(nb_map)

    def alertas(r):
        a = []
        if r["DILI_prob"] >= LIMIAR: a.append("DILI")
        ames_real = r["AMES_rotulo_real"]
        if (pd.notna(ames_real) and ames_real == 1) or (pd.isna(ames_real) and r["AMES_prob"] >= LIMIAR): a.append("AMES")
        if r["hERG_prob"] >= LIMIAR: a.append("hERG")
        if r["HIA_Hou_prob"] < LIMIAR: a.append("HIA baixa")
        return "; ".join(a)
    df["alertas_admet"] = df.apply(alertas, axis=1)

    # ---------------- conferência: parentais devem reproduzir os valores dos scripts 04 e 06
    scr = pd.read_csv(RES / "nubbe_screening_all.csv").set_index("nubbe_id")
    adm = pd.read_csv(RES / "admet" / "nubbe_admet_predictions.csv").set_index("nubbe_id")
    check = {}
    for pid in PARENTS:
        r = df[df["id"] == pid].iloc[0]
        check[pid] = {
            "prob_ativo_script04": float(scr.loc[pid, "prob_ativo_media"]), "prob_ativo_script10": float(r["prob_ativo_media"]),
            **{f"{e}_script06": float(adm.loc[pid, f"{e}_prob"]) for e in ENDPOINTS},
            **{f"{e}_script10": float(r[f"{e}_prob"]) for e in ENDPOINTS},
        }
    max_diff = max(abs(v[k] - v[k.replace("script04", "script10").replace("script06", "script10")])
                   for v in check.values() for k in v if k.endswith(("script04", "script06")))
    print("[conferência] maior diferença absoluta entre parentais re-pontuados e scripts 04/06:", round(max_diff, 6))

    # ---------------- pontuação de equilíbrio (só análogos)
    # posto percentil dentro dos análogos (0 a 1, 1 = melhor): atividade alta, DILI/AMES/hERG baixos, QED alto.
    an = df["tipo_molecula"] == "analogo"
    sub = df[an]
    pr = lambda s, asc: s.rank(pct=True, ascending=asc)
    df["posto_atividade"] = np.nan; df["posto_seguranca"] = np.nan; df["posto_qed"] = np.nan
    df.loc[an, "posto_atividade"] = pr(sub["prob_ativo_media"], True)
    df.loc[an, "posto_seguranca"] = (pr(sub["DILI_prob"], False) + pr(sub["AMES_prob"], False) + pr(sub["hERG_prob"], False)) / 3
    df.loc[an, "posto_qed"] = pr(sub["QED"], True)
    df["pontuacao_equilibrio"] = (df["posto_atividade"] + df["posto_seguranca"] + df["posto_qed"]) / 3
    df["elegivel_top10"] = an & (~df["pains"]) & (df["AMES_prob"] < LIMIAR) & (df["hERG_prob"] < LIMIAR) \
        & (df["lipinski_violacoes"] <= 1)
    df.loc[df["AMES_rotulo_real"] == 1, "elegivel_top10"] = False

    # diferenças em relação ao parental
    par = df[~an].set_index("id")
    for col in ["prob_ativo_media", "DILI_prob", "AMES_prob", "hERG_prob", "HIA_Hou_prob", "QED"]:
        df[f"delta_{col}_vs_parental"] = [r[col] - par.loc[r["parental"], col] for _, r in df.iterrows()]

    df = df.sort_values(["tipo_molecula", "pontuacao_equilibrio"], ascending=[False, False]).reset_index(drop=True)
    elig = df[df["elegivel_top10"]].sort_values("pontuacao_equilibrio", ascending=False)
    top_ids = elig.head(10)["id"].tolist()
    df["top10"] = df["id"].isin(top_ids)
    df["rank_top10"] = df["id"].map({i: k + 1 for k, i in enumerate(top_ids)})
    df.to_csv(OUT / "analogs_all_scored.csv", index=False)
    pd.DataFrame(dup_log).to_csv(OUT / "analogs_duplicatas_removidas.csv", index=False)

    cols = ["id", "parental", "modificacao", "prob_ativo_media", "pIC50_previsto_media", "QED", "DILI_prob", "AMES_prob",
            "hERG_prob", "HIA_Hou_prob", "pontuacao_equilibrio", "pains", "tanimoto_max_treino_dengue"]
    pd.set_option("display.width", 250)
    print(df[~an][cols].round(3).to_string())
    print(df[df["top10"]].sort_values("rank_top10")[["rank_top10"] + cols].round(3).to_string())
    print("elegíveis:", int(df["elegivel_top10"].sum()), "de", n_analog, "| PAINS:", int(df.loc[an, "pains"].sum()))

    json.dump({"geracao": gen_stats, "conferencia_parentais": check, "max_dif_conferencia": float(max_diff)},
              open(OUT / "_scoring_check.json", "w"), indent=2, ensure_ascii=False)

    # ---------------- docking no ambiente .venv_docking
    print("[docking] chamando", DOCK_PY, flush=True)
    proc = subprocess.run([str(DOCK_PY), str(ROOT / "dock_analogs_helper.py")], cwd=ROOT)
    if proc.returncode != 0:
        sys.exit(f"docking falhou (rc={proc.returncode})")
    import analogs_report
    a_, m_, chk_ = analogs_report.build()
    analogs_report.resumo(a_, m_, chk_)
    print("[figura]", analogs_report.figura(m_))
    print(f"[fim] {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
