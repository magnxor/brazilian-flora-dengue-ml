"""
04 - Triagem das moléculas do NuBBE_DB com um ensemble treinado em todos os dados da Dengue.

Ensemble de classificação: 3 seeds x (Random Forest, LightGBM, MLP) = 9 modelos.
Ensemble de regressão de pIC50: 3 seeds x (Random Forest, LightGBM) = 6 modelos
  (a MLP ficou com R² ~ 0 na validação e foi deixada de fora da regressão).

ATENÇÃO: isto é triagem computacional de hipóteses para testar em bancada, não validação clínica.

Saídas: results/nubbe_screening_all.csv, results/nubbe_top_candidates.csv, results/screening_stats.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, Crippen, rdMolDescriptors, QED
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

from common import featurize, morgan_fp

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
SEEDS = [0, 1, 2]

train = pd.read_csv(ROOT / "data" / "chembl_dengue_clean.csv")
reg = pd.read_csv(ROOT / "data" / "chembl_dengue_regression.csv")
nb = pd.read_csv(ROOT / "data" / "nubbe_clean.csv")

Xtr, fp_tr, _ = featurize(train["smiles"])
ytr = train["active"].values.astype(int)
Xrg, _, _ = featurize(reg["smiles"])
yrg = reg["pIC50_median"].values.astype(float)
Xnb, fp_nb, desc_nb = featurize(nb["smiles"])

sc = StandardScaler().fit(Xtr[:, 2048:])
def scaled(X, scaler):
    Z = X.copy()
    Z[:, 2048:] = scaler.transform(X[:, 2048:])
    return Z

# ---------------- classificação
probs, model_names = [], []
for seed in SEEDS:
    m = RandomForestClassifier(n_estimators=500, class_weight="balanced_subsample", n_jobs=-1, random_state=seed).fit(Xtr, ytr)
    probs.append(m.predict_proba(Xnb)[:, 1]); model_names.append(f"RF_seed{seed}")
    m = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=31, class_weight="balanced", random_state=seed, n_jobs=-1, verbose=-1).fit(Xtr, ytr)
    probs.append(m.predict_proba(Xnb)[:, 1]); model_names.append(f"LGBM_seed{seed}")
    m = MLPClassifier(hidden_layer_sizes=(256, 64), alpha=1e-3, max_iter=300, early_stopping=True, random_state=seed).fit(scaled(Xtr, sc), ytr)
    probs.append(m.predict_proba(scaled(Xnb, sc))[:, 1]); model_names.append(f"MLP_seed{seed}")
P = np.vstack(probs)

# ---------------- regressão
scr = StandardScaler().fit(Xrg[:, 2048:])
regs = []
for seed in SEEDS:
    m = RandomForestRegressor(n_estimators=500, n_jobs=-1, random_state=seed).fit(Xrg, yrg)
    regs.append(m.predict(Xnb))
    m = lgb.LGBMRegressor(n_estimators=500, learning_rate=0.05, num_leaves=31, random_state=seed, n_jobs=-1, verbose=-1).fit(Xrg, yrg)
    regs.append(m.predict(Xnb))
R = np.vstack(regs)

out = nb.copy()
out["prob_ativo_media"] = P.mean(axis=0)
out["prob_ativo_dp_ensemble"] = P.std(axis=0)
for name, p in zip(model_names, probs):
    out[f"prob_{name}"] = p
out["pIC50_previsto_media"] = R.mean(axis=0)
out["pIC50_previsto_dp"] = R.std(axis=0)

# ---------------- domínio de aplicabilidade: Tanimoto máximo com o treino
train_smiles = set(train["smiles"])
max_sim, nn = [], []
for fp in fp_nb:
    sims = np.array(DataStructs.BulkTanimotoSimilarity(fp, fp_tr))
    j = int(sims.argmax())
    max_sim.append(float(sims[j]))
    nn.append(train.iloc[j]["mol_id"])
out["tanimoto_max_treino"] = max_sim
out["vizinho_mais_proximo_treino"] = nn
out["identica_ao_treino"] = out["smiles"].isin(train_smiles)
# se a molécula está no treino, guarda o rótulo real
lab = train.set_index("smiles")["active"].to_dict()
pic = train.set_index("smiles")["pIC50_median"].to_dict()
out["rotulo_real_se_no_treino"] = out["smiles"].map(lab)
out["pIC50_real_se_no_treino"] = out["smiles"].map(pic)

# ---------------- filtros de química medicinal
params = FilterCatalogParams()
for c in (FilterCatalogParams.FilterCatalogs.PAINS_A, FilterCatalogParams.FilterCatalogs.PAINS_B, FilterCatalogParams.FilterCatalogs.PAINS_C):
    params.AddCatalog(c)
pains = FilterCatalog(params)

lip, qeds, pains_hits, mw, logp, hbd, hba = [], [], [], [], [], [], []
for smi in out["smiles"]:
    mol = Chem.MolFromSmiles(smi)
    mw_ = Descriptors.MolWt(mol); lp = Crippen.MolLogP(mol)
    hd = rdMolDescriptors.CalcNumHBD(mol); ha = rdMolDescriptors.CalcNumHBA(mol)
    v = int(mw_ > 500) + int(lp > 5) + int(hd > 5) + int(ha > 10)
    lip.append(v); mw.append(mw_); logp.append(lp); hbd.append(hd); hba.append(ha)
    qeds.append(QED.qed(mol))
    pains_hits.append("; ".join(e.GetDescription() for e in pains.GetMatches(mol)))
out["MW"] = mw; out["LogP"] = logp; out["HBD"] = hbd; out["HBA"] = hba
out["lipinski_violacoes"] = lip
out["QED"] = qeds
out["pains_alertas"] = pains_hits
out["pains"] = out["pains_alertas"] != ""
out["scaffold_murcko"] = [MurckoScaffold.MurckoScaffoldSmiles(smiles=s, includeChirality=False) for s in out["smiles"]]

# ---------------- critérios
# Passa nos filtros: sem PAINS, no máximo 1 violação de Lipinski, QED >= 0.4
out["passa_filtros"] = (~out["pains"]) & (out["lipinski_violacoes"] <= 1) & (out["QED"] >= 0.4)
# domínio de aplicabilidade: Tanimoto máximo >= 0.4 com alguma molécula do treino
out["dentro_dominio"] = out["tanimoto_max_treino"] >= 0.4
# pontuação: probabilidade média menos a incerteza (favorece alta probabilidade e baixa discordância)
out["pontuacao"] = out["prob_ativo_media"] - out["prob_ativo_dp_ensemble"]

out = out.sort_values("pontuacao", ascending=False).reset_index(drop=True)
out.to_csv(RES / "nubbe_screening_all.csv", index=False)

# flora = registrada como isolada de planta no NuBBE (calculada depois da ordenação)
flora = out["isolado_de_planta"].astype(bool)
elig = out[flora & out["passa_filtros"] & ~out["identica_ao_treino"]].copy()
elig_dom = elig[elig["dentro_dominio"]]
top = elig_dom.head(30).copy()
top.insert(0, "rank", range(1, len(top) + 1))
top.to_csv(RES / "nubbe_top_candidates.csv", index=False)

stats = {
    "n_estruturas_nubbe": int(len(out)),
    "n_isoladas_de_planta": int(flora.sum()),
    "n_identicas_ao_treino": int(out["identica_ao_treino"].sum()),
    "identicas_ao_treino_lista": out[out["identica_ao_treino"]][["nubbe_id", "nome", "rotulo_real_se_no_treino", "pIC50_real_se_no_treino"]].to_dict("records"),
    "n_com_alerta_pains": int(out["pains"].sum()),
    "n_plantas_passam_filtros": int((flora & out["passa_filtros"]).sum()),
    "n_plantas_passam_filtros_e_dominio": int(len(elig_dom)),
    "prob_media_plantas": float(out.loc[flora, "prob_ativo_media"].mean()),
    "prob_mediana_plantas": float(out.loc[flora, "prob_ativo_media"].median()),
    "n_plantas_prob_maior_0_5": int((flora & (out["prob_ativo_media"] >= 0.5)).sum()),
    "tanimoto_max_plantas_mediana": float(out.loc[flora, "tanimoto_max_treino"].median()),
    "ensemble_classificacao": model_names,
    "ensemble_regressao": [f"RF_seed{s}" for s in SEEDS] + [f"LGBM_seed{s}" for s in SEEDS],
}
json.dump(stats, open(RES / "screening_stats.json", "w"), indent=2, ensure_ascii=False)
print(json.dumps(stats, indent=2, ensure_ascii=False))
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 45)
print(top[["rank", "nubbe_id", "nome", "organismos", "prob_ativo_media", "prob_ativo_dp_ensemble", "pIC50_previsto_media", "QED", "lipinski_violacoes", "pains", "tanimoto_max_treino"]].head(15).round(3).to_string())
