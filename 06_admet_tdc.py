"""
06 - Modelos reais de toxicidade/ADMET com dados experimentais do Therapeutics Data Commons (TDC).

Endpoints (todos binários):
  DILI     toxicidade hepática induzida por fármaco (1 = causa lesão hepática)
  AMES     mutagenicidade no teste de Ames      (1 = mutagênico)
  hERG     bloqueio do canal cardíaco hERG       (1 = bloqueador)
  HIA_Hou  absorção intestinal humana           (1 = absorvida)

Fonte: arquivos oficiais do TDC no Harvard Dataverse, os mesmos IDs que o pacote PyTDC 1.1.15 usa
(tdc/metadata.py -> name2id). O PyTDC não instalou neste ambiente (Python 3.13, falta compilador C++),
por isso os arquivos foram baixados direto da URL oficial.

Validação: 5 folds por esqueleto de Bemis-Murcko (mesma função balanced_group_folds do script 03).
Modelo: ensemble = média de Random Forest e LightGBM sobre Morgan/ECFP4 (2048 bits) + 8 descritores.
Modelo final: 3 seeds x (RF, LightGBM) = 6 modelos treinados em todo o endpoint; média e desvio-padrão.

Saídas em results/admet/.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
import lightgbm as lgb

from common import standardize, featurize, morgan_fp

ROOT = Path(__file__).resolve().parent
TDC = ROOT / "data" / "tdc"
OUT = ROOT / "results" / "admet"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
N_SPLITS = 5
FINAL_SEEDS = [0, 1, 2]
LIMIAR = 0.5

ENDPOINTS = {
    "DILI": {"id": 4259585, "descricao": "Toxicidade hepática (Drug-Induced Liver Injury); 1 = hepatotóxica",
             "risco_se": 1},
    "AMES": {"id": 4259564, "descricao": "Mutagenicidade (teste de Ames); 1 = mutagênica", "risco_se": 1},
    "hERG": {"id": 4259588, "descricao": "Cardiotoxicidade (bloqueio do canal hERG); 1 = bloqueadora", "risco_se": 1},
    "HIA_Hou": {"id": 4259591, "descricao": "Absorção intestinal humana; 1 = absorvida", "risco_se": 0},
}


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def murcko(smi, idx):
    scaf = MurckoScaffold.MurckoScaffoldSmiles(smiles=smi, includeChirality=False)
    return scaf if scaf else f"SEM_ANEL_{idx}"


def balanced_group_folds(groups, y, n_splits=N_SPLITS, seed=SEED, stratify=True):
    """Cópia exata de 03_train_and_validate.py: grupos inteiros vão para um único fold."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"g": groups, "y": y})
    stats = df.groupby("g")["y"].agg(["size", "sum"]).reset_index()
    stats["rand"] = rng.random(len(stats))
    stats = stats.sort_values(["size", "rand"], ascending=[False, True])
    fold_size = np.zeros(n_splits)
    fold_pos = np.zeros(n_splits)
    target_size = len(df) / n_splits
    target_pos = df["y"].sum() / n_splits
    assign = {}
    for _, r in stats.iterrows():
        best, best_cost = None, None
        for f in range(n_splits):
            size_cost = (fold_size[f] + r["size"]) / target_size
            if stratify and target_pos > 0:
                cost = size_cost + (fold_pos[f] + r["sum"]) / target_pos
            else:
                cost = size_cost
            if best_cost is None or cost < best_cost:
                best, best_cost = f, cost
        assign[r["g"]] = best
        fold_size[best] += r["size"]
        fold_pos[best] += r["sum"]
    fold_of = np.array([assign[g] for g in groups])
    return [(np.where(fold_of != f)[0], np.where(fold_of == f)[0]) for f in range(n_splits)]


def rf(seed):
    return RandomForestClassifier(n_estimators=500, class_weight="balanced_subsample", n_jobs=-1, random_state=seed)


def lgbm(seed):
    return lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=31, class_weight="balanced",
                             random_state=seed, n_jobs=-1, verbose=-1)


def load_clean(name):
    raw = pd.read_csv(TDC / f"{name.lower()}.tab", sep="\t")
    n_raw = len(raw)
    rows, invalid = [], 0
    for _, r in raw.iterrows():
        mol, can = standardize(r["Drug"])
        if mol is None or pd.isna(r["Y"]):
            invalid += 1
            continue
        rows.append((can, int(float(r["Y"]))))
    d = pd.DataFrame(rows, columns=["smiles", "y"])
    g = d.groupby("smiles")["y"].agg(["mean", "count", "nunique"]).reset_index()
    conflito = g[g["nunique"] > 1]
    ok = g[g["nunique"] == 1].copy()
    ok["y"] = ok["mean"].round().astype(int)
    stats = {
        "linhas_brutas": int(n_raw),
        "invalidas_ou_sem_rotulo": int(invalid),
        "estruturas_unicas_apos_padronizacao": int(len(g)),
        "duplicatas_removidas": int(len(d) - len(g)),
        "duplicatas_com_rotulo_conflitante_removidas": int(len(conflito)),
        "moleculas_finais": int(len(ok)),
        "positivos": int(ok["y"].sum()),
        "taxa_positivos": float(ok["y"].mean()),
    }
    return ok[["smiles", "y"]].reset_index(drop=True), stats


metrics = {"fonte": {
    "pacote_referencia": "PyTDC 1.1.15 (IDs de download em tdc/metadata.py, name2id)",
    "servidor": "https://dataverse.harvard.edu/api/access/datafile/<id>",
    "arquivos": {k: {"url": f"https://dataverse.harvard.edu/api/access/datafile/{v['id']}",
                     "arquivo_local": f"data/tdc/{k.lower()}.tab", "sha256": sha256(TDC / f"{k.lower()}.tab"),
                     "descricao": v["descricao"]} for k, v in ENDPOINTS.items()},
}, "config": {
    "validacao": "5 folds por esqueleto de Bemis-Murcko (balanced_group_folds, seed 42, igual ao script 03)",
    "features": "Morgan/ECFP4 (raio 2, 2048 bits) + MW, LogP, TPSA, HBD, HBA, RotBonds, AromaticRings, QED",
    "modelo_validacao": "ensemble = média das probabilidades de RandomForest(500) e LightGBM(500), seed 42",
    "modelo_final": "3 seeds (0,1,2) x (RandomForest, LightGBM) = 6 modelos; média e desvio-padrão",
    "limiar_alerta": LIMIAR,
}, "endpoints": {}}

preds_plants = None
nb = pd.read_csv(ROOT / "data" / "nubbe_clean.csv")
plants = nb[nb["isolado_de_planta"] == True].reset_index(drop=True)
assert len(plants) == 1740, len(plants)
Xpl, fp_pl, _ = featurize(plants["smiles"])

for name in ENDPOINTS:
    d, st = load_clean(name)
    X, fps, _ = featurize(d["smiles"])
    y = d["y"].values
    scaf = np.array([murcko(s, i) for i, s in enumerate(d["smiles"])])
    folds = balanced_group_folds(scaf, y)
    st["n_esqueletos_murcko"] = int(len(set(scaf)))
    rows = []
    oof = {"RF": np.zeros(len(y)), "LightGBM": np.zeros(len(y)), "Ensemble": np.zeros(len(y))}
    for k, (tr, te) in enumerate(folds):
        p_rf = rf(SEED).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        p_lg = lgbm(SEED).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        p_en = (p_rf + p_lg) / 2
        for mname, p in [("RF", p_rf), ("LightGBM", p_lg), ("Ensemble", p_en)]:
            oof[mname][te] = p
            rows.append({"fold": k, "modelo": mname, "n_teste": len(te), "positivos_teste": int(y[te].sum()),
                         "roc_auc": roc_auc_score(y[te], p), "pr_auc": average_precision_score(y[te], p)})
    fr = pd.DataFrame(rows)
    res = {}
    for mname in ["RF", "LightGBM", "Ensemble"]:
        sub = fr[fr["modelo"] == mname]
        res[mname] = {
            "roc_auc_media": float(sub["roc_auc"].mean()), "roc_auc_dp": float(sub["roc_auc"].std(ddof=0)),
            "pr_auc_media": float(sub["pr_auc"].mean()), "pr_auc_dp": float(sub["pr_auc"].std(ddof=0)),
            "roc_auc_oof": float(roc_auc_score(y, oof[mname])),
            "pr_auc_oof": float(average_precision_score(y, oof[mname])),
            "por_fold": sub[["fold", "n_teste", "positivos_teste", "roc_auc", "pr_auc"]].to_dict("records"),
        }
    res["baseline_pr_auc"] = float(y.mean())

    # modelo final em todo o endpoint
    P, names = [], []
    for s in FINAL_SEEDS:
        P.append(rf(s).fit(X, y).predict_proba(Xpl)[:, 1]); names.append(f"RF_seed{s}")
        P.append(lgbm(s).fit(X, y).predict_proba(Xpl)[:, 1]); names.append(f"LGBM_seed{s}")
    P = np.vstack(P)
    mean, sd = P.mean(0), P.std(0, ddof=0)

    # domínio de aplicabilidade: Tanimoto máximo com o endpoint
    tmax = np.array([max(DataStructs.BulkTanimotoSimilarity(f, fps)) for f in fp_pl])
    ident = [s in set(d["smiles"]) for s in plants["smiles"]]
    label_known = dict(zip(d["smiles"], y))

    col = pd.DataFrame({
        f"{name}_prob": mean, f"{name}_dp": sd, f"{name}_tanimoto_max": tmax,
        f"{name}_no_dataset": ident,
        f"{name}_rotulo_real": [label_known.get(s, np.nan) for s in plants["smiles"]],
    })
    preds_plants = col if preds_plants is None else pd.concat([preds_plants, col], axis=1)
    metrics["endpoints"][name] = {"dados": st, "validacao": res,
                                  "plantas_identicas_ao_dataset": int(sum(ident)),
                                  "plantas_tanimoto_max_mediana": float(np.median(tmax)),
                                  "plantas_tanimoto_max_menor_0_4": int((tmax < 0.4).sum())}
    e = res["Ensemble"]
    print(f"[{name}] n={st['moleculas_finais']} pos={st['taxa_positivos']:.3f} | ensemble scaffold "
          f"ROC-AUC {e['roc_auc_media']:.3f}±{e['roc_auc_dp']:.3f}  PR-AUC {e['pr_auc_media']:.3f}±{e['pr_auc_dp']:.3f} "
          f"(baseline PR {y.mean():.3f})", flush=True)

json.dump(metrics, open(OUT / "admet_validation_metrics.json", "w"), indent=2, ensure_ascii=False)

summ = []
for name in ENDPOINTS:
    m = metrics["endpoints"][name]
    for mname in ["RF", "LightGBM", "Ensemble"]:
        r = m["validacao"][mname]
        summ.append({"endpoint": name, "modelo": mname, "n_moleculas": m["dados"]["moleculas_finais"],
                     "taxa_positivos": m["dados"]["taxa_positivos"],
                     **{k: r[k] for k in ["roc_auc_media", "roc_auc_dp", "pr_auc_media", "pr_auc_dp",
                                          "roc_auc_oof", "pr_auc_oof"]},
                     "baseline_pr_auc": m["validacao"]["baseline_pr_auc"]})
pd.DataFrame(summ).to_csv(OUT / "admet_validation_summary.csv", index=False)

# ---------------- junta com a Etapa 1
scr = pd.read_csv(ROOT / "results" / "nubbe_screening_all.csv")
scr_pl = scr[scr["isolado_de_planta"] == True].set_index("nubbe_id").loc[plants["nubbe_id"]].reset_index()
keep = ["nubbe_id", "smiles", "nome", "organismos", "familias", "prob_ativo_media", "prob_ativo_dp_ensemble",
        "pIC50_previsto_media", "tanimoto_max_treino", "identica_ao_treino", "MW", "LogP", "lipinski_violacoes",
        "QED", "pains_alertas", "pains", "passa_filtros", "dentro_dominio"]
out = pd.concat([scr_pl[keep], preds_plants], axis=1)


def classify(r):
    alertas = []
    if r["DILI_prob"] >= LIMIAR: alertas.append("DILI")
    if r["AMES_prob"] >= LIMIAR: alertas.append("AMES")
    if r["hERG_prob"] >= LIMIAR: alertas.append("hERG")
    if r["HIA_Hou_prob"] < LIMIAR: alertas.append("HIA baixa")
    tox = [a for a in alertas if a != "HIA baixa"]
    if not tox and not alertas:
        cls = "sem alerta previsto"
    elif not tox:
        cls = "sem alerta de toxicidade, absorção prevista baixa"
    else:
        cls = f"{len(tox)} alerta(s) de toxicidade: " + ", ".join(tox)
    return pd.Series({"n_alertas_toxicidade": len(tox), "alertas": "; ".join(alertas), "seguranca_admet": cls})


out = pd.concat([out, out.apply(classify, axis=1)], axis=1)
out.to_csv(OUT / "nubbe_admet_predictions.csv", index=False)

top = pd.read_csv(ROOT / "results" / "nubbe_top_candidates.csv")
tc = top[["rank", "nubbe_id"]].merge(out, on="nubbe_id", how="left")
tc.to_csv(OUT / "top_candidates_admet_profile.csv", index=False)
print("plantas:", len(out), "top:", len(tc), "sem predição:", int(tc["DILI_prob"].isna().sum()))
print(out["seguranca_admet"].value_counts().to_string())
