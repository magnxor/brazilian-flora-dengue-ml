"""
03 - Treina e audita os modelos contra vazamento estrutural.

Classificação (ativo = IC50 <= 10 uM, pIC50 >= 5.0) e regressão de pIC50 (só moléculas com medida exata).
Validação cruzada de 5 folds com 3 estratégias:
  1. aleatória (StratifiedKFold / KFold)
  2. Bemis-Murcko scaffold (esqueletos iguais ficam no mesmo fold)
  3. cluster de Butina por Tanimoto (similaridade 0.6; clusters inteiros ficam no mesmo fold)
Modelos: Regressão Logística/Ridge, Random Forest, LightGBM, MLP.

Saídas: results/validation_metrics.json, results/validation_summary.csv, results/cv_predictions.csv
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem import rdFingerprintGenerator
from rdkit import DataStructs
from rdkit.ML.Cluster import Butina
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score,
                             matthews_corrcoef, mean_squared_error, r2_score)
from sklearn.model_selection import StratifiedKFold, KFold, StratifiedGroupKFold, GroupKFold
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

from common import featurize

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
SEED = 42
N_SPLITS = 5
BUTINA_SIM = 0.6

# ---------------------------------------------------------------- dados
clf_df = pd.read_csv(ROOT / "data" / "chembl_dengue_clean.csv")
reg_df = pd.read_csv(ROOT / "data" / "chembl_dengue_regression.csv")


def murcko(smi, idx):
    scaf = MurckoScaffold.MurckoScaffoldSmiles(smiles=smi, includeChirality=False)
    # moléculas sem anel têm esqueleto vazio; cada uma vira um grupo próprio
    return scaf if scaf else f"SEM_ANEL_{idx}"


def butina_groups(smiles, sim=BUTINA_SIM):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles]
    n = len(fps)
    dists = []
    for i in range(1, n):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        dists.extend([1 - x for x in sims])
    clusters = Butina.ClusterData(dists, n, 1 - sim, isDistData=True)
    groups = np.zeros(n, dtype=int)
    for cid, members in enumerate(clusters):
        for m in members:
            groups[m] = cid
    return groups, len(clusters)


def balanced_group_folds(groups, y, n_splits=N_SPLITS, seed=SEED, stratify=True):
    """Distribui grupos inteiros em n_splits folds, equilibrando tamanho (e nº de ativos)."""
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
            # custo = quanto o fold passaria do tamanho alvo (normalizado)
            size_cost = (fold_size[f] + r["size"]) / target_size
            if stratify and target_pos > 0:
                pos_cost = (fold_pos[f] + r["sum"]) / target_pos
                cost = size_cost + pos_cost
            else:
                cost = size_cost
            if best_cost is None or cost < best_cost:
                best, best_cost = f, cost
        assign[r["g"]] = best
        fold_size[best] += r["size"]
        fold_pos[best] += r["sum"]
    fold_of = np.array([assign[g] for g in groups])
    return [(np.where(fold_of != f)[0], np.where(fold_of == f)[0]) for f in range(n_splits)]


def make_splits(smiles, y, task):
    strat = task == "clf"
    smiles = list(smiles)
    out = {}
    if strat:
        out["aleatorio"] = list(StratifiedKFold(N_SPLITS, shuffle=True, random_state=SEED).split(smiles, y))
    else:
        out["aleatorio"] = list(KFold(N_SPLITS, shuffle=True, random_state=SEED).split(smiles))
    scaf = np.array([murcko(s, i) for i, s in enumerate(smiles)])
    out["scaffold"] = balanced_group_folds(scaf, y, stratify=strat)
    bg, n_clusters = butina_groups(smiles)
    out["cluster_tanimoto"] = balanced_group_folds(bg, y, stratify=strat)
    info = {
        "n_esqueletos_murcko_distintos": int(len(set(scaf))),
        "n_clusters_butina": int(n_clusters),
    }
    return out, info


# ---------------------------------------------------------------- modelos
def clf_models(seed=SEED):
    return {
        "RegressaoLogistica": ("scale", lambda: LogisticRegression(max_iter=5000, class_weight="balanced", C=1.0)),
        "RandomForest": ("raw", lambda: RandomForestClassifier(n_estimators=500, class_weight="balanced_subsample", n_jobs=-1, random_state=seed)),
        "LightGBM": ("raw", lambda: lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=31, class_weight="balanced", random_state=seed, n_jobs=-1, verbose=-1)),
        "MLP": ("scale", lambda: MLPClassifier(hidden_layer_sizes=(256, 64), alpha=1e-3, max_iter=300, early_stopping=True, random_state=seed)),
    }


def reg_models(seed=SEED):
    return {
        "Ridge": ("scale", lambda: Ridge(alpha=10.0)),
        "RandomForest": ("raw", lambda: RandomForestRegressor(n_estimators=500, n_jobs=-1, random_state=seed)),
        "LightGBM": ("raw", lambda: lgb.LGBMRegressor(n_estimators=500, learning_rate=0.05, num_leaves=31, random_state=seed, n_jobs=-1, verbose=-1)),
        "MLP": ("scale", lambda: MLPRegressor(hidden_layer_sizes=(256, 64), alpha=1e-3, max_iter=500, early_stopping=True, random_state=seed)),
    }


def prep(X, tr, te, mode):
    if mode == "raw":
        return X[tr], X[te]
    # padroniza só os 8 descritores (últimas colunas); bits ficam 0/1
    sc = StandardScaler().fit(X[tr, 2048:])
    Xtr, Xte = X[tr].copy(), X[te].copy()
    Xtr[:, 2048:] = sc.transform(X[tr, 2048:])
    Xte[:, 2048:] = sc.transform(X[te, 2048:])
    return Xtr, Xte


results = {"config": {"seed": SEED, "n_splits": N_SPLITS, "butina_similaridade": BUTINA_SIM,
                      "features": "Morgan/ECFP4 (raio 2, 2048 bits) + MW, LogP, TPSA, HBD, HBA, RotBonds, AromaticRings, QED",
                      "limiar_classificacao": 0.5},
           "splits": {}, "classificacao": [], "regressao": []}
preds = []

# ---------------------------------------------------------------- classificação
Xc, _, _ = featurize(clf_df["smiles"])
yc = clf_df["active"].values.astype(int)
splits, info = make_splits(clf_df["smiles"], yc, "clf")
results["splits"]["classificacao"] = {**info, "n_moleculas": int(len(yc)), "n_ativos": int(yc.sum())}
for sname, folds in splits.items():
    results["splits"]["classificacao"][f"folds_{sname}"] = [
        {"teste": int(len(te)), "ativos_teste": int(yc[te].sum())} for _, te in folds]
    for mname, (mode, factory) in clf_models().items():
        oof = np.zeros(len(yc))
        fold_rows = []
        for k, (tr, te) in enumerate(folds):
            Xtr, Xte = prep(Xc, tr, te, mode)
            m = factory().fit(Xtr, yc[tr])
            p = m.predict_proba(Xte)[:, 1]
            oof[te] = p
            yh = (p >= 0.5).astype(int)
            fold_rows.append({
                "roc_auc": roc_auc_score(yc[te], p) if len(set(yc[te])) > 1 else np.nan,
                "pr_auc": average_precision_score(yc[te], p) if len(set(yc[te])) > 1 else np.nan,
                "f1": f1_score(yc[te], yh),
                "mcc": matthews_corrcoef(yc[te], yh),
            })
        fr = pd.DataFrame(fold_rows)
        row = {"split": sname, "modelo": mname}
        for c in fr.columns:
            row[f"{c}_media"] = float(fr[c].mean())
            row[f"{c}_dp"] = float(fr[c].std(ddof=0))
        row["roc_auc_oof"] = float(roc_auc_score(yc, oof))
        row["pr_auc_oof"] = float(average_precision_score(yc, oof))
        row["f1_oof"] = float(f1_score(yc, (oof >= 0.5).astype(int)))
        row["mcc_oof"] = float(matthews_corrcoef(yc, (oof >= 0.5).astype(int)))
        results["classificacao"].append(row)
        preds.append(pd.DataFrame({"tarefa": "classificacao", "split": sname, "modelo": mname,
                                   "mol_id": clf_df["mol_id"], "y": yc, "pred": oof}))
        print(f"[clf] {sname:16s} {mname:18s} ROC-AUC {row['roc_auc_media']:.3f}  PR-AUC {row['pr_auc_media']:.3f}  F1 {row['f1_media']:.3f}  MCC {row['mcc_media']:.3f}", flush=True)

# ---------------------------------------------------------------- regressão
Xr, _, _ = featurize(reg_df["smiles"])
yr = reg_df["pIC50_median"].values.astype(float)
splits_r, info_r = make_splits(reg_df["smiles"], yr, "reg")
results["splits"]["regressao"] = {**info_r, "n_moleculas": int(len(yr))}
for sname, folds in splits_r.items():
    results["splits"]["regressao"][f"folds_{sname}"] = [{"teste": int(len(te))} for _, te in folds]
    for mname, (mode, factory) in reg_models().items():
        oof = np.zeros(len(yr))
        fold_rows = []
        for k, (tr, te) in enumerate(folds):
            Xtr, Xte = prep(Xr, tr, te, mode)
            m = factory().fit(Xtr, yr[tr])
            p = m.predict(Xte)
            oof[te] = p
            fold_rows.append({
                "rmse": float(np.sqrt(mean_squared_error(yr[te], p))),
                "r2": float(r2_score(yr[te], p)),
                "spearman": float(spearmanr(yr[te], p).statistic),
            })
        fr = pd.DataFrame(fold_rows)
        row = {"split": sname, "modelo": mname}
        for c in fr.columns:
            row[f"{c}_media"] = float(fr[c].mean())
            row[f"{c}_dp"] = float(fr[c].std(ddof=0))
        row["rmse_oof"] = float(np.sqrt(mean_squared_error(yr, oof)))
        row["r2_oof"] = float(r2_score(yr, oof))
        row["spearman_oof"] = float(spearmanr(yr, oof).statistic)
        results["regressao"].append(row)
        preds.append(pd.DataFrame({"tarefa": "regressao", "split": sname, "modelo": mname,
                                   "mol_id": reg_df["mol_id"], "y": yr, "pred": oof}))
        print(f"[reg] {sname:16s} {mname:18s} RMSE {row['rmse_media']:.3f}  R2 {row['r2_media']:.3f}  rho {row['spearman_media']:.3f}", flush=True)

results["baseline_pr_auc_classificacao"] = float(yc.mean())
json.dump(results, open(RES / "validation_metrics.json", "w"), indent=2, ensure_ascii=False)

summ = pd.concat([
    pd.DataFrame(results["classificacao"]).assign(tarefa="classificacao"),
    pd.DataFrame(results["regressao"]).assign(tarefa="regressao"),
], ignore_index=True)
cols = ["tarefa", "split", "modelo"] + [c for c in summ.columns if c not in ("tarefa", "split", "modelo")]
summ[cols].to_csv(RES / "validation_summary.csv", index=False)
pd.concat(preds).to_csv(RES / "cv_predictions.csv", index=False)
print(json.dumps(results["splits"], indent=1, ensure_ascii=False))
