"""
07 - Batalha GNN (rede neural de grafo) vs. modelos clássicos nos mesmos 3 splits de 5 folds do script 03.

Os splits (aleatório, Bemis-Murcko scaffold, cluster de Butina por Tanimoto) são reconstruídos com as MESMAS
funções e a mesma seed (42) do 03_train_and_validate.py, e conferidos contra results/validation_metrics.json
(tamanhos e nº de ativos por fold).

GNN: MPNN do tipo GINE (Xu et al., 2019 / Hu et al., 2020), implementada em PyTorch puro.
  nó   : nº atômico (embedding), grau, carga formal, hibridização, aromaticidade, nº de H, em anel
  aresta: tipo de ligação, conjugada, em anel (projeção linear somada à mensagem)
  3 camadas de mensagem -> soma das saídas de cada camada -> [mean pooling || max pooling] -> MLP -> logit
  BCEWithLogitsLoss com pos_weight, AdamW, cosine annealing, early stopping por ROC-AUC numa validação
  interna de 10% do treino (estratificada; nos splits por grupo, grupos inteiros ficam de um lado só).
  Previsão do fold = média de 3 seeds.

Saídas: results/gnn/gnn_validation_metrics.json, results/gnn/gnn_vs_classical_comparison.csv,
        results/gnn/gnn_cv_predictions.csv
"""
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, matthews_corrcoef
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit, StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
OUT = RES / "gnn"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
N_SPLITS = 5
BUTINA_SIM = 0.6
GNN_SEEDS = [0, 1, 2]
MAX_EPOCHS = 300
PATIENCE = 30
BATCH = 128
torch.set_num_threads(2)

clf_df = pd.read_csv(ROOT / "data" / "chembl_dengue_clean.csv")


# ---------------------------------------------------------------- splits (cópia exata do 03)
def murcko(smi, idx):
    scaf = MurckoScaffold.MurckoScaffoldSmiles(smiles=smi, includeChirality=False)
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


def make_splits(smiles, y):
    smiles = list(smiles)
    out = {}
    out["aleatorio"] = list(StratifiedKFold(N_SPLITS, shuffle=True, random_state=SEED).split(smiles, y))
    scaf = np.array([murcko(s, i) for i, s in enumerate(smiles)])
    out["scaffold"] = balanced_group_folds(scaf, y, stratify=True)
    bg, n_clusters = butina_groups(smiles)
    out["cluster_tanimoto"] = balanced_group_folds(bg, y, stratify=True)
    groups = {"aleatorio": None, "scaffold": scaf, "cluster_tanimoto": bg}
    info = {"n_esqueletos_murcko_distintos": int(len(set(scaf))), "n_clusters_butina": int(n_clusters)}
    return out, groups, info


# ---------------------------------------------------------------- grafos
ATOMIC = [1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 34, 35, 53]  # último índice = "outro"
HYB = [Chem.HybridizationType.SP, Chem.HybridizationType.SP2, Chem.HybridizationType.SP3,
       Chem.HybridizationType.SP3D, Chem.HybridizationType.SP3D2]
BONDS = [Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC]


def onehot(v, choices):
    x = [0.0] * (len(choices) + 1)
    x[choices.index(v) if v in choices else len(choices)] = 1.0
    return x


def mol_to_graph(smi):
    mol = Chem.MolFromSmiles(smi)
    z, feat = [], []
    for a in mol.GetAtoms():
        an = a.GetAtomicNum()
        z.append(ATOMIC.index(an) if an in ATOMIC else len(ATOMIC))
        feat.append([min(a.GetDegree(), 5) / 5.0, a.GetFormalCharge() / 2.0]
                    + onehot(a.GetHybridization(), HYB)[:-1]
                    + [float(a.GetIsAromatic()), min(a.GetTotalNumHs(), 4) / 4.0, float(a.IsInRing())])
    src, dst, ef = [], [], []
    for b in mol.GetBonds():
        e = onehot(b.GetBondType(), BONDS)[:-1] + [float(b.GetIsConjugated()), float(b.IsInRing())]
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        src += [i, j]; dst += [j, i]; ef += [e, e]
    n = mol.GetNumAtoms()
    return (np.array(z, dtype=np.int64), np.array(feat, dtype=np.float32).reshape(n, -1),
            np.array(src, dtype=np.int64), np.array(dst, dtype=np.int64),
            np.array(ef, dtype=np.float32).reshape(-1, EDGE_F))


NODE_F = 2 + 5 + 3
EDGE_F = 6


def collate(graphs, idx):
    Z, F, S, D, E, B = [], [], [], [], [], []
    off = 0
    for k, i in enumerate(idx):
        z, f, s, d, e = graphs[i]
        Z.append(z); F.append(f); S.append(s + off); D.append(d + off); E.append(e)
        B.append(np.full(len(z), k, dtype=np.int64))
        off += len(z)
    t = lambda a, dt: torch.as_tensor(np.concatenate(a), dtype=dt)
    return (t(Z, torch.long), t(F, torch.float32), t(S, torch.long), t(D, torch.long),
            t(E, torch.float32), t(B, torch.long), len(idx))


def scatter_sum(x, index, n):
    out = torch.zeros(n, x.size(1), dtype=x.dtype)
    return out.index_add_(0, index, x)


def scatter_max(x, index, n):
    out = torch.full((n, x.size(1)), -1e9, dtype=x.dtype)
    return out.scatter_reduce_(0, index.unsqueeze(1).expand_as(x), x, reduce="amax", include_self=True)


class GINELayer(nn.Module):
    def __init__(self, h, drop):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.edge = nn.Linear(EDGE_F, h)
        self.mlp = nn.Sequential(nn.Linear(h, 2 * h), nn.ReLU(), nn.Linear(2 * h, h))
        self.bn = nn.BatchNorm1d(h)
        self.drop = nn.Dropout(drop)

    def forward(self, x, src, dst, e):
        msg = torch.relu(x[src] + self.edge(e))
        agg = scatter_sum(msg, dst, x.size(0))
        out = self.mlp((1 + self.eps) * x + agg)
        return self.drop(torch.relu(self.bn(out)))


class GINE(nn.Module):
    def __init__(self, h=64, layers=3, drop=0.2):
        super().__init__()
        self.emb = nn.Embedding(len(ATOMIC) + 1, h)
        self.inp = nn.Linear(NODE_F, h)
        self.layers = nn.ModuleList([GINELayer(h, drop) for _ in range(layers)])
        self.head = nn.Sequential(nn.Linear(2 * h, h), nn.ReLU(), nn.Dropout(drop), nn.Linear(h, 1))

    def forward(self, batch):
        z, f, src, dst, e, b, n = batch
        x = self.emb(z) + self.inp(f)
        total = 0
        for layer in self.layers:
            x = layer(x, src, dst, e)
            total = total + x  # soma das representações de cada camada (estilo GIN)
        g = torch.cat([scatter_sum(total, b, n) / torch.bincount(b, minlength=n).unsqueeze(1),
                       scatter_max(total, b, n)], dim=1)
        return self.head(g).squeeze(1)


def predict(model, graphs, idx):
    model.eval()
    ps = []
    with torch.no_grad():
        for k in range(0, len(idx), 512):
            ps.append(torch.sigmoid(model(collate(graphs, idx[k:k + 512]))).numpy())
    return np.concatenate(ps)


def train_one(graphs, y, tr_idx, va_idx, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = GINE()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS)
    pos_w = torch.tensor([(y[tr_idx] == 0).sum() / max((y[tr_idx] == 1).sum(), 1)], dtype=torch.float32)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    yt = torch.as_tensor(y, dtype=torch.float32)
    best, best_state, best_ep, bad = -1.0, None, 0, 0
    for ep in range(1, MAX_EPOCHS + 1):
        model.train()
        perm = rng.permutation(tr_idx)
        for k in range(0, len(perm), BATCH):
            bidx = perm[k:k + BATCH]
            if len(bidx) < 2:
                continue
            opt.zero_grad()
            loss = lossf(model(collate(graphs, bidx)), yt[bidx])
            loss.backward()
            opt.step()
        sched.step()
        auc = roc_auc_score(y[va_idx], predict(model, graphs, va_idx))
        if auc > best + 1e-4:
            best, best_state, best_ep, bad = auc, copy.deepcopy(model.state_dict()), ep, 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, best, best_ep, ep


def inner_split(tr, y, groups, seed):
    if groups is None:
        a, b = next(StratifiedShuffleSplit(1, test_size=0.1, random_state=seed).split(tr, y[tr]))
    else:
        sgkf = StratifiedGroupKFold(10, shuffle=True, random_state=seed)
        a, b = next(sgkf.split(tr, y[tr], groups[tr]))
    return tr[a], tr[b]


# ---------------------------------------------------------------- execução
t0 = time.time()
y = clf_df["active"].values.astype(int)
splits, groups, info = make_splits(clf_df["smiles"], y)
prev = json.load(open(RES / "validation_metrics.json"))["splits"]["classificacao"]
check = {**info, "n_moleculas": int(len(y)), "n_ativos": int(y.sum())}
for sname, folds in splits.items():
    check[f"folds_{sname}"] = [{"teste": int(len(te)), "ativos_teste": int(y[te].sum())} for _, te in folds]
same = all(check[k] == prev[k] for k in check)
print("splits idênticos ao 03 (tamanhos/ativos por fold):", same, flush=True)
assert same, (check, prev)

graphs = [mol_to_graph(s) for s in clf_df["smiles"]]
results = {"config": {"seed_splits": SEED, "n_splits": N_SPLITS, "butina_similaridade": BUTINA_SIM,
                      "arquitetura": "GINE em PyTorch puro, hidden 64, 3 camadas, mean+max pooling",
                      "gnn_seeds": GNN_SEEDS, "max_epochs": MAX_EPOCHS, "patience": PATIENCE,
                      "batch": BATCH, "otimizador": "AdamW lr 1e-3 wd 1e-4, cosine",
                      "validacao_interna": "10% do treino, estratificada (por grupo nos splits scaffold/cluster)",
                      "limiar_classificacao": 0.5, "execucao": "45 treinos em paralelo (ProcessPoolExecutor, 7 processos, 1 thread cada)", "torch": torch.__version__},
           "splits": check, "splits_identicos_ao_03": bool(same), "classificacao": [], "folds_detalhe": []}
preds = []
# paraleliza os 45 treinos (3 splits x 5 folds x 3 seeds); cada processo usa 1 thread.
# Os splits, seeds e hiperparâmetros são os mesmos da versão sequencial.
N_WORKERS = 7


def job(args):
    sname, k, s = args
    torch.set_num_threads(1)
    tr, te = splits[sname][k]
    itr, iva = inner_split(tr, y, groups[sname], SEED + s)
    model, va_auc, best_ep, last_ep = train_one(graphs, y, itr, iva, 100 * s + k)
    p = predict(model, graphs, te)
    det = {"split": sname, "fold": k, "seed": s, "n_treino_interno": len(itr),
           "n_val_interna": len(iva), "roc_auc_val_interna": float(va_auc),
           "melhor_epoca": best_ep, "epocas_rodadas": last_ep}
    print(f"[{sname}] fold {k} seed {s}: melhor época {best_ep}/{last_ep} ({time.time() - t0:.0f}s)", flush=True)
    return sname, k, s, p, det


jobs = [(sname, k, s) for sname in splits for k in range(N_SPLITS) for s in GNN_SEEDS]
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
with ProcessPoolExecutor(N_WORKERS, mp_context=mp.get_context("fork")) as ex:
    done = list(ex.map(job, jobs))
out = {(a, b, c): (p, d) for a, b, c, p, d in done}

for sname, folds in splits.items():
    oof = np.zeros(len(y))
    fold_rows = []
    for k, (tr, te) in enumerate(folds):
        ps = []
        for s in GNN_SEEDS:
            p, det = out[(sname, k, s)]
            ps.append(p)
            results["folds_detalhe"].append(det)
        p = np.mean(ps, axis=0)
        oof[te] = p
        yh = (p >= 0.5).astype(int)
        fold_rows.append({"roc_auc": roc_auc_score(y[te], p), "pr_auc": average_precision_score(y[te], p),
                          "f1": f1_score(y[te], yh), "mcc": matthews_corrcoef(y[te], yh)})
        print(f"[{sname}] fold {k}: ROC {fold_rows[-1]['roc_auc']:.3f} PR {fold_rows[-1]['pr_auc']:.3f}", flush=True)
    fr = pd.DataFrame(fold_rows)
    row = {"split": sname, "modelo": "GNN_GINE"}
    for c in fr.columns:
        row[f"{c}_media"] = float(fr[c].mean())
        row[f"{c}_dp"] = float(fr[c].std(ddof=0))
    row["roc_auc_oof"] = float(roc_auc_score(y, oof))
    row["pr_auc_oof"] = float(average_precision_score(y, oof))
    row["f1_oof"] = float(f1_score(y, (oof >= 0.5).astype(int)))
    row["mcc_oof"] = float(matthews_corrcoef(y, (oof >= 0.5).astype(int)))
    results["classificacao"].append(row)
    preds.append(pd.DataFrame({"split": sname, "modelo": "GNN_GINE", "mol_id": clf_df["mol_id"], "y": y, "pred": oof}))
    print(f"[clf] {sname:16s} GNN_GINE  ROC-AUC {row['roc_auc_media']:.3f}  PR-AUC {row['pr_auc_media']:.3f}  "
          f"F1 {row['f1_media']:.3f}  MCC {row['mcc_media']:.3f}", flush=True)

results["tempo_total_s"] = time.time() - t0
json.dump(results, open(OUT / "gnn_validation_metrics.json", "w"), indent=2, ensure_ascii=False)
pd.concat(preds).to_csv(OUT / "gnn_cv_predictions.csv", index=False)

base = pd.read_csv(RES / "validation_summary.csv")
base = base[base["tarefa"] == "classificacao"]
mets = ["roc_auc", "pr_auc", "f1", "mcc"]
cols = ["split", "modelo"] + [f"{m}_{suf}" for m in mets for suf in ("media", "dp")] + [f"{m}_oof" for m in mets]
comp = pd.concat([base[cols], pd.DataFrame(results["classificacao"])[cols]], ignore_index=True)
order_s = {"aleatorio": 0, "scaffold": 1, "cluster_tanimoto": 2}
order_m = {"RegressaoLogistica": 0, "RandomForest": 1, "LightGBM": 2, "MLP": 3, "GNN_GINE": 4}
comp = comp.sort_values(["split", "modelo"], key=lambda c: c.map(order_s) if c.name == "split" else c.map(order_m))
comp["rank_pr_auc_no_split"] = comp.groupby("split")["pr_auc_media"].rank(ascending=False).astype(int)
comp.to_csv(OUT / "gnn_vs_classical_comparison.csv", index=False)
print(comp[["split", "modelo", "roc_auc_media", "pr_auc_media", "f1_media", "mcc_media", "rank_pr_auc_no_split"]].round(3).to_string())
print(f"tempo total {results['tempo_total_s']:.0f}s")
