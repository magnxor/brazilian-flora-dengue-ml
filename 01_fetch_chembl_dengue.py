"""
01 - Baixa e limpa as bioatividades da protease NS2B-NS3 do vírus da Dengue no ChEMBL.

Uso:  python 01_fetch_chembl_dengue.py          (usa os JSONs já baixados em data/raw, se existirem)
      python 01_fetch_chembl_dengue.py --force  (baixa tudo de novo da API)

Saídas: data/chembl_dengue_clean.csv, data/chembl_dengue_regression.csv, results/chembl_dataset_stats.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from common import standardize

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)
API = "https://www.ebi.ac.uk/chembl/api/data"
FORCE = "--force" in sys.argv

# Corte de atividade: ativo se IC50 <= 10 uM  <=>  pIC50 >= 5.0
ACTIVE_PIC50 = 5.0
CUTOFF_NM = 10_000.0


def get_json(url, params=None):
    for k in range(6):
        try:
            r = requests.get(url, params=params, timeout=120)
            r.raise_for_status()
            return r.json()
        except Exception as e:  # rede instável: tenta de novo
            print("  nova tentativa:", e)
            time.sleep(5 * (k + 1))
    raise RuntimeError(f"falha ao baixar {url}")


def fetch_all(endpoint, params):
    out, offset = [], 0
    while True:
        d = get_json(f"{API}/{endpoint}.json", {**params, "limit": 1000, "offset": offset})
        key = [k for k in d if k != "page_meta"][0]
        out += d[key]
        if not d["page_meta"]["next"]:
            return out
        offset += 1000


status = get_json(f"{API}/status.json")
print("ChEMBL:", status.get("chembl_db_version"), status.get("chembl_release_date"))

# 1) Todos os alvos cujo organismo é Dengue
targets_file = RAW / "targets_dengue.json"
if FORCE or not targets_file.exists():
    targets = fetch_all("target", {"organism__icontains": "dengue"})
    json.dump(targets, open(targets_file, "w"))
else:
    targets = json.load(open(targets_file))
targets = [t for t in targets if "dengue" in (t.get("organism") or "").lower()]
target_ids = [t["target_chembl_id"] for t in targets]
print("Alvos com organismo Dengue:", len(target_ids))
for t in targets:
    print(" ", t["target_chembl_id"], "|", t["pref_name"], "|", t["target_type"], "|", t["organism"])

# 2) Todas as atividades desses alvos
acts = []
for tid in target_ids:
    f = RAW / f"chembl_activities_{tid}.json"
    if FORCE or not f.exists():
        a = fetch_all("activity", {"target_chembl_id": tid})
        json.dump(a, open(f, "w"))
    else:
        a = json.load(open(f))
    acts += a
df = pd.DataFrame(acts)
n_raw_all = len(df)

# 3) Filtro: IC50/Ki em nM, ensaios da PROTEASE NS2B-NS3
#    (o alvo CHEMBL5980 é a poliproteína inteira e mistura ensaios de helicase NS3,
#     metiltransferase NS5 e enzima de capeamento; por isso filtramos pela descrição do ensaio)
d = df[df["standard_type"].isin(["IC50", "Ki"]) & (df["standard_units"] == "nM")].copy()
n_ic50_ki = len(d)
desc = d["assay_description"].fillna("")
is_prot = desc.str.contains(r"protease|NS3pro|NS2B|NS3B", case=False, regex=True)
# ensaios em célula humana/animal ou de interação proteína-proteína não medem inibição enzimática
is_cell_or_ppi = desc.str.contains(r"helicase|methyltransferase|capping|protein protein interaction|Huh|HEK293", case=False, regex=True)
excluded_assays = sorted(desc[is_prot & is_cell_or_ppi].unique().tolist())
d = d[is_prot & ~is_cell_or_ppi].copy()
n_protease = len(d)
d["standard_value"] = pd.to_numeric(d["standard_value"], errors="coerce")
d = d[d["standard_value"] > 0]
relation_counts = d["standard_relation"].fillna("sem relação").value_counts().to_dict()

# 4) Padronização com RDKit
std = d["canonical_smiles"].apply(standardize)
d["smiles_clean"] = [s[1] for s in std]
n_invalid = int(d["smiles_clean"].isna().sum())
d = d.dropna(subset=["smiles_clean"])

# 5) Classificação de cada medida
#    '='  : valor exato -> ativo se valor <= 10 000 nM
#    '>' ou '>=': IC50 maior que o valor -> se valor >= 10 000 nM, o composto é inativo no corte
#    '<'  : IC50 menor que o valor -> se valor <= 10 000 nM, o composto é ativo no corte
def label_measurement(rel, v):
    if rel == "=":
        return int(v <= CUTOFF_NM)
    if rel in (">", ">="):
        return 0 if v >= CUTOFF_NM else np.nan
    if rel in ("<", "<="):
        return 1 if v <= CUTOFF_NM else np.nan
    return np.nan

d["meas_label"] = [label_measurement(r, v) for r, v in zip(d["standard_relation"], d["standard_value"])]
d["pic50_exact"] = np.where(d["standard_relation"] == "=", 9 - np.log10(d["standard_value"]), np.nan)

rows = []
for smi, g in d.groupby("smiles_clean"):
    exact = g["pic50_exact"].dropna()
    labels = g["meas_label"].dropna()
    cens_inactive = g[(g["standard_relation"].isin([">", ">="])) & (g["meas_label"] == 0)]
    if len(exact):
        pic50 = float(exact.median())
        active = int(pic50 >= ACTIVE_PIC50)
        source = "mediana de medidas exatas"
    elif len(labels):
        pic50 = np.nan
        active = int(labels.mean() >= 0.5)
        source = "apenas medidas censuradas ('>' ou '<')"
    else:
        continue
    conflict = bool(len(labels) and labels.nunique() > 1)
    rows.append({
        "smiles": smi,
        "molecule_chembl_ids": ";".join(sorted(set(g["molecule_chembl_id"].dropna()))),
        "target_chembl_ids": ";".join(sorted(set(g["target_chembl_id"]))),
        "n_records": len(g),
        "n_exact": int(len(exact)),
        "n_censored_inactive": int(len(cens_inactive)),
        "pIC50_median": pic50,
        "active": active,
        "label_source": source,
        "label_conflict": conflict,
    })
clean = pd.DataFrame(rows).sort_values("smiles").reset_index(drop=True)
clean.insert(0, "mol_id", [f"DENV{i+1:05d}" for i in range(len(clean))])
clean.to_csv(ROOT / "data" / "chembl_dengue_clean.csv", index=False)

reg = clean[clean["n_exact"] > 0].copy()
reg.to_csv(ROOT / "data" / "chembl_dengue_regression.csv", index=False)

p = clean["pIC50_median"].dropna()
stats = {
    "chembl_version": status.get("chembl_db_version"),
    "chembl_release_date": status.get("chembl_release_date"),
    "targets_dengue_consultados": {t["target_chembl_id"]: f'{t["pref_name"]} | {t["target_type"]} | {t["organism"]}' for t in targets},
    "alvos_que_contribuiram_com_registros_de_protease": clean["target_chembl_ids"].str.split(";").explode().value_counts().to_dict(),
    "registros_brutos_todos_os_alvos_dengue": int(n_raw_all),
    "registros_IC50_Ki_em_nM": int(n_ic50_ki),
    "registros_protease_NS2B_NS3": int(n_protease),
    "ensaios_excluidos_celulares_ou_ppi": excluded_assays,
    "relacoes": relation_counts,
    "registros_smiles_invalido_ou_ausente": n_invalid,
    "moleculas_unicas_validas": int(len(clean)),
    "moleculas_com_pIC50_exato": int(len(reg)),
    "moleculas_so_com_medida_censurada": int((clean["n_exact"] == 0).sum()),
    "moleculas_com_rotulos_conflitantes": int(clean["label_conflict"].sum()),
    "corte_atividade": "ativo se IC50 <= 10 uM (pIC50 >= 5.0)",
    "ativos": int(clean["active"].sum()),
    "inativos": int((clean["active"] == 0).sum()),
    "fracao_ativos": float(clean["active"].mean()),
    "pIC50_distribuicao_medidas_exatas_por_molecula": {k: float(v) for k, v in p.describe().to_dict().items()},
    "pIC50_quantis": {str(q): float(p.quantile(q)) for q in [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]},
}
json.dump(stats, open(ROOT / "results" / "chembl_dataset_stats.json", "w"), indent=2, ensure_ascii=False)
print(json.dumps(stats, indent=2, ensure_ascii=False))
