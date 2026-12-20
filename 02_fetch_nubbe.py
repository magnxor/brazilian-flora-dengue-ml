"""
02 - Obtém as moléculas do NuBBE_DB (produtos naturais da biodiversidade brasileira).

O portal original (https://nubbe.iq.unesp.br/portal/) não respondeu a partir desta máquina
(erro de TLS na conexão). Foi usado o dump do NuBBE em JSON publicado no repositório
nubbeKG (https://github.com/chemnet-io/nubbeKG, arquivo oldJsonData/output.json), que traz
SMILES, nome do composto, gênero/espécie de origem e tipo de isolamento.

Para comparação, também é lido o LANaPDB v4 (https://github.com/alexgoga21/LANaPDB-version-4),
que inclui os registros marcados como "NuBBE".

Saída: data/nubbe_clean.csv, results/nubbe_dataset_stats.json
"""
import json
from pathlib import Path

import pandas as pd
import requests

from common import standardize

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

NUBBEKG_URL = "https://raw.githubusercontent.com/chemnet-io/nubbeKG/HEAD/oldJsonData/output.json"
LANAPDB_URL = "https://raw.githubusercontent.com/alexgoga21/LANaPDB-version-4/HEAD/lanapdb_v4.xlsx"


def download(url, path):
    if not path.exists():
        r = requests.get(url, timeout=180)
        r.raise_for_status()
        path.write_bytes(r.content)
    return path


kg_path = download(NUBBEKG_URL, RAW / "nubbeKG_output.json")
lana_path = download(LANAPDB_URL, RAW / "lanapdb_v4.xlsx")

kg = pd.DataFrame(json.load(open(kg_path)))
n_rows = len(kg)
kg = kg.dropna(subset=["compound_id"]).copy()
kg["compound_id"] = kg["compound_id"].astype(int)
n_compounds = kg["compound_id"].nunique()

kg["organismo"] = (kg["gender"].fillna("").str.strip() + " " + kg["species"].fillna("").str.strip()).str.strip()

recs = []
for cid, g in kg.groupby("compound_id"):
    smi = g["smiles"].dropna()
    smi = smi.iloc[0] if len(smi) else None
    names = g["compound_name"].dropna()
    orgs = sorted(set(o for o in g["organismo"] if o))
    fams = sorted(set(g["family"].dropna()))
    isos = sorted(set(g["isolation_type"].dropna()))
    recs.append({
        "nubbe_compound_id": cid,
        "nome": names.iloc[0] if len(names) else "",
        "smiles_original": smi,
        "organismos": "; ".join(orgs),
        "n_organismos": len(orgs),
        "familias": "; ".join(fams),
        "tipo_isolamento": "; ".join(isos),
        "dois": "; ".join(sorted(set(g["doi"].dropna().astype(str)))[:5]),
    })
comp = pd.DataFrame(recs)

std = comp["smiles_original"].apply(standardize)
comp["smiles"] = [s[1] for s in std]
n_invalid = int(comp["smiles"].isna().sum())
comp = comp.dropna(subset=["smiles"])

# Agrupa registros diferentes que viram a mesma estrutura após tirar sais
agg = []
for smi, g in comp.groupby("smiles"):
    orgs = sorted(set(o.strip() for s in g["organismos"] for o in s.split(";") if o.strip()))
    isos = sorted(set(o.strip() for s in g["tipo_isolamento"] for o in s.split(";") if o.strip()))
    names = [n for n in g["nome"] if n]
    agg.append({
        "smiles": smi,
        "nubbe_compound_ids": ";".join(map(str, sorted(g["nubbe_compound_id"]))),
        "nome": names[0] if names else "",
        "organismos": "; ".join(orgs),
        "n_organismos": len(orgs),
        "familias": "; ".join(sorted(set(f.strip() for s in g["familias"] for f in s.split(";") if f.strip()))),
        "tipo_isolamento": "; ".join(isos),
        "isolado_de_planta": "Isolated from plant" in isos,
        "dois": "; ".join(sorted(set(x.strip() for s in g["dois"] for x in s.split(";") if x.strip()))[:5]),
    })
clean = pd.DataFrame(agg).sort_values("smiles").reset_index(drop=True)
clean.insert(0, "nubbe_id", [f"NB{i+1:05d}" for i in range(len(clean))])
clean.to_csv(ROOT / "data" / "nubbe_clean.csv", index=False)

# Comparação com LANaPDB v4
lana = pd.read_excel(lana_path, header=1)
lana_nb = lana[lana["Original database"] == "NuBBE"]
lana_smiles = set(s for s in lana_nb["Smiles"].apply(lambda s: standardize(s)[1]) if s)
kg_smiles = set(clean["smiles"])

stats = {
    "fonte_usada": "nubbeKG (dump JSON do NuBBE_DB), https://github.com/chemnet-io/nubbeKG/blob/HEAD/oldJsonData/output.json",
    "portal_original": "https://nubbe.iq.unesp.br/portal/ - conexão TLS falhou a partir desta máquina",
    "linhas_no_json": int(n_rows),
    "compound_id_distintos": int(n_compounds),
    "compostos_sem_smiles_ou_invalidos": n_invalid,
    "estruturas_unicas_apos_padronizacao": int(len(clean)),
    "estruturas_com_organismo_associado": int((clean["n_organismos"] > 0).sum()),
    "estruturas_com_nome": int((clean["nome"] != "").sum()),
    "tipo_isolamento": clean["tipo_isolamento"].replace("", "(sem informação)").value_counts().to_dict(),
    "estruturas_isoladas_de_planta": int(clean["isolado_de_planta"].sum()),
    "lanapdb_v4_registros_NuBBE": int(len(lana_nb)),
    "lanapdb_v4_estruturas_unicas_NuBBE": int(len(lana_smiles)),
    "estruturas_em_comum_nubbeKG_x_lanapdb": int(len(kg_smiles & lana_smiles)),
}
json.dump(stats, open(ROOT / "results" / "nubbe_dataset_stats.json", "w"), indent=2, ensure_ascii=False)
print(json.dumps(stats, indent=2, ensure_ascii=False))
