"""
Helper da Etapa 3 (roda com .venv_docking/bin/python, chamado pelo script 10).

Docking com AutoDock Vina (exhaustiveness=16, seed 42, mesma caixa do script 08) dos 3 parentais e dos
top 10 análogos; auditoria física com PoseBusters (config="dock") e contatos com a tríade catalítica
HIS51, ASP75 e SER135 da cadeia B (mesmas funções do script 08).

Os 3 parentais são re-docados com o mesmo protocolo para servir de referência direta; a afinidade
original do script 08 fica registrada para conferência.

Saídas: results/analogs/docking_analogos_raw.csv, results/analogs/analogos_interacoes.csv, poses/*.sdf|pdbqt
"""
import importlib.util
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("dock08", ROOT / "08_docking_3d_dengue.py")
dock08 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dock08)

OUT = ROOT / "results" / "analogs"
POSES = OUT / "poses"
POSES.mkdir(parents=True, exist_ok=True)

rec_pdbqt = str(ROOT / "results" / "docking" / "receptor.pdbqt")
rec_clean = ROOT / "results" / "docking" / "receptor_clean.pdb"
box = (ROOT / "results" / "docking" / "receptor.box.txt").read_text().split()
bv = {box[i]: float(box[i + 2]) for i in range(0, len(box), 3)}
center = (bv["center_x"], bv["center_y"], bv["center_z"])
size = (bv["size_x"], bv["size_y"], bv["size_z"])
EXHAUSTIVENESS = 16
SEED = 42

df = pd.read_csv(OUT / "analogs_all_scored.csv")
sel = df[(df["tipo_molecula"] == "parental") | (df["top10"] == True)].copy()
print(f"[helper] moléculas a docar: {len(sel)} | caixa centro={center} tamanho={size}", flush=True)

tasks = [(r["id"], r["smiles"], rec_pdbqt, center, size, EXHAUSTIVENESS, SEED, str(POSES / r["id"]))
         for _, r in sel.iterrows()]
t0 = time.time()
res = []
# Threads: cada tarefa chama o binário do Vina (--cpu 1) em subprocesso, então não há pickle de função.
with ThreadPoolExecutor(max_workers=dock08.N_WORKERS) as ex:
    futs = [ex.submit(dock08.dock_single_worker, t) for t in tasks]
    for f in as_completed(futs):
        r = f.result()
        res.append(r)
        print(f"  {r['mol_id']}: ok={r['ok']} afinidade={r['affinity_kcal_mol']} ({r['elapsed_s']}s)", flush=True)
res = pd.DataFrame(res).rename(columns={"mol_id": "id"})

rec_atoms = dock08.parse_receptor_atoms(rec_clean)
phys_rows = []
inter_rows = []
for _, r in res.iterrows():
    sdf = r.get("sdf_path")
    if r["ok"] and isinstance(sdf, str) and Path(sdf).exists():
        phys, inters = dock08.analyze_pose_interactions_and_physics(Path(sdf), rec_atoms, rec_clean)
        for it in inters:
            it["id"] = r["id"]
            inter_rows.append(it)
    else:
        phys = {"rdkit_valid": False}
    phys["id"] = r["id"]
    phys_rows.append(phys)
    print(f"  física {r['id']}: PB={phys.get('posebusters_passed')}/{phys.get('posebusters_total')} "
          f"tríade={phys.get('triad_residues_touched_4A')}", flush=True)

out = res.merge(pd.DataFrame(phys_rows), on="id", how="left")
out["exhaustiveness"] = EXHAUSTIVENESS
out["seed"] = SEED
out.to_csv(OUT / "docking_analogos_raw.csv", index=False)
pd.DataFrame(inter_rows).to_csv(OUT / "analogos_interacoes.csv", index=False)
print(f"[helper] concluído em {time.time()-t0:.0f}s")
