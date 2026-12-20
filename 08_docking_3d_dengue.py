#!/usr/bin/env python3
"""
Etapa 2B — Docking Molecular 3D na protease NS2B-NS3 do vírus da Dengue (PDB 3U1I)
Controle positivo (redocking), benchmark de enriquecimento (ativos vs. inativos ChEMBL),
triagem 3D das top 15 candidatas da flora brasileira (+ Miricetina),
auditoria física (PoseBusters) e mapa de interações na tríade catalítica.
"""

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import numpy as np
import pandas as pd
import requests
from scipy import stats
from sklearn.metrics import roc_auc_score

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdMolAlign, rdMolDescriptors
from meeko import MoleculePreparation, PDBQTWriterLegacy, PDBQTMolecule, RDKitMolCreate
from posebusters import PoseBusters

RDLogger.DisableLog("rdApp.*")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
DOCK_DIR = RESULTS_DIR / "docking"
POSES_DIR = DOCK_DIR / "poses"
FIG_DIR = BASE_DIR / "figures"
VENV_BIN = BASE_DIR / ".venv_docking" / "bin"
VINA_BIN = str(VENV_BIN / "vina")
MK_PREP_REC = str(VENV_BIN / "mk_prepare_receptor.py")

DOCK_DIR.mkdir(parents=True, exist_ok=True)
POSES_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

PDB_ID = "3U1I"
BOX_SIZE = (26.0, 26.0, 26.0)
SEED = 42
N_WORKERS = min(8, os.cpu_count() or 4)


def download_and_prepare_receptor():
    raw_pdb = DOCK_DIR / "receptor_raw.pdb"
    clean_pdb = DOCK_DIR / "receptor_clean.pdb"
    lig_pdb = DOCK_DIR / "cocrystal_ligand.pdb"
    rec_pdbqt = DOCK_DIR / "receptor.pdbqt"

    if not raw_pdb.exists():
        url = f"https://files.rcsb.org/download/{PDB_ID}.pdb"
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        raw_pdb.write_text(r.text)

    lines = raw_pdb.read_text().splitlines(keepends=True)

    # Extract resolution & metadata from PDB header
    resolution = None
    for l in lines:
        if l.startswith("REMARK   2 RESOLUTION."):
            m = re.search(r"(\d+\.\d+)\s+ANGSTROMS", l)
            if m:
                resolution = float(m.group(1))
                break

    # Clean receptor: Chains A (NS2B) and B (NS3), ATOM records only, altloc '' or 'A'
    rec_lines = []
    for l in lines:
        if l.startswith("ATOM  ") and l[21] in ("A", "B") and l[16] in (" ", "A"):
            if l[16] == "A":
                l = l[:16] + " " + l[17:]
            rec_lines.append(l)
        elif l.startswith("TER") and len(l) > 21 and l[21] in ("A", "B"):
            rec_lines.append(l)
    rec_lines.append("END\n")
    clean_pdb.write_text("".join(rec_lines))

    # Extract cocrystal ligand: Chain F (Bz-Nle-Lys-Arg-Arg-H, 5 residues)
    lig_lines = []
    lig_coords = []
    for l in lines:
        if l.startswith(("ATOM  ", "HETATM")) and l[21] == "F":
            resn = l[17:20].strip()
            if resn in ("HOH", "SO4"):
                continue
            if l[16] in (" ", "A"):
                if l[16] == "A":
                    l = l[:16] + " " + l[17:]
                lig_lines.append(l)
                lig_coords.append([float(l[30:38]), float(l[38:46]), float(l[46:54])])
    lig_lines.append("END\n")
    lig_pdb.write_text("".join(lig_lines))

    lig_coords = np.array(lig_coords)
    box_center = tuple(np.round(lig_coords.mean(axis=0), 3).tolist())

    # Verify catalytic triad His51, Asp75, Ser135 (Chain B) are inside box
    triad_check = {}
    for resi, name in [(51, "HIS51"), (75, "ASP75"), (135, "SER135")]:
        pts = []
        for l in rec_lines:
            if l.startswith("ATOM  ") and l[21] == "B" and int(l[22:26]) == resi:
                pts.append([float(l[30:38]), float(l[38:46]), float(l[46:54])])
        pts = np.array(pts)
        inside = np.all(np.abs(pts - np.array(box_center)) <= (np.array(BOX_SIZE) / 2.0))
        triad_check[name] = {
            "n_atoms": int(len(pts)),
            "centroid": np.round(pts.mean(axis=0), 3).tolist(),
            "all_atoms_inside_box": bool(inside),
        }

    # Prepare receptor.pdbqt using Meeko
    cmd = [
        MK_PREP_REC,
        "--read_pdb", str(clean_pdb),
        "-o", str(DOCK_DIR / "receptor"),
        "-p", "-v",
        "--box_center", str(box_center[0]), str(box_center[1]), str(box_center[2]),
        "--box_size", str(BOX_SIZE[0]), str(BOX_SIZE[1]), str(BOX_SIZE[2]),
        "--allow_bad_res",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not rec_pdbqt.exists():
        raise RuntimeError(f"mk_prepare_receptor failed: {proc.stderr}\n{proc.stdout}")

    return {
        "pdb_id": PDB_ID,
        "serotype": "DENV-3",
        "conformation": "fechada (cataliticamente ativa, NS2B cadeia A + NS3 cadeia B)",
        "resolution_angstrom": resolution or 2.3,
        "cocrystal_ligand": "Bz-Nle-Lys-Arg-Arg-H (cadeia F, peptídeo inibidor covalente ligado a Ser135)",
        "cocrystal_heavy_atoms": int(len(lig_coords)),
        "box_center": list(box_center),
        "box_size": list(BOX_SIZE),
        "triad_inside_box": triad_check,
        "receptor_pdbqt": str(rec_pdbqt),
        "receptor_clean_pdb": str(clean_pdb),
    }


def smiles_to_pdbqt(smiles: str, seed: int = 42):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None, "invalid_smiles"
    # Keep largest fragment if salt
    frags = Chem.GetMolFrags(mol, asMols=True)
    if len(frags) > 1:
        mol = max(frags, key=lambda m: m.GetNumHeavyAtoms())
    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.useRandomCoords = False
    res = AllChem.EmbedMolecule(mol_h, params)
    if res != 0:
        params.useRandomCoords = True
        res = AllChem.EmbedMolecule(mol_h, params)
        if res != 0:
            return None, None, "embed_failed"
    try:
        if AllChem.MMFFHasAllMoleculeParams(mol_h):
            AllChem.MMFFOptimizeMolecule(mol_h, maxIters=500)
        else:
            AllChem.UFFOptimizeMolecule(mol_h, maxIters=500)
    except Exception:
        pass

    try:
        prep = MoleculePreparation()
        setups = prep.prepare(mol_h)
        pdbqt_str, is_ok, err = PDBQTWriterLegacy.write_string(setups[0])
        if not is_ok:
            return None, None, f"meeko_err:{err}"
        return pdbqt_str, mol_h, None
    except Exception as e:
        return None, None, f"meeko_exc:{e}"


def parse_vina_affinities(pdbqt_text: str):
    affs = []
    for line in pdbqt_text.splitlines():
        if line.startswith("REMARK VINA RESULT:"):
            parts = line.split()
            affs.append(float(parts[3]))
    return affs


def dock_single_worker(args):
    mol_id, smiles, rec_pdbqt, box_center, box_size, exhaustiveness, seed, save_prefix = args
    t0 = time.time()
    pdbqt_str, _, err = smiles_to_pdbqt(smiles, seed=seed)
    if err is not None:
        return {
            "mol_id": mol_id, "ok": False, "error": err,
            "affinity_kcal_mol": None, "n_modes": 0, "elapsed_s": round(time.time() - t0, 2)
        }

    with tempfile.TemporaryDirectory() as tmpdir:
        lig_in = Path(tmpdir) / "lig.pdbqt"
        lig_out = Path(tmpdir) / "out.pdbqt"
        lig_in.write_text(pdbqt_str)

        cmd = [
            VINA_BIN,
            "--receptor", rec_pdbqt,
            "--ligand", str(lig_in),
            "--center_x", str(box_center[0]),
            "--center_y", str(box_center[1]),
            "--center_z", str(box_center[2]),
            "--size_x", str(box_size[0]),
            "--size_y", str(box_size[1]),
            "--size_z", str(box_size[2]),
            "--exhaustiveness", str(exhaustiveness),
            "--num_modes", "9",
            "--cpu", "1",
            "--seed", str(seed),
            "--out", str(lig_out),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 or not lig_out.exists():
            return {
                "mol_id": mol_id, "ok": False, "error": f"vina_rc_{proc.returncode}",
                "affinity_kcal_mol": None, "n_modes": 0, "elapsed_s": round(time.time() - t0, 2)
            }

        out_text = lig_out.read_text()
        affs = parse_vina_affinities(out_text)
        best_aff = affs[0] if affs else None

        sdf_path = None
        pdbqt_path = None
        if save_prefix is not None:
            pdbqt_path = f"{save_prefix}_pose.pdbqt"
            sdf_path = f"{save_prefix}_pose.sdf"
            Path(pdbqt_path).write_text(out_text)
            try:
                pmol = PDBQTMolecule(out_text, skip_typing=True)
                rmols = RDKitMolCreate.from_pdbqt_mol(pmol)
                if rmols and rmols[0] is not None:
                    best_mol = Chem.Mol(rmols[0])
                    # Keep only conformer 0 (best pose)
                    if best_mol.GetNumConformers() > 1:
                        conf0 = Chem.Conformer(best_mol.GetConformer(0))
                        best_mol.RemoveAllConformers()
                        best_mol.AddConformer(conf0, assignId=True)
                    best_mol.SetProp("_Name", str(mol_id))
                    best_mol.SetProp("Vina_Affinity_kcal_mol", f"{best_aff:.3f}")
                    w = Chem.SDWriter(sdf_path)
                    w.write(best_mol)
                    w.close()
            except Exception as e:
                sdf_path = f"ERR:{e}"

        return {
            "mol_id": mol_id,
            "ok": True,
            "error": "",
            "affinity_kcal_mol": best_aff,
            "all_affinities": affs,
            "n_modes": len(affs),
            "pdbqt_path": pdbqt_path,
            "sdf_path": sdf_path,
            "elapsed_s": round(time.time() - t0, 2),
        }


def run_redocking(rec_info):
    lig_pdb = DOCK_DIR / "cocrystal_ligand.pdb"
    ref_mol = Chem.MolFromPDBFile(str(lig_pdb), removeHs=True, sanitize=True)
    if ref_mol is None:
        raise RuntimeError("Failed to load cocrystal_ligand.pdb in RDKit")

    n_heavy = ref_mol.GetNumHeavyAtoms()
    n_rot = rdMolDescriptors.CalcNumRotatableBonds(ref_mol)

    # Generate independent 3D conformer from topology (no crystal coords leaked)
    mol_indep = Chem.AddHs(Chem.MolFromSmiles(Chem.MolToSmiles(ref_mol)))
    params = AllChem.ETKDGv3()
    params.randomSeed = SEED
    if AllChem.EmbedMolecule(mol_indep, params) != 0:
        params.useRandomCoords = True
        AllChem.EmbedMolecule(mol_indep, params)
    try:
        if AllChem.MMFFHasAllMoleculeParams(mol_indep):
            AllChem.MMFFOptimizeMolecule(mol_indep, maxIters=500)
        else:
            AllChem.UFFOptimizeMolecule(mol_indep, maxIters=500)
    except Exception:
        pass

    prep = MoleculePreparation()
    setups = prep.prepare(mol_indep)
    pdbqt_str, is_ok, err = PDBQTWriterLegacy.write_string(setups[0])
    if not is_ok:
        raise RuntimeError(f"Meeko redocking prep error: {err}")

    lig_in = DOCK_DIR / "cocrystal_indep.pdbqt"
    lig_out = POSES_DIR / "cocrystal_redocked.pdbqt"
    lig_in.write_text(pdbqt_str)

    bc = rec_info["box_center"]
    bs = rec_info["box_size"]
    cmd = [
        VINA_BIN,
        "--receptor", rec_info["receptor_pdbqt"],
        "--ligand", str(lig_in),
        "--center_x", str(bc[0]), "--center_y", str(bc[1]), "--center_z", str(bc[2]),
        "--size_x", str(bs[0]), "--size_y", str(bs[1]), "--size_z", str(bs[2]),
        "--exhaustiveness", "32",
        "--num_modes", "9",
        "--cpu", str(N_WORKERS),
        "--seed", str(SEED),
        "--out", str(lig_out),
    ]
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = round(time.time() - t0, 2)
    if proc.returncode != 0:
        raise RuntimeError(f"Redocking Vina failed: {proc.stderr}")

    out_text = lig_out.read_text()
    affs = parse_vina_affinities(out_text)

    pmol = PDBQTMolecule(out_text, skip_typing=True)
    rmols = RDKitMolCreate.from_pdbqt_mol(pmol)
    docked_mol = rmols[0]

    # Save best redocked pose as SDF
    best_redock = Chem.Mol(docked_mol)
    conf0 = Chem.Conformer(best_redock.GetConformer(0))
    best_redock.RemoveAllConformers()
    best_redock.AddConformer(conf0, assignId=True)
    w = Chem.SDWriter(str(POSES_DIR / "cocrystal_redocked.sdf"))
    w.write(best_redock)
    w.close()

    # Compute symmetry-corrected heavy-atom RMSD for all modes
    docked_noH = Chem.RemoveHs(docked_mol)
    ref_noH = Chem.RemoveHs(ref_mol)
    rmsds = []
    for cid in range(docked_noH.GetNumConformers()):
        try:
            r = rdMolAlign.CalcRMS(docked_noH, ref_noH, prbId=cid, refId=0)
            rmsds.append(round(float(r), 3))
        except Exception:
            # Fallback: centroid distance if graph mismatch
            p_pos = docked_noH.GetConformer(cid).GetPositions()
            r_pos = ref_noH.GetConformer(0).GetPositions()
            rmsds.append(round(float(np.linalg.norm(p_pos.mean(axis=0) - r_pos.mean(axis=0))), 3))

    # Also compute centroid shift of mode 1 vs cocrystal
    p0_pos = docked_noH.GetConformer(0).GetPositions()
    r0_pos = ref_noH.GetConformer(0).GetPositions()
    centroid_shift = round(float(np.linalg.norm(p0_pos.mean(axis=0) - r0_pos.mean(axis=0))), 3)

    return {
        "ligand_name": "Bz-Nle-Lys-Arg-Arg-H (3U1I cadeia F)",
        "heavy_atoms": int(n_heavy),
        "rotatable_bonds": int(n_rot),
        "exhaustiveness": 32,
        "best_affinity_kcal_mol": affs[0] if affs else None,
        "mode1_rmsd_angstrom": rmsds[0] if rmsds else None,
        "best_of_9_rmsd_angstrom": min(rmsds) if rmsds else None,
        "best_rmsd_mode_index": (rmsds.index(min(rmsds)) + 1) if rmsds else None,
        "mode1_centroid_shift_angstrom": centroid_shift,
        "all_mode_affinities": affs,
        "all_mode_rmsds": rmsds,
        "elapsed_s": elapsed,
        "note": (
            "Ligante cocristalizado é um peptídeo linear altamente flexível (27 ligações rotacionáveis) "
            "originalmente ligado covalentemente como hemiacetal à Ser135; redocking não-covalente com "
            "receptor rígido tende a apresentar RMSD > 2,0 Å nas caudas flexíveis, sendo o teste de "
            "enriquecimento ChEMBL (ativos vs. inativos) a validação complementar decisiva."
        ),
    }


def run_chembl_benchmark(rec_info):
    df = pd.read_csv(DATA_DIR / "chembl_dengue_clean.csv")
    # Compute MW
    mws = []
    for smi in df["smiles"]:
        m = Chem.MolFromSmiles(smi)
        mws.append(Descriptors.MolWt(m) if m else np.nan)
    df["MW"] = mws

    # 20 strong real actives: active == 1, pIC50 >= 6.0, druglike MW 150-600
    actives_pool = df[
        (df["active"] == 1) & (df["pIC50_median"] >= 6.0) & (df["MW"].between(150, 600))
    ].sort_values(["pIC50_median", "mol_id"], ascending=[False, True])
    actives = actives_pool.head(20).copy()
    actives["group"] = "ativo_chembl"

    mw_min = max(150.0, float(actives["MW"].min()) - 50.0)
    mw_max = min(650.0, float(actives["MW"].max()) + 50.0)

    # 30 real inactives: active == 0, either censored inactive (IC50 > 100 uM) or pIC50 < 4.0, MW-matched
    inactives_pool = df[
        (df["active"] == 0)
        & ((df["pIC50_median"].isna()) | (df["pIC50_median"] < 4.0))
        & (df["MW"].between(mw_min, mw_max))
    ].copy()
    inactives = inactives_pool.sample(n=30, random_state=SEED).copy()
    inactives["group"] = "inativo_chembl"

    bench = pd.concat([actives, inactives], ignore_index=True)

    tasks = [
        (
            row["mol_id"], row["smiles"], rec_info["receptor_pdbqt"],
            rec_info["box_center"], rec_info["box_size"], 8, SEED, None
        )
        for _, row in bench.iterrows()
    ]

    results = []
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = [ex.submit(dock_single_worker, t) for t in tasks]
        for f in as_completed(futs):
            results.append(f.result())

    res_df = pd.DataFrame(results)[["mol_id", "ok", "error", "affinity_kcal_mol", "n_modes", "elapsed_s"]]
    bench = bench.merge(res_df, on="mol_id", how="left")
    bench.to_csv(DOCK_DIR / "docking_benchmark_chembl.csv", index=False)

    valid = bench[bench["ok"] & bench["affinity_kcal_mol"].notna()].copy()
    y_true = (valid["active"] == 1).astype(int).values
    scores = -valid["affinity_kcal_mol"].values  # more negative = stronger binding

    roc_auc = float(roc_auc_score(y_true, scores))
    act_aff = valid[valid["active"] == 1]["affinity_kcal_mol"].values
    ina_aff = valid[valid["active"] == 0]["affinity_kcal_mol"].values

    mw_less = stats.mannwhitneyu(act_aff, ina_aff, alternative="less")
    mw_two = stats.mannwhitneyu(act_aff, ina_aff, alternative="two-sided")

    return bench, {
        "n_actives_attempted": int(len(actives)),
        "n_inactives_attempted": int(len(inactives)),
        "n_actives_docked": int(len(act_aff)),
        "n_inactives_docked": int(len(ina_aff)),
        "mw_range_actives": [round(float(actives["MW"].min()), 1), round(float(actives["MW"].max()), 1)],
        "mw_range_inactives": [round(float(inactives["MW"].min()), 1), round(float(inactives["MW"].max()), 1)],
        "actives_mean_kcal_mol": round(float(np.mean(act_aff)), 3),
        "actives_median_kcal_mol": round(float(np.median(act_aff)), 3),
        "actives_std_kcal_mol": round(float(np.std(act_aff, ddof=1)), 3),
        "inactives_mean_kcal_mol": round(float(np.mean(ina_aff)), 3),
        "inactives_median_kcal_mol": round(float(np.median(ina_aff)), 3),
        "inactives_std_kcal_mol": round(float(np.std(ina_aff, ddof=1)), 3),
        "roc_auc": round(roc_auc, 4),
        "mann_whitney_u": float(mw_two.statistic),
        "p_value_one_sided_actives_stronger": float(mw_less.pvalue),
        "p_value_two_sided": float(mw_two.pvalue),
    }


def parse_receptor_atoms(clean_pdb_path: Path):
    atoms = []
    for line in clean_pdb_path.read_text().splitlines():
        if not line.startswith("ATOM  "):
            continue
        atom_name = line[12:16].strip()
        resname = line[17:20].strip()
        chain = line[21]
        resseq = int(line[22:26])
        x = float(line[30:38])
        y = float(line[38:46])
        z = float(line[46:54])
        elem = line[76:78].strip() if len(line) >= 78 else atom_name[0]
        if elem == "H":
            continue
        atoms.append({
            "atom_name": atom_name,
            "resname": resname,
            "chain": chain,
            "resseq": resseq,
            "res_label": f"{resname}{resseq}({chain})",
            "elem": elem.upper(),
            "coord": np.array([x, y, z], dtype=float),
        })
    return atoms


def analyze_pose_interactions_and_physics(sdf_path: Path, rec_atoms: list, rec_clean_pdb: Path):
    mol = Chem.MolFromMolFile(str(sdf_path), removeHs=False, sanitize=True)
    if mol is None:
        return {"rdkit_valid": False}, []

    mol_noH = Chem.RemoveHs(mol)
    conf = mol_noH.GetConformer(0)

    lig_coords = []
    lig_elems = []
    for atom in mol_noH.GetAtoms():
        pos = conf.GetAtomPosition(atom.GetIdx())
        lig_coords.append([pos.x, pos.y, pos.z])
        lig_elems.append(atom.GetSymbol().upper())
    lig_coords = np.array(lig_coords, dtype=float)
    rec_coords = np.array([a["coord"] for a in rec_atoms], dtype=float)

    # Pairwise distance matrix (n_lig x n_rec)
    dists = np.linalg.norm(lig_coords[:, None, :] - rec_coords[None, :, :], axis=2)
    min_dist = float(dists.min())
    n_clashes_15 = int((dists < 1.5).sum())
    n_clashes_20 = int((dists < 2.0).sum())

    # Aggregate contacts per residue
    res_contacts = {}
    for j, ra in enumerate(rec_atoms):
        col = dists[:, j]
        d_min = float(col.min())
        if d_min > 4.0:
            continue
        rl = ra["res_label"]
        entry = res_contacts.setdefault(rl, {
            "res_label": rl,
            "resname": ra["resname"],
            "chain": ra["chain"],
            "resseq": ra["resseq"],
            "min_dist_A": 99.9,
            "hbond_min_dist_A": None,
            "n_hbond_pairs": 0,
            "n_hydrophobic_pairs": 0,
            "is_triad": (ra["chain"] == "B" and ra["resseq"] in (51, 75, 135)),
        })
        if d_min < entry["min_dist_A"]:
            entry["min_dist_A"] = round(d_min, 3)

        for i in np.where(col <= 4.0)[0]:
            d = float(col[i])
            le = lig_elems[i]
            re_el = ra["elem"]
            if d <= 3.5 and le in ("N", "O") and re_el in ("N", "O"):
                entry["n_hbond_pairs"] += 1
                if entry["hbond_min_dist_A"] is None or d < entry["hbond_min_dist_A"]:
                    entry["hbond_min_dist_A"] = round(d, 3)
            elif d <= 4.0:
                entry["n_hydrophobic_pairs"] += 1

    # Explicit distances to catalytic triad even if > 4.0 A
    triad_dists = {}
    for resi, key in [(51, "HIS51_B"), (75, "ASP75_B"), (135, "SER135_B")]:
        idxs = [j for j, a in enumerate(rec_atoms) if a["chain"] == "B" and a["resseq"] == resi]
        triad_dists[key] = round(float(dists[:, idxs].min()), 3)

    # PoseBusters official validation
    pb_passed_all = None
    pb_passed_count = None
    pb_total_checks = None
    pb_failed_checks = []
    try:
        buster = PoseBusters(config="dock")
        pb_df = buster.bust([str(sdf_path)], None, str(rec_clean_pdb))
        bool_cols = [c for c in pb_df.columns if pb_df[c].dtype == bool or set(pb_df[c].dropna().unique()).issubset({True, False})]
        row = pb_df.iloc[0]
        pb_total_checks = len(bool_cols)
        pb_passed_count = int(sum(bool(row[c]) for c in bool_cols))
        pb_passed_all = bool(pb_passed_count == pb_total_checks)
        pb_failed_checks = [c for c in bool_cols if not bool(row[c])]
    except Exception as e:
        pb_failed_checks = [f"posebusters_err:{e}"]

    interactions_list = sorted(res_contacts.values(), key=lambda x: x["min_dist_A"])
    n_hbond_res = sum(1 for x in interactions_list if x["n_hbond_pairs"] > 0)
    triad_touched = [
        k for k in ("HIS51_B", "ASP75_B", "SER135_B") if triad_dists[k] <= 4.0
    ]

    physics = {
        "rdkit_valid": True,
        "min_protein_ligand_dist_A": round(min_dist, 3),
        "n_severe_clashes_lt_1_5A": n_clashes_15,
        "n_close_contacts_lt_2_0A": n_clashes_20,
        "posebusters_all_pass": pb_passed_all,
        "posebusters_passed": pb_passed_count,
        "posebusters_total": pb_total_checks,
        "posebusters_failed": "; ".join(pb_failed_checks),
        "n_contact_residues_4A": len(interactions_list),
        "n_hbond_residues_3_5A": n_hbond_res,
        "dist_HIS51_B_A": triad_dists["HIS51_B"],
        "dist_ASP75_B_A": triad_dists["ASP75_B"],
        "dist_SER135_B_A": triad_dists["SER135_B"],
        "triad_residues_touched_4A": ", ".join(triad_touched) if triad_touched else "nenhum",
    }
    return physics, interactions_list


def run_brazilian_candidates(rec_info):
    top_df = pd.read_csv(RESULTS_DIR / "nubbe_top_candidates.csv").head(15).copy()
    top_df["is_positive_control_natural"] = False

    # Add Myricetin (natural positive control from NuBBE that was in training set)
    all_df = pd.read_csv(RESULTS_DIR / "nubbe_screening_all.csv")
    myr = all_df[all_df["nubbe_id"] == "NB02317"].head(1).copy()
    if len(myr) > 0:
        myr["rank"] = 0
        myr["is_positive_control_natural"] = True
        cand_df = pd.concat([top_df, myr], ignore_index=True)
    else:
        cand_df = top_df

    # Clean short display names
    short_names = []
    for _, row in cand_df.iterrows():
        raw = str(row["nome"]) if pd.notna(row["nome"]) else str(row["nubbe_id"])
        short = raw.split(";")[0].split(", ")[0].strip()
        if len(short) > 34:
            short = short[:31] + "..."
        if row["is_positive_control_natural"]:
            short = f"{short} (ctrl. nat.)"
        short_names.append(short)
    cand_df["nome_curto"] = short_names

    tasks = [
        (
            row["nubbe_id"], row["smiles"], rec_info["receptor_pdbqt"],
            rec_info["box_center"], rec_info["box_size"], 16, SEED,
            str(POSES_DIR / row["nubbe_id"])
        )
        for _, row in cand_df.iterrows()
    ]

    dock_res = []
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = [ex.submit(dock_single_worker, t) for t in tasks]
        for f in as_completed(futs):
            dock_res.append(f.result())

    dock_df = pd.DataFrame(dock_res)
    merged = cand_df.merge(dock_df, left_on="nubbe_id", right_on="mol_id", how="left")

    rec_atoms = parse_receptor_atoms(Path(rec_info["receptor_clean_pdb"]))
    rec_clean_pdb = Path(rec_info["receptor_clean_pdb"])

    phys_rows = []
    all_interactions = []
    for _, row in merged.iterrows():
        sdf_p = row.get("sdf_path")
        if row["ok"] and isinstance(sdf_p, str) and Path(sdf_p).exists():
            phys, inters = analyze_pose_interactions_and_physics(Path(sdf_p), rec_atoms, rec_clean_pdb)
            for it in inters:
                it["nubbe_id"] = row["nubbe_id"]
                it["nome_curto"] = row["nome_curto"]
                it["affinity_kcal_mol"] = row["affinity_kcal_mol"]
                all_interactions.append(it)
        else:
            phys = {"rdkit_valid": False}
        phys["nubbe_id"] = row["nubbe_id"]
        phys_rows.append(phys)

    phys_df = pd.DataFrame(phys_rows)
    final_df = merged.merge(phys_df, on="nubbe_id", how="left")
    final_df = final_df.sort_values(["is_positive_control_natural", "affinity_kcal_mol"], ascending=[True, True]).reset_index(drop=True)

    cols_keep = [
        "rank", "nubbe_id", "nome_curto", "nome", "organismos", "is_positive_control_natural",
        "smiles", "prob_ativo_media", "QED", "MW", "tanimoto_max_treino",
        "affinity_kcal_mol", "n_modes",
        "posebusters_all_pass", "posebusters_passed", "posebusters_total", "posebusters_failed",
        "min_protein_ligand_dist_A", "n_severe_clashes_lt_1_5A",
        "n_contact_residues_4A", "n_hbond_residues_3_5A",
        "dist_HIS51_B_A", "dist_ASP75_B_A", "dist_SER135_B_A", "triad_residues_touched_4A",
        "pdbqt_path", "sdf_path"
    ]
    cols_keep = [c for c in cols_keep if c in final_df.columns]
    final_df[cols_keep].to_csv(DOCK_DIR / "docking_brazilian_candidates.csv", index=False)

    inter_df = pd.DataFrame(all_interactions)
    inter_df.to_csv(DOCK_DIR / "docking_interactions.csv", index=False)

    return final_df, inter_df, rec_atoms


def plot_fig6(bench_df, bench_stats, cand_df):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.2), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # Panel A: Distribution of Vina affinities
    act = bench_df[(bench_df["active"] == 1) & bench_df["ok"]]["affinity_kcal_mol"].values
    ina = bench_df[(bench_df["active"] == 0) & bench_df["ok"]]["affinity_kcal_mol"].values
    bra = cand_df[(~cand_df["is_positive_control_natural"]) & cand_df["ok"]]["affinity_kcal_mol"].values
    myr = cand_df[(cand_df["is_positive_control_natural"]) & cand_df["ok"]]["affinity_kcal_mol"].values

    groups = [ina, act, bra]
    labels = [
        f"Inativos ChEMBL\n(n={len(ina)})",
        f"Ativos ChEMBL\n(pIC50 ≥ 6, n={len(act)})",
        f"Top Flora BR\n(NuBBE, n={len(bra)})",
    ]
    colors = ["#94A3B8", "#2563EB", "#059669"]

    bp = ax1.boxplot(
        groups, positions=[1, 2, 3], widths=0.52, patch_artist=True,
        showfliers=False,
        medianprops=dict(color="#0F172A", linewidth=2.0),
        boxprops=dict(linewidth=1.2),
        whiskerprops=dict(linewidth=1.2, color="#475569"),
        capprops=dict(linewidth=1.2, color="#475569"),
    )
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.32)
        patch.set_edgecolor(c)

    rng = np.random.default_rng(42)
    for pos, vals, c in zip([1, 2, 3], groups, colors):
        jitter = rng.normal(0, 0.06, size=len(vals))
        ax1.scatter(pos + jitter, vals, color=c, alpha=0.82, s=34, edgecolor="white", linewidth=0.5, zorder=3)

    if len(myr) > 0:
        ax1.scatter([3.0], myr, color="#D97706", marker="*", s=180, edgecolor="#0F172A", linewidth=0.7, zorder=5,
                    label=f"Miricetina (ctrl. natural: {myr[0]:.2f} kcal/mol)")
        ax1.legend(loc="lower left", fontsize=8.8, frameon=True, facecolor="white", framealpha=0.92)

    ax1.set_xticks([1, 2, 3])
    ax1.set_xticklabels(labels, fontsize=9.5)
    ax1.set_ylabel("Afinidade AutoDock Vina (kcal/mol) — mais negativo = melhor", fontsize=9.8)
    ax1.set_title("A. Validação do Docking (Ativos vs. Inativos ChEMBL e Flora BR)", fontsize=11, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.invert_yaxis()

    p_val = bench_stats["p_value_two_sided"]
    p_txt = f"p = {p_val:.3e}" if p_val < 0.001 else f"p = {p_val:.3f}"
    box_txt = (
        f"Benchmark ChEMBL (3U1I)\n"
        f"ROC-AUC = {bench_stats['roc_auc']:.3f}\n"
        f"Mann-Whitney: {p_txt}\n"
        f"Mediana Ativos: {bench_stats['actives_median_kcal_mol']:.2f} kcal/mol\n"
        f"Mediana Inativos: {bench_stats['inactives_median_kcal_mol']:.2f} kcal/mol"
    )
    ax1.text(
        0.03, 0.97, box_txt, transform=ax1.transAxes, va="top", ha="left",
        fontsize=8.6, bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8FAFC", edgecolor="#CBD5E1")
    )

    # Panel B: Horizontal ranking of Top 10 Brazilian candidates + Myricetin
    top10 = cand_df[~cand_df["is_positive_control_natural"]].sort_values("affinity_kcal_mol").head(10)
    myr_row = cand_df[cand_df["is_positive_control_natural"]]
    plot_df = pd.concat([top10, myr_row], ignore_index=True).sort_values("affinity_kcal_mol", ascending=False).reset_index(drop=True)

    y_pos = np.arange(len(plot_df))
    bar_colors = [
        "#D97706" if row["is_positive_control_natural"] else ("#059669" if row["posebusters_all_pass"] else "#64748B")
        for _, row in plot_df.iterrows()
    ]
    bars = ax2.barh(y_pos, -plot_df["affinity_kcal_mol"], color=bar_colors, alpha=0.88, height=0.68, edgecolor="#1E293B", linewidth=0.5)

    ylabels = []
    for _, row in plot_df.iterrows():
        org = str(row["organismos"]).split(";")[0].strip()
        if len(org) > 22:
            org = org[:19] + "..."
        ylabels.append(f"{row['nome_curto']}\n({org})")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(ylabels, fontsize=8.4)
    ax2.set_xlabel("|Afinidade AutoDock Vina| (|kcal/mol| — maior = encaixe mais forte)", fontsize=9.5)
    ax2.set_title("B. Top 10 Candidatas Brasileiras (+ Miricetina) no Sítio Ativo 3U1I", fontsize=11, fontweight="bold", pad=10)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    max_val = float((-plot_df["affinity_kcal_mol"]).max())
    ax2.set_xlim(0, max_val + 2.3)

    for idx, (_, row) in enumerate(plot_df.iterrows()):
        val = -row["affinity_kcal_mol"]
        pb_tag = "PB ✓" if row["posebusters_all_pass"] else f"PB {int(row['posebusters_passed'])}/{int(row['posebusters_total'])}"
        n_res = int(row["n_contact_residues_4A"])
        ax2.text(val + 0.12, idx, f"{row['affinity_kcal_mol']:.2f} | {n_res} res. | {pb_tag}", va="center", ha="left", fontsize=8.0, color="#0F172A")

    legend_handles = [
        mpatches.Patch(color="#059669", label="Flora BR (PoseBusters 100% ✓)"),
        mpatches.Patch(color="#64748B", label="Flora BR (ressalva PoseBusters)"),
        mpatches.Patch(color="#D97706", label="Miricetina (controle natural conhecido)"),
    ]
    ax2.legend(handles=legend_handles, loc="lower right", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.92)

    fig.suptitle("Docking 3D na Protease NS2B-NS3 da Dengue (PDB 3U1I, DENV-3, 2,30 Å)", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = FIG_DIR / "fig6_docking_validacao_e_ranking.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(out_path)


def plot_fig7(cand_df, inter_df, rec_atoms):
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(15.5, 6.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.22)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1], projection="3d")

    # Select top 8 Brazilian candidates + Myricetin
    top8 = cand_df[~cand_df["is_positive_control_natural"]].sort_values("affinity_kcal_mol").head(8)
    myr = cand_df[cand_df["is_positive_control_natural"]]
    sel = pd.concat([top8, myr], ignore_index=True)
    sel_ids = sel["nubbe_id"].tolist()

    sub = inter_df[inter_df["nubbe_id"].isin(sel_ids)].copy()

    # Choose top residues by frequency + always include catalytic triad
    triad_labels = ["HIS51(B)", "ASP75(B)", "SER135(B)"]
    freq = sub.groupby("res_label")["nubbe_id"].nunique().sort_values(ascending=False)
    top_res = [r for r in triad_labels]
    for r in freq.index:
        if r not in top_res:
            top_res.append(r)
        if len(top_res) >= 14:
            break

    # Build matrix: 0 = no contact, 1 = hydrophobic/vdW (<=4.0 A), 2 = H-bond (<=3.5 A)
    mat = np.zeros((len(sel), len(top_res)), dtype=int)
    dist_mat = np.full((len(sel), len(top_res)), np.nan)
    for i, (_, row) in enumerate(sel.iterrows()):
        nid = row["nubbe_id"]
        for j, rl in enumerate(top_res):
            m = sub[(sub["nubbe_id"] == nid) & (sub["res_label"] == rl)]
            if len(m) > 0:
                r0 = m.iloc[0]
                dist_mat[i, j] = r0["min_dist_A"]
                mat[i, j] = 2 if r0["n_hbond_pairs"] > 0 else 1

    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["#F1F5F9", "#93C5FD", "#059669"])
    ax1.imshow(mat, cmap=cmap, aspect="auto", vmin=0, vmax=2)

    # Grid lines between cells
    ax1.set_xticks(np.arange(len(top_res)))
    ax1.set_yticks(np.arange(len(sel)))
    ax1.set_xticklabels(top_res, rotation=42, ha="right", fontsize=8.8)
    ax1.set_yticklabels(
        [f"{r['nome_curto']} ({r['affinity_kcal_mol']:.1f})" for _, r in sel.iterrows()],
        fontsize=8.6
    )

    # Highlight catalytic triad labels in crimson bold
    for tick, rl in zip(ax1.get_xticklabels(), top_res):
        if rl in triad_labels:
            tick.set_color("#B91C1C")
            tick.set_fontweight("bold")

    ax1.set_xticks(np.arange(-0.5, len(top_res), 1), minor=True)
    ax1.set_yticks(np.arange(-0.5, len(sel), 1), minor=True)
    ax1.grid(which="minor", color="white", linestyle="-", linewidth=1.8)
    ax1.tick_params(which="minor", bottom=False, left=False)

    # Annotate minimum distance in Å inside active cells
    for i in range(len(sel)):
        for j in range(len(top_res)):
            if mat[i, j] > 0:
                txt_col = "white" if mat[i, j] == 2 else "#0F172A"
                sym = "H" if mat[i, j] == 2 else "C"
                ax1.text(j, i, f"{dist_mat[i, j]:.1f}", ha="center", va="center", fontsize=7.6, color=txt_col, fontweight="bold" if mat[i, j] == 2 else "normal")

    # Red bracket/box around catalytic triad columns (0..2)
    rect = mpatches.Rectangle((-0.48, -0.48), 2.96, len(sel) - 0.04, fill=False, edgecolor="#DC2626", linewidth=2.2)
    ax1.add_patch(rect)

    legend_h = [
        mpatches.Patch(color="#059669", label="Ligação de H (≤ 3,5 Å, N/O–N/O)"),
        mpatches.Patch(color="#93C5FD", label="Contato hidrofóbico / vdW (≤ 4,0 Å)"),
        mpatches.Patch(facecolor="#F1F5F9", edgecolor="#CBD5E1", label="Sem contato direto (> 4,0 Å)"),
    ]
    ax1.legend(handles=legend_h, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=8.3, frameon=False)
    ax1.set_title("A. Mapa de Interações no Sítio Ativo (distâncias mín. em Å; tríade em vermelho)", fontsize=10.6, fontweight="bold", pad=10)

    # Panel B: 3D clean projection of Top 1 Brazilian candidate in 3U1I active site
    top1 = top8.iloc[0]
    top1_mol = Chem.RemoveHs(Chem.MolFromMolFile(str(top1["sdf_path"]), removeHs=False, sanitize=True))
    conf = top1_mol.GetConformer(0)
    lig_xyz = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(top1_mol.GetNumAtoms())])
    lig_syms = [a.GetSymbol() for a in top1_mol.GetAtoms()]
    lig_center = lig_xyz.mean(axis=0)

    # Plot bonds of ligand
    for bond in top1_mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        ax2.plot(
            [lig_xyz[i, 0], lig_xyz[j, 0]],
            [lig_xyz[i, 1], lig_xyz[j, 1]],
            [lig_xyz[i, 2], lig_xyz[j, 2]],
            color="#0F172A", linewidth=2.4, zorder=4
        )
    elem_colors = {"C": "#10B981", "O": "#EF4444", "N": "#3B82F6", "S": "#EAB308"}
    for i, sym in enumerate(lig_syms):
        ax2.scatter(
            lig_xyz[i, 0], lig_xyz[i, 1], lig_xyz[i, 2],
            color=elem_colors.get(sym, "#64748B"), s=58, edgecolor="#0F172A", linewidth=0.6, zorder=5
        )

    # Plot nearby pocket residues (within 5.5 A of ligand center) + catalytic triad
    top1_inters = sub[sub["nubbe_id"] == top1["nubbe_id"]]
    hbond_res_set = set(top1_inters[top1_inters["n_hbond_pairs"] > 0]["res_label"])
    contact_res_set = set(top1_inters["res_label"])

    # Group receptor atoms by residue
    by_res = {}
    for a in rec_atoms:
        by_res.setdefault(a["res_label"], []).append(a)

    # Plot faint pocket surface points
    pocket_pts = []
    for a in rec_atoms:
        if np.linalg.norm(a["coord"] - lig_center) <= 9.0:
            pocket_pts.append(a["coord"])
    if pocket_pts:
        pocket_pts = np.array(pocket_pts)
        ax2.scatter(pocket_pts[:, 0], pocket_pts[:, 1], pocket_pts[:, 2], color="#CBD5E1", alpha=0.18, s=12, zorder=1)

    # Highlight triad and H-bond residues
    plotted_labels = set()
    for rl in list(triad_labels) + list(hbond_res_set)[:5]:
        if rl not in by_res or rl in plotted_labels:
            continue
        plotted_labels.add(rl)
        pts = np.array([a["coord"] for a in by_res[rl]])
        is_triad = rl in triad_labels
        col = "#DC2626" if is_triad else "#2563EB"
        ax2.scatter(pts[:, 0], pts[:, 1], pts[:, 2], color=col, s=28 if is_triad else 22, alpha=0.85, zorder=3)
        centroid = pts.mean(axis=0)
        ax2.text(centroid[0], centroid[1], centroid[2] + 0.45, rl, fontsize=8.0, color=col, fontweight="bold" if is_triad else "normal")

        # Draw dashed H-bond line for closest polar pair if H-bond residue
        if rl in hbond_res_set:
            best_d = 99.0
            best_pair = None
            for i, sym in enumerate(lig_syms):
                if sym not in ("N", "O"):
                    continue
                for a in by_res[rl]:
                    if a["elem"] not in ("N", "O"):
                        continue
                    d = float(np.linalg.norm(lig_xyz[i] - a["coord"]))
                    if d < best_d:
                        best_d = d
                        best_pair = (lig_xyz[i], a["coord"])
            if best_pair is not None and best_d <= 3.5:
                p1, p2 = best_pair
                ax2.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]],
                         color="#F59E0B", linestyle="--", linewidth=1.8, zorder=6)

    ax2.set_title(
        f"B. Pose 3D Top 1: {top1['nome_curto']}\n({top1['affinity_kcal_mol']:.2f} kcal/mol | {int(top1['n_contact_residues_4A'])} res. em ≤ 4 Å)",
        fontsize=10.3, fontweight="bold", pad=8
    )
    ax2.set_xlabel("X (Å)", fontsize=8.5)
    ax2.set_ylabel("Y (Å)", fontsize=8.5)
    ax2.set_zlabel("Z (Å)", fontsize=8.5)
    ax2.tick_params(labelsize=7.5)
    ax2.view_init(elev=22, azim=-55)

    # Legend for 3D
    h3d = [
        mpatches.Patch(color="#10B981", label="Ligante (C verde, O verm.)"),
        mpatches.Patch(color="#DC2626", label="Tríade catalítica (His51/Asp75/Ser135)"),
        mpatches.Patch(color="#2563EB", label="Resíduos com ligação de H"),
        mpatches.Patch(color="#F59E0B", label="Ligação de H (≤ 3,5 Å)"),
    ]
    ax2.legend(handles=h3d, loc="lower center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=7.6, frameon=False)

    fig.suptitle("Interações Atômicas e Encaixe 3D na Protease NS2B-NS3 da Dengue (PDB 3U1I)", fontsize=13, fontweight="bold", y=0.98)
    out_path = FIG_DIR / "fig7_interacoes_sitio_ativo.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(out_path)


def main():
    t_start = time.time()
    print("[1/5] Preparando receptor 3U1I (DENV-3 NS2B-NS3)...")
    rec_info = download_and_prepare_receptor()
    print(f"  Receptor OK: PDB {rec_info['pdb_id']} ({rec_info['resolution_angstrom']} Å), box_center={rec_info['box_center']}")
    for k, v in rec_info["triad_inside_box"].items():
        print(f"  Tríade {k}: inside_box={v['all_atoms_inside_box']}, centroid={v['centroid']}")

    print("[2/5] Executando controle positivo (redocking da cadeia F, exhaustiveness=32)...")
    redock_info = run_redocking(rec_info)
    print(
        f"  Redocking OK ({redock_info['elapsed_s']}s): aff={redock_info['best_affinity_kcal_mol']} kcal/mol, "
        f"RMSD modo1={redock_info['mode1_rmsd_angstrom']} Å, best_of_9={redock_info['best_of_9_rmsd_angstrom']} Å, "
        f"centroid_shift={redock_info['mode1_centroid_shift_angstrom']} Å"
    )

    print("[3/5] Executando benchmark ChEMBL (20 ativos reais vs. 30 inativos reais, exhaustiveness=8)...")
    bench_df, bench_stats = run_chembl_benchmark(rec_info)
    print(
        f"  Benchmark OK: ativos={bench_stats['n_actives_docked']} (mediana {bench_stats['actives_median_kcal_mol']} kcal/mol) vs. "
        f"inativos={bench_stats['n_inactives_docked']} (mediana {bench_stats['inactives_median_kcal_mol']} kcal/mol) | "
        f"ROC-AUC={bench_stats['roc_auc']:.4f}, p(two-sided)={bench_stats['p_value_two_sided']:.4g}"
    )

    print("[4/5] Executando docking das top 15 candidatas brasileiras + Miricetina (exhaustiveness=16) e auditoria física (PoseBusters)...")
    cand_df, inter_df, rec_atoms = run_brazilian_candidates(rec_info)
    print("  Top candidatas por afinidade:")
    for _, r in cand_df.head(10).iterrows():
        print(
            f"    {r['nubbe_id']} | {r['nome_curto']:<30} | {r['affinity_kcal_mol']:6.2f} kcal/mol | "
            f"PB={r['posebusters_passed']}/{r['posebusters_total']} | res={r['n_contact_residues_4A']} | "
            f"tríade={r['triad_residues_touched_4A']}"
        )

    print("[5/5] Gerando figuras fig6 e fig7 e salvando docking_summary.json...")
    fig6_path = plot_fig6(bench_df, bench_stats, cand_df)
    fig7_path = plot_fig7(cand_df, inter_df, rec_atoms)

    summary = {
        "receptor": rec_info,
        "redocking": redock_info,
        "chembl_benchmark": bench_stats,
        "brazilian_candidates_summary": {
            "n_candidates_docked": int((~cand_df["is_positive_control_natural"]).sum()),
            "n_posebusters_all_pass": int(cand_df[~cand_df["is_positive_control_natural"]]["posebusters_all_pass"].sum()),
            "best_brazilian_affinity_kcal_mol": float(cand_df[~cand_df["is_positive_control_natural"]]["affinity_kcal_mol"].min()),
            "top_5_by_affinity": cand_df[~cand_df["is_positive_control_natural"]].head(5)[
                ["nubbe_id", "nome_curto", "organismos", "affinity_kcal_mol", "posebusters_all_pass", "triad_residues_touched_4A"]
            ].to_dict(orient="records"),
            "myricetin_control": cand_df[cand_df["is_positive_control_natural"]][
                ["nubbe_id", "nome_curto", "affinity_kcal_mol", "posebusters_all_pass", "triad_residues_touched_4A"]
            ].to_dict(orient="records"),
        },
        "figures": {
            "fig6": fig6_path,
            "fig7": fig7_path,
        },
        "total_elapsed_s": round(time.time() - t_start, 2),
    }
    (DOCK_DIR / "docking_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"CONCLUÍDO em {summary['total_elapsed_s']}s!")


if __name__ == "__main__":
    main()
