#!/usr/bin/env python3
"""
Etapa 4A — Sítio Alostérico da Protease NS2B-NS3 da Dengue (PDB 6MO0, DENV-2)
+ Triagem 3D em massa de moléculas brasileiras NÃO-FLAVONOIDES do NuBBE_DB
+ Controle positivo (Redocking do inibidor alostérico JVJ)
+ Benchmark contra 20 decoys/inativos do ChEMBL pareados em MW
+ Auditoria física (PoseBusters 0.6.5) e mapa de interações no bolso alostérico.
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
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import requests
from scipy import stats

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, Draw, rdMolAlign, rdMolDescriptors
from meeko import MoleculePreparation, PDBQTWriterLegacy, PDBQTMolecule, RDKitMolCreate
from posebusters import PoseBusters

RDLogger.DisableLog("rdApp.*")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
ALLO_DIR = RESULTS_DIR / "allosteric"
POSES_DIR = ALLO_DIR / "poses"
FIG_DIR = BASE_DIR / "figures"
VENV_BIN = BASE_DIR / ".venv_docking" / "bin"
VINA_BIN = str(VENV_BIN / "vina")
MK_PREP_REC = str(VENV_BIN / "mk_prepare_receptor.py")

ALLO_DIR.mkdir(parents=True, exist_ok=True)
POSES_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

PDB_ID = "6MO0"
LIG_RESN = "JVJ"
LIG_SMILES = "NCc1ccc(-c2ncc(OCC3CCNCC3)nc2-c2ccc(-c3ccoc3)cc2)cc1"
CHAIN_ID = "A"
BOX_SIZE = (24.0, 24.0, 24.0)
SEED = 42
N_WORKERS = min(8, os.cpu_count() or 4)

EXCL_SMARTS = {
    "flavone_chromone": "O=c1ccoc2ccccc12",
    "flavanone_chromanone": "O=C1CCOc2ccccc12",
    "chromane_flavan": "c1ccc2c(c1)CC(O)O2",
    "flavonoid_2phenyl_benzopyran": "c1ccc(-c2cc(=O)c3ccccc3o2)cc1",
    "flavanone_2phenyl": "c1ccc(C2CC(=O)c3ccccc3O2)cc1",
    "flavan_2phenyl": "c1ccc(C2CCc3ccccc3O2)cc1",
    "isoflavone_3phenyl": "c1ccc(-c2coc3ccccc3c2=O)cc1",
    "isoflavan_3phenyl": "c1ccc(C2COc3ccccc3C2)cc1",
    "chalcone_trans": "c1ccc(/C=C/C(=O)c2ccccc2)cc1",
    "chalcone_any": "c1ccccc1C=CC(=O)c1ccccc1",
    "dihydrochalcone": "c1ccccc1CCC(=O)c1ccccc1",
    "aurone": r"O=C1/C(=Cc2ccccc2)Oc2ccccc12",
    "catechol": "c1ccc(O)c(O)c1",
    "pyrogallol": "c1cc(O)c(O)c(O)c1",
}


def download_and_prepare_receptor():
    raw_pdb = ALLO_DIR / f"{PDB_ID}_raw.pdb"
    clean_pdb = ALLO_DIR / "receptor_allosteric_clean.pdb"
    lig_pdb = ALLO_DIR / "cocrystal_JVJ.pdb"
    lig_sdf = ALLO_DIR / "cocrystal_JVJ.sdf"
    rec_pdbqt = ALLO_DIR / "receptor_allosteric.pdbqt"

    if not raw_pdb.exists():
        r = requests.get(f"https://files.rcsb.org/download/{PDB_ID}.pdb", timeout=60)
        r.raise_for_status()
        raw_pdb.write_text(r.text)

    lines = raw_pdb.read_text().splitlines(keepends=True)

    resolution = None
    for l in lines:
        if l.startswith("REMARK   2 RESOLUTION."):
            m = re.search(r"(d+.d+)s+ANGSTROMS", l)
            if m:
                resolution = float(m.group(1))
                break

    # Extract Chain A protein ATOM records only (altloc ' ' or 'A')
    rec_lines = []
    for l in lines:
        if l.startswith("ATOM  ") and l[21] == CHAIN_ID and l[16] in (" ", "A"):
            if l[16] == "A":
                l = l[:16] + " " + l[17:]
            rec_lines.append(l)
        elif l.startswith("TER") and len(l) > 21 and l[21] == CHAIN_ID:
            rec_lines.append(l)
    rec_lines.append("END\n")
    clean_pdb.write_text("".join(rec_lines))

    # Extract cocrystal ligand JVJ in Chain A
    lig_lines = []
    lig_coords = []
    for l in lines:
        if l.startswith("HETATM") and l[21] == CHAIN_ID and l[17:20].strip() == LIG_RESN:
            if l[16] in (" ", "A"):
                if l[16] == "A":
                    l = l[:16] + " " + l[17:]
                lig_lines.append(l)
                lig_coords.append([float(l[30:38]), float(l[38:46]), float(l[46:54])])
    lig_lines.append("END\n")
    lig_pdb.write_text("".join(lig_lines))

    # Build clean crystal SDF with exact bond orders from JVJ template
    ref_raw = Chem.MolFromPDBFile(str(lig_pdb), removeHs=True, sanitize=False)
    tmpl = Chem.MolFromSmiles(LIG_SMILES)
    ref_mol = AllChem.AssignBondOrdersFromTemplate(tmpl, ref_raw)
    Chem.SanitizeMol(ref_mol)
    ref_mol.SetProp("_Name", "JVJ_cocrystal")
    w = Chem.SDWriter(str(lig_sdf))
    w.write(ref_mol)
    w.close()

    lig_coords = np.array(lig_coords)
    box_center = tuple(np.round(lig_coords.mean(axis=0), 3).tolist())

    # Identify allosteric pocket residues within 5.0 A of JVJ
    pocket_res = {}
    for l in rec_lines:
        if l.startswith("ATOM  "):
            pt = np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])])
            d = float(np.linalg.norm(lig_coords - pt, axis=1).min())
            if d <= 5.0:
                resn = l[17:20].strip()
                resi = int(l[22:26])
                key = f"{resn}{resi}"
                pocket_res[key] = min(pocket_res.get(key, 99.0), round(d, 2))

    # Prepare receptor PDBQT via Meeko
    cmd = [
        MK_PREP_REC,
        "--read_pdb", str(clean_pdb),
        "-o", str(ALLO_DIR / "receptor_allosteric"),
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
        "pdb_candidates_inspected": {
            "6MO0": {"resolution_angstrom": 2.70, "ligand": "JVJ", "selected": True, "reason": "melhor resolução (2,70 Å) e ligante alostérico não-peptídico bem resolvido"},
            "6MO1": {"resolution_angstrom": 3.00, "ligand": "I16", "selected": False},
            "6MO2": {"resolution_angstrom": 2.80, "ligand": "JVM", "selected": False},
        },
        "serotype": "DENV-2",
        "chain": CHAIN_ID,
        "resolution_angstrom": resolution or 2.70,
        "cocrystal_ligand": LIG_RESN,
        "cocrystal_ligand_name": "1-(4-{3-[4-(furan-3-yl)phenyl]-5-[(piperidin-4-yl)methoxy]pyrazin-2-yl}phenyl)methanamine",
        "cocrystal_smiles": LIG_SMILES,
        "cocrystal_heavy_atoms": int(ref_mol.GetNumHeavyAtoms()),
        "cocrystal_rotatable_bonds": int(rdMolDescriptors.CalcNumRotatableBonds(ref_mol)),
        "box_center": list(box_center),
        "box_size": list(BOX_SIZE),
        "allosteric_pocket_residues_5A": dict(sorted(pocket_res.items(), key=lambda x: x[1])),
        "receptor_pdbqt": str(rec_pdbqt),
        "receptor_clean_pdb": str(clean_pdb),
        "cocrystal_sdf": str(lig_sdf),
    }


def smiles_to_pdbqt(smiles: str, seed: int = 42):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None, "invalid_smiles"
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


def pdbqt_to_rdkit_mols(pdbqt_text: str):
    pmol = PDBQTMolecule(pdbqt_text, skip_typing=True)
    rmols = RDKitMolCreate.from_pdbqt_mol(pmol)
    if not rmols or rmols[0] is None:
        return []
    m = rmols[0]
    out = []
    for cid in range(m.GetNumConformers()):
        m_copy = Chem.Mol(m)
        conf = Chem.Conformer(m.GetConformer(cid))
        m_copy.RemoveAllConformers()
        m_copy.AddConformer(conf, assignId=True)
        out.append(m_copy)
    return out


def run_redocking(rec_info):
    ref_mol = Chem.SDMolSupplier(rec_info["cocrystal_sdf"], removeHs=True)[0]
    pdbqt_str, _, err = smiles_to_pdbqt(LIG_SMILES, seed=SEED)
    if err is not None:
        raise RuntimeError(f"JVJ prep failed: {err}")

    lig_in = ALLO_DIR / "JVJ_indep.pdbqt"
    lig_out = POSES_DIR / "JVJ_redocked_pose.pdbqt"
    sdf_out = POSES_DIR / "JVJ_redocked_pose.sdf"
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
    if proc.returncode != 0 or not lig_out.exists():
        raise RuntimeError(f"Redocking failed: {proc.stderr}")

    out_text = lig_out.read_text()
    affs = parse_vina_affinities(out_text)
    poses = pdbqt_to_rdkit_mols(out_text)

    # Save top mode pose SDF
    top_pose = Chem.Mol(poses[0])
    top_pose.SetProp("_Name", "JVJ_redocked_mode1")
    top_pose.SetProp("Vina_Affinity_kcal_mol", f"{affs[0]:.3f}")
    w = Chem.SDWriter(str(sdf_out))
    w.write(top_pose)
    w.close()

    # Compute symmetry-corrected in-place heavy-atom RMSD vs crystal JVJ for all modes
    rmsds = []
    for idx, p in enumerate(poses):
        p_noh = Chem.RemoveHs(p)
        try:
            rmsd = float(rdMolAlign.CalcRMS(p_noh, ref_mol))
        except Exception:
            # Fallback if substructure ordering differs
            match = p_noh.GetSubstructMatch(ref_mol)
            if len(match) == ref_mol.GetNumHeavyAtoms():
                c_p = p_noh.GetConformer()
                c_r = ref_mol.GetConformer()
                diffs = [
                    np.linalg.norm(
                        np.array([c_p.GetAtomPosition(match[i]).x, c_p.GetAtomPosition(match[i]).y, c_p.GetAtomPosition(match[i]).z])
                        - np.array([c_r.GetAtomPosition(i).x, c_r.GetAtomPosition(i).y, c_r.GetAtomPosition(i).z])
                    )
                    for i in range(ref_mol.GetNumHeavyAtoms())
                ]
                rmsd = float(np.sqrt(np.mean(np.square(diffs))))
            else:
                rmsd = None
        rmsds.append(round(rmsd, 3) if rmsd is not None else None)

    valid_rmsds = [r for r in rmsds if r is not None]
    best_rmsd = min(valid_rmsds) if valid_rmsds else None
    best_rmsd_mode = (rmsds.index(best_rmsd) + 1) if best_rmsd is not None else None

    # PoseBusters on redocked mode 1
    buster = PoseBusters(config="dock")
    pb_df = buster.bust([str(sdf_out)], None, rec_info["receptor_clean_pdb"], full_report=False)
    bool_cols = list(pb_df.columns)
    n_pass = int(pb_df[bool_cols].iloc[0].sum())
    n_tot = int(len(bool_cols))

    return {
        "exhaustiveness": 32,
        "elapsed_s": round(time.time() - t0, 2),
        "mode1_affinity_kcal_mol": affs[0],
        "mode1_rmsd_angstrom": rmsds[0],
        "best_rmsd_angstrom": best_rmsd,
        "best_rmsd_mode": best_rmsd_mode,
        "best_rmsd_mode_affinity_kcal_mol": affs[best_rmsd_mode - 1] if best_rmsd_mode else None,
        "all_modes_affinity": affs,
        "all_modes_rmsd": rmsds,
        "posebusters_pass": n_pass,
        "posebusters_total": n_tot,
        "posebusters_all_passed": n_pass == n_tot,
        "sdf_path": str(sdf_out),
        "pdbqt_path": str(lig_out),
    }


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
                poses = pdbqt_to_rdkit_mols(out_text)
                if poses:
                    best_mol = Chem.Mol(poses[0])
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
            "n_modes": len(affs),
            "pdbqt_path": pdbqt_path,
            "sdf_path": sdf_path,
            "elapsed_s": round(time.time() - t0, 2),
        }


def analyze_interactions(sdf_path: str, rec_pdb: str, pocket_residues: list):
    mol = Chem.SDMolSupplier(sdf_path, removeHs=True)[0]
    if mol is None:
        return {"n_hbonds": 0, "n_contacts_4A": 0, "hbond_residues": "", "contact_residues": ""}

    conf = mol.GetConformer()
    lig_atoms = []
    for a in mol.GetAtoms():
        p = conf.GetAtomPosition(a.GetIdx())
        lig_atoms.append((a.GetSymbol(), np.array([p.x, p.y, p.z])))

    rec_atoms = []
    for l in Path(rec_pdb).read_text().splitlines():
        if l.startswith("ATOM  "):
            resn = l[17:20].strip()
            resi = int(l[22:26])
            elem = l[76:78].strip() or l[12:16].strip()[0]
            pt = np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])])
            rec_atoms.append((f"{resn}{resi}", elem, pt))

    hbond_res = {}
    contact_res = {}
    for res_key, r_elem, r_pt in rec_atoms:
        for l_elem, l_pt in lig_atoms:
            d = float(np.linalg.norm(r_pt - l_pt))
            if d <= 4.0:
                contact_res[res_key] = min(contact_res.get(res_key, 99.0), round(d, 2))
            if d <= 3.5 and r_elem in ("N", "O") and l_elem in ("N", "O"):
                hbond_res[res_key] = min(hbond_res.get(res_key, 99.0), round(d, 2))

    pocket_set = set(pocket_residues)
    pocket_hits = sorted([r for r in contact_res if r in pocket_set])
    return {
        "n_hbonds": len(hbond_res),
        "hbond_residues": "; ".join(f"{k}({v}Å)" for k, v in sorted(hbond_res.items(), key=lambda x: x[1])),
        "n_contacts_4A": len(contact_res),
        "contact_residues": "; ".join(f"{k}({v}Å)" for k, v in sorted(contact_res.items(), key=lambda x: x[1])[:8]),
        "n_pocket_residues_hit": len(pocket_hits),
        "pocket_residues_hit": "; ".join(pocket_hits),
    }


def make_figure9(df_all, df_top15, df_decoys, redock_info, filter_stats):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig = plt.figure(figsize=(16, 11.5), dpi=220)
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.05, 1.0], width_ratios=[1.05, 1.15], hspace=0.34, wspace=0.26)

    # Panel A: Affinity distribution of 288 non-flavonoids vs 20 decoys + JVJ redocking
    ax_a = fig.add_subplot(gs[0, 0])
    aff_nf = df_all["affinity_exh8"].dropna().values
    aff_dec = df_decoys["affinity_kcal_mol"].dropna().values
    jvj_aff = redock_info["mode1_affinity_kcal_mol"]
    jvj_rmsd = redock_info["mode1_rmsd_angstrom"]
    best_rmsd = redock_info["best_rmsd_angstrom"]

    bins = np.linspace(min(aff_nf.min(), aff_dec.min(), jvj_aff) - 0.3, max(aff_nf.max(), aff_dec.max()) + 0.3, 24)
    ax_a.hist(aff_nf, bins=bins, color="#1f77b4", alpha=0.65, label=f"Não-flavonoides NuBBE (n={len(aff_nf)}, med={np.median(aff_nf):.2f})", edgecolor="white")
    ax_a.hist(aff_dec, bins=bins, color="#9e9e9e", alpha=0.75, label=f"Inativos ChEMBL pareados MW (n={len(aff_dec)}, med={np.median(aff_dec):.2f})", edgecolor="white")
    ax_a.axvline(jvj_aff, color="#d62728", linestyle="--", linewidth=2.2, label=f"Controle JVJ redocked: {jvj_aff:.2f} kcal/mol")

    top1_aff = df_top15["affinity_exh16"].iloc[0]
    ax_a.axvline(top1_aff, color="#2ca02c", linestyle="-.", linewidth=2.0, label=f"Top 1 flora brasileira: {top1_aff:.2f} kcal/mol")

    rmsd_txt = f"Redocking JVJ (PDB 6MO0, 2,70 Å)\nModo 1 RMSD = {jvj_rmsd:.2f} Å | Melhor = {best_rmsd:.2f} Å\nPoseBusters: {redock_info['posebusters_pass']}/{redock_info['posebusters_total']}"
    ax_a.text(
        0.03, 0.96, rmsd_txt, transform=ax_a.transAxes, va="top", ha="left", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#fff8e1", edgecolor="#f57c00", alpha=0.95)
    )
    ax_a.set_xlabel("Afinidade AutoDock Vina (kcal/mol — mais negativo = mais forte)", fontsize=10, fontweight="bold")
    ax_a.set_ylabel("Número de moléculas", fontsize=10, fontweight="bold")
    ax_a.set_title("A. Triagem 3D no Bolso Alostérico (NS2B-NS3 DENV-2)", fontsize=11.5, fontweight="bold", pad=10)
    ax_a.legend(loc="lower left", fontsize=8, frameon=True, facecolor="white", framealpha=0.92)

    # Panel B: Top 10 Brazilian non-flavonoids (exhaustiveness=16)
    ax_b = fig.add_subplot(gs[0, 1])
    top10 = df_top15.head(10).iloc[::-1].copy()
    labels = []
    for _, r in top10.iterrows():
        nm = str(r["nome"])
        if len(nm) > 28:
            nm = nm[:26] + "…"
        labels.append(f"{nm}\n({r['nubbe_id']})")
    y_pos = np.arange(len(top10))
    colors = ["#1b5e20" if r["posebusters_all_passed"] else "#c62828" for _, r in top10.iterrows()]
    bars = ax_b.barh(y_pos, top10["affinity_exh16"], color=colors, alpha=0.88, height=0.68)
    ax_b.axvline(jvj_aff, color="#d62728", linestyle="--", linewidth=1.8, label=f"JVJ ({jvj_aff:.2f})")
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(labels, fontsize=8.2)
    ax_b.set_xlabel("Afinidade Vina (kcal/mol, exhaustiveness=16)", fontsize=10, fontweight="bold")
    ax_b.set_title("B. Top 10 Não-Flavonoides da Flora Brasileira (ADMET Limpo)", fontsize=11.5, fontweight="bold", pad=10)
    ax_b.invert_xaxis()
    xmin, xmax = ax_b.get_xlim()
    ax_b.set_xlim(xmin, min(top10["affinity_exh16"].min(), jvj_aff) - 1.55)
    for bar, (_, r) in zip(bars, top10.iterrows()):
        val = r["affinity_exh16"]
        pb_str = f"PB {int(r['posebusters_pass'])}/{int(r['posebusters_total'])}"
        ax_b.text(
            val - 0.08, bar.get_y() + bar.get_height() / 2,
            f"{val:.2f} | QED {r['QED']:.2f} | {pb_str}",
            va="center", ha="left", fontsize=7.6, color="#111111", fontweight="bold"
        )
    ax_b.legend(loc="lower right", fontsize=8.5)

    # Panel C (bottom spanning 2 cols): Top 4 non-flavonoids 2D structures + plant & metrics
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs[1, :], wspace=0.14)
    top4 = df_top15[df_top15["posebusters_all_passed"]].head(4)
    for idx, (_, r) in enumerate(top4.iterrows()):
        ax_m = fig.add_subplot(gs_bot[0, idx])
        mol = Chem.MolFromSmiles(r["smiles"])
        img = Draw.MolToImage(mol, size=(420, 320))
        ax_m.imshow(img)
        ax_m.axis("off")
        nm = str(r["nome"])
        if len(nm) > 26:
            nm = nm[:24] + "…"
        org = str(r["organismos"]).split(";")[0].strip()
        if len(org) > 30:
            org = org[:28] + "…"
        title_str = f"#{idx+1} {nm}\n({r['nubbe_id']})"
        ax_m.set_title(title_str, fontsize=9.2, fontweight="bold", pad=4, color="#0d3b66")
        info = (
            f"Planta: {org}\n"
            f"Vina: {r['affinity_exh16']:.2f} kcal/mol | PB {int(r['posebusters_pass'])}/{int(r['posebusters_total'])}\n"
            f"MW {r['MW']:.0f} | QED {r['QED']:.2f} | AMES {r['AMES_prob']:.2f} | hERG {r['hERG_prob']:.2f}\n"
            f"Contatos bolso: {int(r['n_pocket_residues_hit'])} res. | H-bonds: {int(r['n_hbonds'])}"
        )
        ax_m.text(
            0.5, -0.04, info, transform=ax_m.transAxes, ha="center", va="top", fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f4f6f8", edgecolor="#cfd8dc")
        )

    fig.suptitle(
        f"Sítio Alostérico da Protease da Dengue (PDB 6MO0) — Triagem 3D de {filter_stats['n_eligible_docked']} Não-Flavonoides da Flora Brasileira",
        fontsize=13.5, fontweight="bold", y=0.98
    )
    fig.text(
        0.5, 0.01,
        f"Funil NuBBE_DB: 1.740 moléculas de plantas → −{filter_stats['n_excluded_flav_cat']} flavonoides/chalconas/catecóis (SMARTS) → {filter_stats['n_non_flavonoids']} não-flavonoides → {filter_stats['n_eligible_docked']} limpas (0 PAINS, Lip≤1, QED≥0,50, AMES<0,5, hERG<0,5, MW 200–550)",
        ha="center", fontsize=8.8, style="italic", color="#444444"
    )

    out_path = FIG_DIR / "fig9_sitio_alosterico_nao_flavonoides.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(out_path)


def main():
    t_start = time.time()
    print("=== [1/6] Preparando receptor alostérico PDB 6MO0 (DENV-2 NS2B-NS3) ===")
    rec_info = download_and_prepare_receptor()
    print(f"Receptor pronto: {rec_info['pdb_id']} ({rec_info['resolution_angstrom']} Å), centro={rec_info['box_center']}")
    print(f"Resíduos do bolso alostérico (<=5 Å de JVJ): {len(rec_info['allosteric_pocket_residues_5A'])}")

    print("\n=== [2/6] Controle positivo: Redocking de JVJ (exhaustiveness=32) ===")
    redock_info = run_redocking(rec_info)
    print(f"JVJ Redocked: aff={redock_info['mode1_affinity_kcal_mol']:.2f} kcal/mol | Modo 1 RMSD={redock_info['mode1_rmsd_angstrom']} Å | Melhor RMSD={redock_info['best_rmsd_angstrom']} Å (modo {redock_info['best_rmsd_mode']}) | PoseBusters {redock_info['posebusters_pass']}/{redock_info['posebusters_total']}")

    print("\n=== [3/6] Filtragem rigorosa de NÃO-FLAVONOIDES do NuBBE_DB ===")
    df_admet = pd.read_csv(RESULTS_DIR / "admet" / "nubbe_admet_predictions.csv")
    pats = {k: Chem.MolFromSmarts(v) for k, v in EXCL_SMARTS.items()}
    pat_counts = {k: 0 for k in pats}
    excl_flags = []
    excl_reasons = []
    for smi in df_admet["smiles"]:
        m = Chem.MolFromSmiles(smi)
        hits = []
        if m is not None:
            for k, p in pats.items():
                if m.HasSubstructMatch(p):
                    hits.append(k)
                    pat_counts[k] += 1
        excl_flags.append(len(hits) > 0)
        excl_reasons.append(";".join(hits))

    df_admet["excluido_flav_catecol"] = excl_flags
    df_admet["motivo_exclusao"] = excl_reasons
    n_total = len(df_admet)
    n_excl = int(df_admet["excluido_flav_catecol"].sum())
    df_nf = df_admet[~df_admet["excluido_flav_catecol"]].copy()

    df_elig = df_nf[
        (df_nf["pains"] == False) &
        (df_nf["lipinski_violacoes"] <= 1) &
        (df_nf["QED"] >= 0.50) &
        (df_nf["AMES_prob"] < 0.50) &
        (df_nf["hERG_prob"] < 0.50) &
        (df_nf["MW"] >= 200.0) &
        (df_nf["MW"] <= 550.0) &
        (df_nf["AMES_rotulo_real"] != 1) &
        (df_nf["hERG_rotulo_real"] != 1)
    ].copy().reset_index(drop=True)

    filter_stats = {
        "n_total_plants": n_total,
        "n_excluded_flav_cat": n_excl,
        "smarts_exclusion_counts": pat_counts,
        "n_non_flavonoids": len(df_nf),
        "n_eligible_docked": len(df_elig),
    }
    print(f"Total plantas: {n_total} | Excluídas (flav/isoflav/chalcona/catecol): {n_excl} | Não-flavonoides: {len(df_nf)} | Elegíveis p/ docking: {len(df_elig)}")

    scr_csv = ALLO_DIR / "allosteric_screening_nonflavonoids.csv"
    if scr_csv.exists() and len(pd.read_csv(scr_csv)) == len(df_elig) and "--force" not in sys.argv:
        print(f"\n=== [4/6] Carregando triagem exh=8 já concluída ({scr_csv}) ===")
        df_elig = pd.read_csv(scr_csv)
    else:
        print(f"\n=== [4/6] Triagem 3D em massa de todos os {len(df_elig)} não-flavonoides (exh=8, {N_WORKERS} CPUs) ===")
        t_scr = time.time()
        tasks = [
            (r["nubbe_id"], r["smiles"], rec_info["receptor_pdbqt"], rec_info["box_center"], rec_info["box_size"], 8, SEED, None)
            for _, r in df_elig.iterrows()
        ]
        res_map = {}
        with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
            futs = [ex.submit(dock_single_worker, t) for t in tasks]
            done = 0
            for f in as_completed(futs):
                out = f.result()
                res_map[out["mol_id"]] = out
                done += 1
                if done % 50 == 0 or done == len(tasks):
                    print(f"  Progresso docking exh=8: {done}/{len(tasks)} ({time.time()-t_scr:.1f}s)", flush=True)

        df_elig["dock_ok"] = df_elig["nubbe_id"].map(lambda x: res_map[x]["ok"])
        df_elig["affinity_exh8"] = df_elig["nubbe_id"].map(lambda x: res_map[x]["affinity_kcal_mol"])
        df_elig = df_elig.sort_values("affinity_exh8", ascending=True).reset_index(drop=True)
        df_elig.to_csv(ALLO_DIR / "allosteric_screening_nonflavonoids.csv", index=False)

    print("\n=== [5/6] Re-docking Top 15 (exh=16) + Benchmark 20 decoys ChEMBL + PoseBusters ===")
    top15 = df_elig[df_elig["dock_ok"]].head(15).copy().reset_index(drop=True)
    tasks_top15 = [
        (r["nubbe_id"], r["smiles"], rec_info["receptor_pdbqt"], rec_info["box_center"], rec_info["box_size"], 16, SEED, str(POSES_DIR / r["nubbe_id"]))
        for _, r in top15.iterrows()
    ]
    top15_res = {}
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for out in ex.map(dock_single_worker, tasks_top15):
            top15_res[out["mol_id"]] = out

    top15["affinity_exh16"] = top15["nubbe_id"].map(lambda x: top15_res[x]["affinity_kcal_mol"])
    top15["sdf_path"] = top15["nubbe_id"].map(lambda x: top15_res[x]["sdf_path"])
    top15["pdbqt_path"] = top15["nubbe_id"].map(lambda x: top15_res[x]["pdbqt_path"])
    top15 = top15.sort_values("affinity_exh16", ascending=True).reset_index(drop=True)

    # PoseBusters 0.6.5 on Top 15
    buster = PoseBusters(config="dock")
    pb_pass_list, pb_tot_list, pb_all_list = [], [], []
    inter_rows = []
    pocket_res_names = list(rec_info["allosteric_pocket_residues_5A"].keys())
    for _, r in top15.iterrows():
        pb_df = buster.bust([r["sdf_path"]], None, rec_info["receptor_clean_pdb"], full_report=False)
        bool_cols = list(pb_df.columns)
        n_p = int(pb_df[bool_cols].iloc[0].sum())
        n_t = int(len(bool_cols))
        pb_pass_list.append(n_p)
        pb_tot_list.append(n_t)
        pb_all_list.append(n_p == n_t)

        inter = analyze_interactions(r["sdf_path"], rec_info["receptor_clean_pdb"], pocket_res_names)
        inter["nubbe_id"] = r["nubbe_id"]
        inter["nome"] = r["nome"]
        inter_rows.append(inter)

    top15["posebusters_pass"] = pb_pass_list
    top15["posebusters_total"] = pb_tot_list
    top15["posebusters_all_passed"] = pb_all_list

    df_inter = pd.DataFrame(inter_rows)
    for col in ["n_hbonds", "hbond_residues", "n_contacts_4A", "contact_residues", "n_pocket_residues_hit", "pocket_residues_hit"]:
        top15[col] = df_inter[col].values

    top15.to_csv(ALLO_DIR / "allosteric_top15_audited.csv", index=False)
    df_inter.to_csv(ALLO_DIR / "allosteric_interactions.csv", index=False)

    # Benchmark: 20 MW-matched ChEMBL inactives (MW 300-500, ativo==0)
    df_chembl = pd.read_csv(DATA_DIR / "chembl_dengue_clean.csv")
    inact = df_chembl[df_chembl["active"] == 0].copy()
    inact["MW_calc"] = inact["smiles"].map(lambda s: Descriptors.MolWt(Chem.MolFromSmiles(s)) if Chem.MolFromSmiles(s) else np.nan)
    target_mw_min = float(top15["MW"].min() - 25)
    target_mw_max = float(top15["MW"].max() + 25)
    inact_mw = inact[(inact["MW_calc"] >= max(250.0, target_mw_min)) & (inact["MW_calc"] <= min(550.0, target_mw_max))]
    decoys = inact_mw.sample(n=min(20, len(inact_mw)), random_state=SEED).reset_index(drop=True)
    id_col = "molecule_chembl_id" if "molecule_chembl_id" in decoys.columns else decoys.columns[0]
    tasks_dec = [
        (str(r[id_col]), r["smiles"], rec_info["receptor_pdbqt"], rec_info["box_center"], rec_info["box_size"], 16, SEED, None)
        for _, r in decoys.iterrows()
    ]
    dec_res = []
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for out in ex.map(dock_single_worker, tasks_dec):
            dec_res.append(out)
    df_dec = pd.DataFrame(dec_res)
    df_dec["MW"] = decoys["MW_calc"].values
    df_dec.to_csv(ALLO_DIR / "allosteric_decoys_benchmark.csv", index=False)

    # Stats: Top 15 vs 20 MW-matched decoys
    u_stat, p_val = stats.mannwhitneyu(top15["affinity_exh16"].dropna(), df_dec["affinity_kcal_mol"].dropna(), alternative="less")
    jvj_pct = float((df_dec["affinity_kcal_mol"] > redock_info["mode1_affinity_kcal_mol"]).mean() * 100.0)

    print("\n=== [6/6] Gerando Figura 9 e salvando resumo JSON ===")
    fig9_path = make_figure9(df_elig, top15, df_dec, redock_info, filter_stats)

    summary = {
        "receptor": rec_info,
        "redocking_JVJ": redock_info,
        "filtering": filter_stats,
        "screening_exh8": {
            "n_docked_ok": int(df_elig["dock_ok"].sum()),
            "median_affinity_kcal_mol": round(float(df_elig["affinity_exh8"].median()), 3),
            "min_affinity_kcal_mol": round(float(df_elig["affinity_exh8"].min()), 3),
            "max_affinity_kcal_mol": round(float(df_elig["affinity_exh8"].max()), 3),
        },
        "decoys_benchmark": {
            "n_decoys": int(df_dec["ok"].sum()),
            "mw_range": [round(float(df_dec["MW"].min()), 1), round(float(df_dec["MW"].max()), 1)],
            "decoys_median_affinity_kcal_mol": round(float(df_dec["affinity_kcal_mol"].median()), 3),
            "top15_median_affinity_kcal_mol": round(float(top15["affinity_exh16"].median()), 3),
            "mannwhitney_p_one_sided": float(p_val),
            "jvj_beats_decoys_pct": round(jvj_pct, 1),
        },
        "top5_audited": top15.head(5)[[
            "nubbe_id", "nome", "organismos", "smiles", "MW", "QED", "AMES_prob", "hERG_prob", "DILI_prob",
            "affinity_exh8", "affinity_exh16", "posebusters_pass", "posebusters_total", "posebusters_all_passed",
            "n_hbonds", "hbond_residues", "n_pocket_residues_hit", "pocket_residues_hit"
        ]].to_dict(orient="records"),
        "figure9": fig9_path,
        "total_elapsed_s": round(time.time() - t_start, 1),
    }
    (ALLO_DIR / "allosteric_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Concluído em {summary['total_elapsed_s']}s! Figura: {fig9_path}")


if __name__ == "__main__":
    main()
