"""Geração sistemática de análogos de flavonoides (Etapa 3) e numeração das posições."""
from rdkit import Chem

PARENTS = {
    "NB01478": {"nome": "Isorhamnetin", "especie": "Strychnos pseudoquina",
                "smiles": "COc1cc(-c2oc3cc(O)cc(O)c3c(=O)c2O)ccc1O"},
    "NB02320": {"nome": "3,7,4'-tri-hidroxiflavona", "especie": "Platymiscium praecox",
                "smiles": "O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)ccc12"},
    "NB02372": {"nome": "Crisina", "especie": "Arrabidaea samydoides",
                "smiles": "O=c1cc(-c2ccccc2)oc2cc(O)cc(O)c12"},
}

# substituintes ligados a um carbono aromático (SMILES do fragmento)
SUBS = {"F": "F", "Cl": "Cl", "CH3": "C", "OCH3": "OC", "CF3": "C(F)(F)F", "CN": "C#N", "NH2": "N"}
SUBS_TODOS = list(SUBS)
SUBS_EXTRA = ["CF3", "CN", "NH2"]  # aplicados só numa posição representativa do anel B de cada parental
B_POS = ["2'", "3'", "4'", "5'", "6'"]


def label_positions(m):
    """Devolve {idx_atomo: rótulo} com a numeração clássica de flavonoide (2,3,5,6,7,8,2'..6')."""
    rings = [set(r) for r in m.GetRingInfo().AtomRings()]
    c_ring = [r for r in rings if any(m.GetAtomWithIdx(i).GetSymbol() == "O" for i in r)][0]
    o_c = [i for i in c_ring if m.GetAtomWithIdx(i).GetSymbol() == "O"][0]
    a_ring = [r for r in rings if r is not c_ring and (c_ring & r)][0]
    b_ring = [r for r in rings if not (r & c_ring)][0]
    lab = {}
    c2 = [i for i in c_ring if m.GetAtomWithIdx(i).GetSymbol() == "C"
          and any(n.GetIdx() in b_ring for n in m.GetAtomWithIdx(i).GetNeighbors())][0]
    lab[c2] = "2"
    c3 = [n.GetIdx() for n in m.GetAtomWithIdx(c2).GetNeighbors() if n.GetIdx() in c_ring and n.GetIdx() != o_c][0]
    lab[c3] = "3"
    c4 = [n.GetIdx() for n in m.GetAtomWithIdx(c3).GetNeighbors() if n.GetIdx() in c_ring and n.GetIdx() != c2][0]
    lab[c4] = "4"
    fused = c_ring & a_ring
    c8a = [i for i in fused if any(n.GetIdx() == o_c for n in m.GetAtomWithIdx(i).GetNeighbors())][0]
    c4a = [i for i in fused if i != c8a][0]
    lab[c8a] = "8a"; lab[c4a] = "4a"
    prev = c4a
    cur = [n.GetIdx() for n in m.GetAtomWithIdx(c4a).GetNeighbors() if n.GetIdx() in a_ring and n.GetIdx() not in fused][0]
    for nm in ["5", "6", "7", "8"]:
        lab[cur] = nm
        nxt = [n.GetIdx() for n in m.GetAtomWithIdx(cur).GetNeighbors() if n.GetIdx() in a_ring and n.GetIdx() != prev][0]
        prev, cur = cur, nxt
    c1p = [i for i in b_ring if any(n.GetIdx() == c2 for n in m.GetAtomWithIdx(i).GetNeighbors())][0]
    lab[c1p] = "1'"
    nb = [n.GetIdx() for n in m.GetAtomWithIdx(c1p).GetNeighbors() if n.GetIdx() in b_ring]
    # os dois lados do anel B: o lado que contém o menor rótulo de substituinte fica como 2'/3'
    sides = []
    for start in nb:
        prev, cur, side = c1p, start, []
        for _ in range(2):
            side.append(cur)
            nxt = [n.GetIdx() for n in m.GetAtomWithIdx(cur).GetNeighbors() if n.GetIdx() in b_ring and n.GetIdx() != prev][0]
            prev, cur = cur, nxt
        sides.append(side)
    # lado com substituinte (diferente de H) mais próximo de 1' recebe 2'/3'; se empate, mantém ordem
    def side_key(side):
        for k, i in enumerate(side):
            if m.GetAtomWithIdx(i).GetTotalNumHs() == 0:
                return k
        return 9
    if side_key(sides[1]) < side_key(sides[0]):
        sides = sides[::-1]
    lab[sides[0][0]] = "2'"; lab[sides[0][1]] = "3'"
    lab[sides[1][0]] = "6'"; lab[sides[1][1]] = "5'"
    c4p = [n.GetIdx() for n in m.GetAtomWithIdx(sides[0][1]).GetNeighbors() if n.GetIdx() in b_ring and n.GetIdx() != sides[0][0]][0]
    lab[c4p] = "4'"
    return lab


def phenolic_oh(m, idx):
    """Oxigênio de hidroxila ligado ao átomo idx (ou None)."""
    for n in m.GetAtomWithIdx(idx).GetNeighbors():
        if n.GetSymbol() == "O" and not n.GetIsAromatic() and n.GetTotalNumHs() == 1 and n.GetDegree() == 1:
            return n.GetIdx()
    return None


def attach(m, idx, frag_smiles):
    sub = Chem.MolFromSmiles(frag_smiles)
    combo = Chem.RWMol(Chem.CombineMols(m, sub))
    combo.AddBond(idx, m.GetNumAtoms(), Chem.BondType.SINGLE)
    nm = combo.GetMol()
    Chem.SanitizeMol(nm)
    return Chem.MolToSmiles(nm, canonical=True)


def generate():
    """Gera os análogos. Devolve (lista de dicts únicos, estatísticas)."""
    raw = []
    for pid, p in PARENTS.items():
        m = Chem.MolFromSmiles(p["smiles"])
        lab = label_positions(m)
        inv = {v: k for k, v in lab.items()}
        free_b = [pos for pos in B_POS if m.GetAtomWithIdx(inv[pos]).GetSymbol() == "C"
                  and m.GetAtomWithIdx(inv[pos]).GetTotalNumHs() > 0]
        # posição representativa para CF3, CN e NH2: 4' se livre; senão 3' (ou 5'); senão 2' (ou 6')
        rep = next((c for c in ["4'", "3'", "5'", "2'", "6'"] if c in free_b), None)
        for pos in free_b:
            for s in SUBS_TODOS:
                if s in SUBS_EXTRA and pos != rep:
                    continue
                raw.append({"parental": pid, "posicao": pos, "modificacao": f"{pos}-{s}",
                            "tipo": "substituicao_anel_B", "smiles": attach(m, inv[pos], SUBS[s])})
        # metilação seletiva de cada hidroxila fenólica (uma por vez)
        for pos in ["3", "5", "6", "7", "8"] + B_POS:
            if pos not in inv:
                continue
            o = phenolic_oh(m, inv[pos])
            if o is not None:
                raw.append({"parental": pid, "posicao": pos, "modificacao": f"{pos}-OH -> {pos}-OCH3",
                            "tipo": "metilacao_hidroxila", "smiles": attach(m, o, "C")})
    # deduplicação por SMILES canônico: posições simétricas do anel B (2'/6', 3'/5') dão a mesma molécula.
    # Se a mesma molécula vier de parentais diferentes, fica a primeira ocorrência.
    uniq, dup_log = {}, []
    for r in raw:
        if r["smiles"] in uniq:
            dup_log.append({**r, "igual_a": uniq[r["smiles"]]["modificacao"], "parental_igual_a": uniq[r["smiles"]]["parental"]})
        else:
            uniq[r["smiles"]] = r
    stats = {"gerados_brutos": len(raw), "duplicatas_removidas": len(dup_log), "unicos": len(uniq),
             "regra": "anel B: F, Cl, CH3 e OCH3 em todo C-H livre; CF3, CN e NH2 só na posição representativa "
                      "(4' se livre, senão 3'/5', senão 2'/6'); metilação de uma hidroxila fenólica por vez"}
    return list(uniq.values()), dup_log, stats
