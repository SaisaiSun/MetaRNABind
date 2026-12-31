#!/usr/bin/env python3
"""
Build the ligand-identity map used by the saliency probes.

The probes need to know, for each (task_id, mol_idx) pair in
`rsim_test_tasks.npz`, which chemical entity the molecule is, so that the
same ligand can be matched across RNA targets. The identity key is the
canonical SMILES.

Two pieces of repository data are combined, because neither alone is
sufficient:

  * `data/processed/molecule_graphs.json.gz` -- SMILES -> molecular graph. The graph
    fingerprint (node count + edge set) identifies the *connectivity*, but it
    cannot distinguish stereoisomers, which share connectivity.
  * `data/processed/rsim/rsim_cleaned.csv` -- the source table linking each
    (target_rna_id, molecule_id) to its `compound_iso_smiles`. Each target
    contributes its own SMILES list, so it disambiguates stereoisomers.

For every molecule in the split we therefore take the intersection of
  (a) the SMILES whose graph matches this molecule's fingerprint, and
  (b) the SMILES that occur under this task's target id in the source table,
both compared as canonical SMILES. A unique surviving SMILES is the
identity. Anything ambiguous is reported and dropped, and the script exits
non-zero if that would change the set of multi-target ligands the probes
rely on.

Output
    rsim_ligands.csv   columns: task_id, mol_idx, set_type, n_atoms,
                          smiles, mol_key
"""
import hashlib
import os
import gzip
import json
from utils.load_tasks import load_tasks
import sys
from collections import defaultdict

import pandas as pd
from rdkit import Chem
from rdkit import RDLogger

RDLogger.DisableLog('rdApp.*')

ROOT = '.'
PROC = os.path.join(ROOT, 'data', 'processed')
OUT = 'runs/saliency/rsim_ligands.csv'
os.makedirs(os.path.dirname(OUT), exist_ok=True)
N_EXPECTED_MULTI = 9


def canon(smi):
    """Canonical (isomeric) SMILES, used as the identity key."""
    try:
        m = Chem.MolFromSmiles(str(smi))
        return Chem.MolToSmiles(m) if m is not None else None
    except Exception:
        return None


def graph_key(n_atoms, feats, edges):
    """Fingerprint of a molecular graph: node features + edge set.

    Connectivity alone is not enough: kanamycin and tobramycin have the same
    heavy-atom skeleton and differ only in the element of a substituent, so
    the node features are part of the key. The key is invariant to the order
    in which the edges are listed, but keeps the node ordering of the feature
    matrix (which is the atom ordering used by the graph builder).
    """
    if hasattr(edges, 'numpy'):
        edges = edges.numpy()
    edges = list(edges)
    if edges and not isinstance(edges[0], (list, tuple)) \
            and len(edges) == 2 and hasattr(edges[0], '__len__'):
        pairs = list(zip(edges[0], edges[1]))          # (2, E) layout
    else:
        pairs = [tuple(e) for e in edges]
    ei = sorted(tuple(sorted(map(int, e))) for e in pairs)

    import numpy as np
    f = np.asarray(feats, dtype=np.float32)

    h = hashlib.sha1()
    h.update(f'{n_atoms}|{f.shape}|'.encode())
    h.update(np.ascontiguousarray(f).tobytes())
    h.update((';'.join(f'{a}-{b}' for a, b in ei)).encode())
    return h.hexdigest()


with gzip.open(os.path.join(PROC, 'molecule_graphs.json.gz'), 'rt', encoding='utf-8') as f:
    smile_graph = json.load(f)
with open(os.path.join(PROC, 'rsim', 'rsim_test_tasks.npz'), 'rb') as f:
    F = load_tasks(f)
full = pd.read_csv(os.path.join(PROC, 'rsim', 'rsim_cleaned.csv'))

# fingerprint -> list of canonical SMILES
index = defaultdict(list)
for smi, (n_atoms, feats, edges) in smile_graph.items():
    c = canon(smi)
    if c is not None:
        index[graph_key(n_atoms, feats, edges)].append(c)
for k in index:
    index[k] = sorted(set(index[k]))

# canonical SMILES available under each target
by_target = defaultdict(set)
for r in full.itertuples():
    c = canon(r.compound_iso_smiles)
    if c is not None:
        by_target[r.target_rna_id].add(c)

print(f'smile_graph: {len(smile_graph)} molecules, {len(index)} fingerprints')
print(f'source table: {len(full)} rows, targets {sorted(by_target)}')

rows, problems = [], []
for task in F:
    support, query = F[task][0], F[task][1]
    n_s = len(support)
    for mol_idx, data in enumerate(list(support) + list(query)):
        key = graph_key(data.x.shape[0], data.x, data.edge_index)
        by_graph = index.get(key, [])
        by_target_set = by_target.get(task, set())
        cands = sorted(set(by_graph) & by_target_set)

        if len(cands) == 1:
            rows.append({
                'task_id': task,
                'mol_idx': mol_idx,
                'set_type': 'support' if mol_idx < n_s else 'query',
                'n_atoms': int(data.x.shape[0]),
                'smiles': cands[0],
                'mol_key': cands[0],
            })
        else:
            problems.append({
                'task_id': task, 'mol_idx': mol_idx,
                'n_by_graph': len(by_graph), 'n_by_target': len(by_target_set),
                'n_candidates': len(cands),
                'candidates': cands[:5],
            })

df = pd.DataFrame(rows)
df.to_csv(OUT, index=False)

n_multi = df.groupby('mol_key')['task_id'].nunique()
multi_keys = set(n_multi[n_multi > 1].index)

print(f'\nWrote {OUT}  ({len(df)} rows, {df.mol_key.nunique()} distinct ligands)')
if problems:
    print(f'\n  {len(problems)} entries could not be resolved uniquely:')
    for p in problems:
        print(f'    {p}')

print(f'\n  ligands occurring in >1 target: {len(multi_keys)}')
for k in sorted(multi_keys):
    g = df[df['mol_key'] == k]
    tg = sorted(g['task_id'].unique())
    print(f'    {k[:44]:<46s} {len(tg)} targets: {", ".join(tg)}')

if len(multi_keys) != N_EXPECTED_MULTI:
    print(f'\nERROR: expected {N_EXPECTED_MULTI} multi-target ligands, '
          f'found {len(multi_keys)}.', file=sys.stderr)
    sys.exit(1)
print('\nOK')
