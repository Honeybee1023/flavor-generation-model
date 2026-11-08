#!/usr/bin/env python
"""Find pocket centres in an mmCIF file, from bound ligands or explicit residues.

TamGen defines a pocket as "every residue within N Angstroms of this one point",
so every receptor needs an (x, y, z). This prints the candidates.

    # list the non-water ligands in a structure, with their centroids
    python pipeline/pocket_center.py structures/7vh8.cif

    # centroid of one ligand, as a row for prepare_receptor.py
    python pipeline/pocket_center.py structures/7vh8.cif --ligand 4WI --csv

    # centroid of named residues, for a pocket with no ligand bound
    # (the usual case for a receptor we only have an apo or predicted structure for)
    python pipeline/pocket_center.py model.cif --residues A:147,A:302,B:65 --csv

This is a tidied version of upstream TamGen's customized_example/get_drug_center.py
(not vendored in this repo): same arithmetic
(mean of heavy-atom coordinates), but it reads the mmCIF columns by name instead of
by fixed position, so it does not break on files whose column order differs.
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

# Waters and the commonest crystallisation/lipid additives. These sit in structures
# without being the ligand of interest, and would drag a centroid off target.
SKIP = {
    'HOH', 'DOD', 'SO4', 'PO4', 'GOL', 'EDO', 'PEG', 'PGE', 'DMS', 'ACT', 'MPD',
    'TRS', 'EPE', 'IMD', 'FMT', 'ACY', 'NA', 'CL', 'K', 'MG', 'CA', 'ZN', 'MN',
    'CLR', 'OLC', 'OLA', 'PLM', 'LDA', 'BOG', 'MES', 'CIT', 'TLA', 'IOD', 'BR',
}


def read_atom_site(cif_path):
    """Yield one dict per ATOM/HETATM row, keyed by mmCIF _atom_site field names."""
    columns, rows, in_loop = [], [], False
    with open(cif_path, errors='replace') as f:
        for line in f:
            s = line.strip()
            if s.startswith('_atom_site.'):
                columns.append(s.split('.', 1)[1].split()[0])
                in_loop = True
                continue
            if in_loop:
                if s.startswith(('ATOM', 'HETATM')):
                    parts = s.split()
                    if len(parts) >= len(columns):
                        rows.append(dict(zip(columns, parts)))
                elif s.startswith('#') or s.startswith('loop_') or s.startswith('_'):
                    if rows:
                        break
                    in_loop = s.startswith('_atom_site.')
    if not rows:
        sys.exit(f'no ATOM/HETATM rows parsed from {cif_path}. Is it really mmCIF? '
                 f'(.pdb files are not supported by this pathway)')
    return rows


def xyz(row):
    return (float(row['Cartn_x']), float(row['Cartn_y']), float(row['Cartn_z']))


def centroid(points):
    n = len(points)
    return tuple(sum(p[i] for p in points) / n for i in range(3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cif', type=Path)
    ap.add_argument('--ligand', help='chemical component ID, e.g. 4WI')
    ap.add_argument('--residues', help='comma-separated CHAIN:RESSEQ, e.g. A:147,A:302')
    ap.add_argument('--include-h', action='store_true',
                    help='include hydrogens (default: heavy atoms only, as upstream)')
    ap.add_argument('--csv', action='store_true', help='print a prepare_receptor.py row')
    a = ap.parse_args()

    rows = read_atom_site(a.cif)
    stem = a.cif.stem.lower()

    def heavy(rs):
        if a.include_h:
            return rs
        return [r for r in rs if r.get('type_symbol', '').upper() not in ('H', 'D')]

    if a.residues:
        wanted = set()
        for token in a.residues.split(','):
            if ':' not in token:
                sys.exit(f'--residues expects CHAIN:RESSEQ, got {token!r}')
            chain, seq = token.split(':', 1)
            wanted.add((chain.strip(), seq.strip()))
        picked = [r for r in rows
                  if (r.get('auth_asym_id', r.get('label_asym_id')), r.get('auth_seq_id')) in wanted]
        picked = heavy(picked)
        if not picked:
            sys.exit(f'none of those residues were found in {a.cif}')
        found = {(r.get('auth_asym_id', r.get('label_asym_id')), r.get('auth_seq_id'))
                 for r in picked}
        if len(found) != len(wanted):
            print(f'warning: matched {len(found)} of {len(wanted)} requested residues',
                  file=sys.stderr)
        c = centroid([xyz(r) for r in picked])
        emit(stem, c, f'{len(found)} residues, {len(picked)} atoms', a.csv)
        return

    groups = defaultdict(list)
    for r in rows:
        if r.get('group_PDB') != 'HETATM':
            continue
        comp = r.get('auth_comp_id', r.get('label_comp_id', ''))
        if not a.ligand and comp in SKIP:
            continue
        if a.ligand and comp.upper() != a.ligand.upper():
            continue
        chain = r.get('auth_asym_id', r.get('label_asym_id'))
        groups[(comp, chain, r.get('auth_seq_id'))].append(r)

    if not groups:
        sys.exit(f'no matching ligand in {a.cif}'
                 + ('' if a.ligand else ' (after filtering waters and additives)'))

    results = []
    for (comp, chain, seq), rs in sorted(groups.items()):
        rs = heavy(rs)
        if not rs:
            continue
        results.append((comp, chain, seq, len(rs), centroid([xyz(r) for r in rs])))

    if a.csv:
        if len(results) > 1:
            print(f'# {len(results)} copies found; one row each, pick the relevant one',
                  file=sys.stderr)
        print('pdb_id,center_x,center_y,center_z,smiles')
        for comp, chain, seq, n, c in results:
            print(f'{stem},{c[0]:.3f},{c[1]:.3f},{c[2]:.3f},'
                  f'  # {comp} chain {chain} res {seq} ({n} heavy atoms) <- put SMILES here')
        return

    print(f'{a.cif}: {len(results)} ligand instance(s)\n')
    print(f'{"comp":>6}  {"chain":>5}  {"res":>6}  {"atoms":>5}   centre (x, y, z)')
    for comp, chain, seq, n, c in results:
        print(f'{comp:>6}  {chain:>5}  {seq:>6}  {n:>5}   '
              f'{c[0]:9.3f} {c[1]:9.3f} {c[2]:9.3f}')
    print('\nRe-run with --ligand <comp> --csv for a prepare_receptor.py row.')


def emit(stem, c, note, as_csv):
    if as_csv:
        print('pdb_id,center_x,center_y,center_z,smiles')
        print(f'{stem},{c[0]:.3f},{c[1]:.3f},{c[2]:.3f},  # {note} <- put SMILES here')
    else:
        print(f'centre of {note}: {c[0]:.3f} {c[1]:.3f} {c[2]:.3f}')


if __name__ == '__main__':
    main()
