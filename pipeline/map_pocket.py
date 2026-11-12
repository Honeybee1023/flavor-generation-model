#!/usr/bin/env python
"""Carry a pocket definition from one protein chain onto a homologous chain.

Why this exists
---------------
Only some pockets have a ligand sitting in them. For the sweet receptor, sucralose is
resolved in the TAS1R2 Venus flytrap domain, so that pocket's centre is simply the
ligand's centroid -- no interpretation required. The equivalent cleft in TAS1R3 has no
bound sweetener in any released structure, so its centre has to come from somewhere else.

The obvious route, copying binding-site residue numbers out of a paper, is a trap: the
mutagenesis literature numbers residues by UniProt entry, and deposited structures number
them by their own scheme, including or excluding signal peptides and expression tags.
The two agree often enough to look right and differ often enough to put a pocket centre
in the wrong place, which fails silently -- you get a pocket, just not the one you meant.

This avoids the question entirely. It aligns the two chains' *observed* sequences, taken
from the coordinates themselves, and carries the pocket across by alignment. The only
inputs are the structure file and a centre that is already trusted.

Usage
-----
    python pipeline/map_pocket.py receptor/structures/9nov.cif --from A --to B \
        --center 169.378 168.319 120.056

Check the output before using it. The identity percentage says whether the two chains are
really homologous (below ~20% the alignment is not meaningful), and the mapped residue
count says how much of the pocket survived the transfer. Run the resulting centre through
pipeline/pocket_center.py or prepare_receptor.py and confirm the residue count is sane: a
centre that lands outside the protein yields a handful of residues and useless output.
"""
import argparse
import math
import sys

from pocket_center import read_atom_site

try:
    from Bio.Align import PairwiseAligner, substitution_matrices
    from Bio.Data.IUPACData import protein_letters_3to1
except ImportError:
    sys.exit('biopython is required: .venv/bin/pip install biopython')

THREE2ONE = {k.upper(): v for k, v in protein_letters_3to1.items()}


def chain_ca(rows, chain):
    """Ordered [(auth_seq_id, comp, CA xyz)] for one chain's amino-acid residues."""
    out, seen = [], set()
    for r in rows:
        if (r.get('group_PDB') != 'ATOM' or r.get('auth_asym_id') != chain
                or r.get('label_atom_id') != 'CA'):
            continue
        comp = r.get('label_comp_id', '')
        if comp not in THREE2ONE:
            continue
        num = int(r['auth_seq_id'])
        if num in seen:
            continue
        seen.add(num)
        out.append((num, comp, (float(r['Cartn_x']), float(r['Cartn_y']), float(r['Cartn_z']))))
    return sorted(out)


def residues_near(rows, chain, centre, threshold):
    """auth_seq_id of every residue in `chain` with any atom within `threshold` of centre."""
    nums = set()
    for r in rows:
        if r.get('group_PDB') != 'ATOM' or r.get('auth_asym_id') != chain:
            continue
        try:
            p = (float(r['Cartn_x']), float(r['Cartn_y']), float(r['Cartn_z']))
        except (KeyError, ValueError):
            continue
        if math.dist(p, centre) <= threshold:
            nums.add(int(r['auth_seq_id']))
    return nums


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cif')
    ap.add_argument('--from', dest='src', required=True, help='chain the pocket is known in')
    ap.add_argument('--to', dest='dst', required=True, help='chain to carry it onto')
    ap.add_argument('--center', nargs=3, type=float, required=True, metavar=('X', 'Y', 'Z'))
    ap.add_argument('--threshold', type=float, default=10.0,
                    help='pocket radius in Angstroms (default %(default)s, as prepare_receptor.py)')
    ap.add_argument('--csv', action='store_true', help='emit a prepare_receptor.py row')
    a = ap.parse_args()

    rows = read_atom_site(a.cif)
    src = chain_ca(rows, a.src)
    dst = chain_ca(rows, a.dst)
    if not src or not dst:
        sys.exit(f'no residues found for chain {a.src!r} or {a.dst!r}')
    print(f'chain {a.src}: {len(src)} observed residues   chain {a.dst}: {len(dst)}')

    aligner = PairwiseAligner(mode='global', open_gap_score=-11, extend_gap_score=-1)
    aligner.substitution_matrix = substitution_matrices.load('BLOSUM62')
    s1 = ''.join(THREE2ONE[c] for _, c, _ in src)
    s2 = ''.join(THREE2ONE[c] for _, c, _ in dst)
    aln = aligner.align(s1, s2)[0]

    paired = [(x, y) for x, y in zip(aln[0], aln[1]) if x != '-' and y != '-']
    identical = sum(1 for x, y in paired if x == y)
    pct = 100.0 * identical / len(paired) if paired else 0.0
    print(f'alignment: {identical}/{len(paired)} identical = {pct:.1f}% identity')
    if pct < 20.0:
        print('  WARNING: below ~20% identity the alignment is not trustworthy. '
              'Do not use this mapping.')

    # Column-by-column index map, source residue index -> destination residue index.
    i = j = 0
    carry = {}
    for x, y in zip(aln[0], aln[1]):
        if x != '-' and y != '-':
            carry[i] = j
        i += x != '-'
        j += y != '-'

    pocket = residues_near(rows, a.src, tuple(a.center), a.threshold)
    src_index = {num: k for k, (num, _, _) in enumerate(src)}
    mapped, dropped = [], []
    for num in sorted(pocket):
        k = src_index.get(num)
        if k is None or k not in carry:
            dropped.append(num)
        else:
            mapped.append(dst[carry[k]])

    print(f'\npocket in chain {a.src}: {len(pocket)} residues')
    print(f'  carried onto chain {a.dst}: {len(mapped)}   dropped (gapped or no CA): {len(dropped)}')
    if not mapped:
        sys.exit('nothing mapped; the centre or the chain pair is wrong')

    cen = tuple(sum(p[k] for _, _, p in mapped) / len(mapped) for k in range(3))
    print(f'  residues: ' + ', '.join(f'{c}{n}' for n, c, _ in mapped))
    print(f'\nequivalent centre in chain {a.dst}: {cen[0]:.3f} {cen[1]:.3f} {cen[2]:.3f}')
    if a.csv:
        stem = a.cif.rsplit('/', 1)[-1].rsplit('.', 1)[0].lower()
        print('\npdb_id,center_x,center_y,center_z,smiles')
        print(f'{stem},{cen[0]:.3f},{cen[1]:.3f},{cen[2]:.3f},'
              f'  # mapped from chain {a.src}; no confirmed binder, put a reference SMILES here')


if __name__ == '__main__':
    main()
