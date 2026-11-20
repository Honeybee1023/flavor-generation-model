#!/usr/bin/env python
"""Locate the ligand pocket inside a 7-transmembrane helical bundle, from geometry alone.

Why this exists
---------------
Class C GPCRs such as the sweet receptor have two kinds of site: the Venus flytrap cleft
in the extracellular domain, where sweeteners bind, and a pocket inside the transmembrane
bundle, which is where several known modulators act. Flytrap sites usually come with a
ligand in the structure, so their centre is just the ligand centroid. Transmembrane sites
in these structures usually do not, and transplanting residue numbers out of a paper is
unreliable (see pipeline/map_pocket.py for why).

The bundle's own geometry is enough. The seven helices enclose a cavity, so the centroid
of the transmembrane residues lands inside it; the only real choice is how far up the
bundle axis to sit, since the ligand pocket is in the upper third, towards the
extracellular side. This scans several offsets along that axis and prints what lines each
one, leaving the choice to someone who can read the result.

Judging the output
------------------
A genuine bundle pocket looks like: roughly 30-45 residues, mostly hydrophobic, drawn
from 5-7 separate stretches of sequence (one per helix it touches), all from one chain.
Far fewer residues means the centre has escaped the protein. One or two sequence segments
means it is against the outside of the bundle rather than inside it.

Confirm the result against the mutagenesis literature before trusting it -- the residues
printed here are the pocket's actual lining, so they can be compared to published
binding-site residues directly, which also reveals whether this structure's numbering
happens to agree with the UniProt numbering those papers use.

Usage
-----
    python pipeline/tmd_pocket.py receptor/structures/9utb.cif --chain B --range 600 820
"""
import argparse
import math
import sys

from pocket_center import read_atom_site

try:
    from Bio.Data.IUPACData import protein_letters_3to1
except ImportError:
    sys.exit('biopython is required: .venv/bin/pip install biopython')

THREE2ONE = {k.upper(): v for k, v in protein_letters_3to1.items()}
HYDROPHOBIC = set('AVLIMFWCY')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cif')
    ap.add_argument('--chain', required=True)
    ap.add_argument('--range', nargs=2, type=int, required=True, metavar=('LO', 'HI'),
                    help='residue range of the transmembrane bundle')
    ap.add_argument('--threshold', type=float, default=10.0,
                    help='pocket radius in Angstroms (default %(default)s)')
    ap.add_argument('--offsets', nargs='*', type=float, default=[0, 3, 6, 9, 12],
                    help='Angstroms to shift along the extracellular axis (default: %(default)s)')
    ap.add_argument('--margin', type=int, default=60,
                    help='residues more than this far before LO define the extracellular '
                         'reference (default %(default)s)')
    a = ap.parse_args()
    lo, hi = a.range

    all_rows = [r for r in read_atom_site(a.cif) if r.get('group_PDB') == 'ATOM']
    rows = [r for r in all_rows if r.get('auth_asym_id') == a.chain]
    if not rows:
        sys.exit(f'no ATOM records for chain {a.chain!r}')

    atoms, ca = [], []
    for r in rows:
        try:
            p = (float(r['Cartn_x']), float(r['Cartn_y']), float(r['Cartn_z']))
        except (KeyError, ValueError):
            continue
        num, comp = int(r['auth_seq_id']), r.get('label_comp_id', '')
        atoms.append((num, comp, p))
        if r.get('label_atom_id') == 'CA' and comp in THREE2ONE:
            ca.append((num, p))

    bundle = [p for n, p in ca if lo <= n <= hi]

    # Everything well before the bundle in sequence is extracellular, which fixes "up"
    # without needing to know which way the membrane normal points. This is taken from
    # every chain, not just the one being scanned: the subunits sit in one membrane and
    # share a frame, so they agree on which way is out. It matters for structures that
    # resolve only the transmembrane region, where one chain may begin too late to
    # supply a reference of its own.
    outside = []
    for r in all_rows:
        if r.get('label_atom_id') != 'CA' or r.get('label_comp_id', '') not in THREE2ONE:
            continue
        if int(r['auth_seq_id']) < lo - a.margin:
            try:
                outside.append((float(r['Cartn_x']), float(r['Cartn_y']), float(r['Cartn_z'])))
            except (KeyError, ValueError):
                pass
    if len(bundle) < 20 or len(outside) < 20:
        sys.exit(f'not enough residues: {len(bundle)} in the bundle range, {len(outside)} '
                 f'before it across all chains. Check --range, or lower --margin.')

    cen = tuple(sum(p[k] for p in bundle) / len(bundle) for k in range(3))
    ext = tuple(sum(p[k] for p in outside) / len(outside) for k in range(3))
    d = [ext[k] - cen[k] for k in range(3)]
    n = math.dist((0, 0, 0), d)
    up = [v / n for v in d]

    print(f'chain {a.chain}: {len(bundle)} residues in {lo}-{hi}')
    print(f'bundle centroid {cen[0]:.3f} {cen[1]:.3f} {cen[2]:.3f}')
    print(f'extracellular axis {up[0]:+.2f} {up[1]:+.2f} {up[2]:+.2f}\n')
    print(f'{"offset":>7} {"residues":>9} {"hydrophobic":>12} {"segments":>9}   centre')

    candidates = []
    for off in a.offsets:
        c = tuple(cen[k] + up[k] * off for k in range(3))
        seen = {num: comp for num, comp, p in atoms if math.dist(p, c) <= a.threshold}
        if not seen:
            continue
        phobic = sum(1 for comp in seen.values() if THREE2ONE.get(comp, 'X') in HYDROPHOBIC)
        nums = sorted(seen)
        segments = 1 + sum(1 for x, y in zip(nums, nums[1:]) if y - x > 4)
        plausible = 30 <= len(seen) <= 48 and segments >= 5
        print(f'{off:>6.0f}A {len(seen):>9} {100 * phobic / len(seen):>11.0f}% {segments:>9}   '
              f'{c[0]:.3f} {c[1]:.3f} {c[2]:.3f}{"" if plausible else "   <- wrong shape"}')
        if plausible:
            candidates.append((off, c, seen))

    if not candidates:
        print('\nNo offset produced a bundle-shaped pocket. Widen --offsets, or check '
              '--range against this structure\'s numbering.')
        return

    # Deliberately no automatic pick. These offsets all sit inside the same cavity and
    # differ by a few Angstroms along its axis; which one is the real ligand site is a
    # question about the protein, not about the geometry, and the lining below is what
    # answers it. Compare these residues against published binding-site residues and
    # choose, rather than taking whichever the scan happened to list first.
    print(f'\n{len(candidates)} candidate centre(s). Compare the lining against the '
          f'mutagenesis literature and choose one:')
    stem = a.cif.rsplit('/', 1)[-1].rsplit('.', 1)[0].lower()
    for off, c, seen in candidates:
        print(f'\n  offset {off:.0f}A  ->  {stem},{c[0]:.3f},{c[1]:.3f},{c[2]:.3f}')
        print('    ' + ' '.join(f'{comp}{num}' for num, comp in sorted(seen.items())))


if __name__ == '__main__':
    main()
