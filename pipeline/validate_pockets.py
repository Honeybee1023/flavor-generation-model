#!/usr/bin/env python
"""Check a pairs.csv of pocket centres before spending a run on it.

Why this exists
---------------
A pocket centre is three numbers, and wrong numbers do not announce themselves. TamGen
takes "every residue within 10 A of this point" as the pocket, so a centre a few Angstroms
off still yields a pocket, and a centre outside the protein entirely yields a tiny one.
Either way generation proceeds and produces molecules. The failure is silent and only
shows up as disappointing results much later.

Two cheap checks catch nearly all of it:

  size      A real small-molecule pocket in these receptors holds 25-45 residues at 10 A.
            Measured on five sweet-receptor pockets: 25, 35, 36, 39, 42. Far below that
            means the centre has escaped the protein, or sits in a shallow surface dent;
            far above means it is in bulk protein rather than a cavity.

  identity  The residues a centre actually touches, printed so they can be read against
            whatever the centre was supposed to be. If a pocket is meant to be the site a
            paper describes, its residues should be in this list. Put them in an optional
            `expect` column and they are checked for you.

The `expect` column is the stronger check and worth filling in wherever a source names
residues, because it catches the case the size check cannot: a plausible-sized pocket in
the wrong place. It also quietly tests whether the source's residue numbering agrees with
this structure's, which is not safe to assume.

Usage
-----
    python pipeline/validate_pockets.py receptor/pairs.sweet_receptor.csv \
        --pdb-path receptor/structures

Optional `expect` column, semicolon-separated, residue names optional:

    pdb_id,center_x,center_y,center_z,smiles,expect
    9utb,194.3,178.0,215.2,CC(...)O,GLN637;SER640;HIS641;PHE730;LEU798

Exit status is 1 if any pocket fails, so it can gate a pipeline.
"""
import argparse
import csv
import math
import re
import sys
from pathlib import Path

from pocket_center import read_atom_site

MIN_RESIDUES, MAX_RESIDUES = 25, 45


def pocket_lining(rows, centre, threshold):
    """{(chain, seq_num): comp} for every residue with an atom within threshold."""
    found = {}
    for r in rows:
        if r.get('group_PDB') != 'ATOM':
            continue
        try:
            p = (float(r['Cartn_x']), float(r['Cartn_y']), float(r['Cartn_z']))
        except (KeyError, ValueError):
            continue
        if math.dist(p, centre) <= threshold:
            chain = r.get('auth_asym_id') or r.get('label_asym_id')
            found[(chain, int(r['auth_seq_id']))] = r.get('label_comp_id', '?')
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pairs')
    ap.add_argument('--pdb-path', default='receptor/structures')
    ap.add_argument('--threshold', type=float, default=10.0,
                    help='pocket radius, must match prepare_receptor.py (default %(default)s)')
    ap.add_argument('--min-residues', type=int, default=MIN_RESIDUES)
    ap.add_argument('--max-residues', type=int, default=MAX_RESIDUES)
    ap.add_argument('--quiet', action='store_true', help='do not print the lining')
    a = ap.parse_args()

    with open(a.pairs) as f:
        rows = [r for r in csv.DictReader(f)
                if r.get('pdb_id') and not r['pdb_id'].lstrip().startswith('#')]
    if not rows:
        sys.exit(f'no usable rows in {a.pairs}')

    cache, failures = {}, []
    for i, row in enumerate(rows):
        pdb_id = row['pdb_id'].strip().lower()
        cif = Path(a.pdb_path) / f'{pdb_id}.cif'
        if not cif.exists():
            failures.append((i, pdb_id, f'structure not found: {cif}'))
            print(f'\nrow {i}  {pdb_id}  FAIL  structure not found: {cif}')
            continue
        if pdb_id not in cache:
            cache[pdb_id] = read_atom_site(str(cif))
        try:
            centre = (float(row['center_x']), float(row['center_y']), float(row['center_z']))
        except (KeyError, ValueError) as e:
            failures.append((i, pdb_id, f'unreadable centre: {e}'))
            print(f'\nrow {i}  {pdb_id}  FAIL  unreadable centre: {e}')
            continue

        lining = pocket_lining(cache[pdb_id], centre, a.threshold)
        n = len(lining)
        chains = sorted({c for c, _ in lining})
        problems = []
        if n < a.min_residues:
            problems.append(f'only {n} residues (expected {a.min_residues}-{a.max_residues}) '
                            f'-- centre is probably outside the protein')
        elif n > a.max_residues:
            problems.append(f'{n} residues (expected {a.min_residues}-{a.max_residues}) '
                            f'-- centre may be in bulk protein rather than a cavity')
        if len(chains) > 1:
            problems.append(f'spans {len(chains)} chains ({", ".join(chains)}) -- '
                            f'confirm this is an interface pocket and not a misplaced centre')

        # Optional identity check against residues the source names.
        expect = (row.get('expect') or '').strip()
        matched = missing = None
        if expect:
            want = [w.strip().upper() for w in re.split(r'[;,]', expect) if w.strip()]
            have_nums = {num for _, num in lining}
            have_named = {f'{comp}{num}' for (_, num), comp in lining.items()}
            matched, missing = [], []
            for w in want:
                m = re.match(r'^([A-Z]{3})?(\d+)$', w)
                if not m:
                    missing.append(f'{w} (unparseable)')
                elif (w in have_named) if m.group(1) else (int(m.group(2)) in have_nums):
                    matched.append(w)
                else:
                    missing.append(w)
            if missing:
                problems.append(f'{len(missing)} of {len(want)} expected residues absent: '
                                f'{", ".join(missing)}')

        status = 'FAIL' if problems else 'ok'
        print(f'\nrow {i}  {pdb_id}  ({centre[0]:.1f}, {centre[1]:.1f}, {centre[2]:.1f})  '
              f'{n} residues  chain {"/".join(chains) or "-"}  {status}')
        if expect:
            print(f'  expected residues present: {len(matched)}/{len(matched) + len(missing)}')
        if not a.quiet and lining:
            names = [f'{comp}{num}' for (_, num), comp in sorted(lining.items(), key=lambda kv: kv[0][1])]
            print('  lining: ' + ' '.join(names))
        for p in problems:
            print(f'  - {p}')
        if problems:
            failures.append((i, pdb_id, '; '.join(problems)))

    print()
    if failures:
        print(f'FAIL: {len(failures)} of {len(rows)} pockets did not pass')
        for i, pdb_id, why in failures:
            print(f'  row {i} ({pdb_id}): {why}')
        sys.exit(1)
    print(f'PASS: all {len(rows)} pockets are the right size and in one chain each')
    print('Size and residue identity are all this checks. It does not know whether the '
          'pocket is the one you meant.')


if __name__ == '__main__':
    main()
