#!/usr/bin/env python
"""Build a receptor-conditioned train/valid/test dataset from structures + ligands.

TamGen's own builders (scripts/build_data/prepare_pdb_ids_center*.py) only emit a
single `test` split, because upstream uses them for generation, not training. This
one emits train/valid/test so the pocket pathway can actually be fine-tuned.

Input CSV, one row per receptor-ligand pair:

    pdb_id,center_x,center_y,center_z,smiles[,split]

  pdb_id      4-character PDB code, OR the lowercase stem of a .cif file you drop
              in --pdb-path. Codes not found locally are downloaded from RCSB.
              mmCIF only; .pdb files are not read by this pathway.
  center_*    pocket centre in the structure's own coordinate frame, Angstroms.
              Usually the centroid of a bound ligand's heavy atoms.
  smiles      the ligand to train the model to produce for this pocket.
  split       optional: train | valid | test. Without it, rows are split by
              --split-frac after shuffling.

Output, under --output:
    src/{train,valid,test}.tg     pocket residues, space-separated 1-letter codes
    src/{train,valid,test}.m1     tokenized ligand SMILES
    src/{split}-coordinates.pkl   {row_index: float32 (n_res, 3)}
    src/{split}-info.csv          provenance: pdb_id, centre, pocket length, SMILES
    bin/                          binarized, ready for pipeline/train_protein.sh

Usage:
    python pipeline/prepare_receptor.py receptor/pairs.csv -o receptor \
        --pdb-path receptor/structures --threshold 10
"""
import argparse
import csv
import logging
import pickle
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

REPO = Path(__file__).resolve().parents[1]


def extract_pocket(pdb_id, center, threshold, pdb_path):
    """Pocket residue sequence + one 3D point per residue.

    Mirrors process_one_pdb_given_center_coord + dump_center_data exactly: every
    chain is scanned, residues whose centre of gravity falls within `threshold` of
    the pocket centre are kept, and the surviving residues are concatenated in
    sorted-chain order. One coordinate per residue, not per atom.
    """
    from fairseq.molecule_utils.database.structure_file import get_af2_mmcif_object
    from fairseq.molecule_utils.coordinate_utils.atom_positions import simple_get_residue_positions
    from fairseq.molecule_utils.coordinate_utils.binding_site_utils import residues_near_positions

    mmcif = get_af2_mmcif_object(pdb_id, pdb_cache_path=pdb_path)
    if mmcif is None:
        raise ValueError(f'no protein chains in {pdb_id}')

    seq_parts, coord_parts, per_chain = [], [], {}
    for chain_id in sorted(mmcif.chain_to_seqres):
        sequence = mmcif.chain_to_seqres[chain_id]
        positions = simple_get_residue_positions(mmcif, auth_chain_id=chain_id,
                                                 center_of_gravity=True)
        near_mask, _res_id = residues_near_positions(
            mmcif, auth_chain_id=chain_id, coordinates=[center], threshold=threshold)
        keep = np.nonzero(near_mask)[0]
        if keep.size == 0:
            continue
        seq_parts.extend(sequence[i] for i in keep)
        coord_parts.append(positions[keep])
        per_chain[chain_id] = int(keep.size)

    if not seq_parts:
        raise ValueError(f'no residues within {threshold} A of the centre in {pdb_id}')
    return ''.join(seq_parts), np.concatenate(coord_parts).astype(np.float32), per_chain


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pairs_csv', type=Path)
    ap.add_argument('-o', '--output', type=Path, required=True)
    ap.add_argument('-pp', '--pdb-path', type=Path, default=None,
                    help='folder holding your own <pdb_id>.cif files (default: database/PDBlib)')
    ap.add_argument('-t', '--threshold', type=float, default=10.0,
                    help='pocket radius around the centre, Angstroms (default %(default)s)')
    ap.add_argument('--max-len', type=int, default=1023, help='max pocket residues')
    ap.add_argument('--split-frac', default='0.9,0.05,0.05',
                    help='train,valid,test fractions for rows with no split column')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--no-binarize', action='store_true')
    ap.add_argument('-v', '--verbose', action='store_true')
    a = ap.parse_args()

    logging.basicConfig(format='%(levelname)s:%(message)s',
                        level=logging.DEBUG if a.verbose else logging.WARNING)

    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    from fairseq.molecule_utils.basic.smiles_utils import tokenize_smiles

    pdb_path = a.pdb_path or (REPO / 'database' / 'PDBlib')
    pdb_path.mkdir(parents=True, exist_ok=True)

    with open(a.pairs_csv, newline='') as f:
        rows = [r for r in csv.DictReader(f) if r.get('pdb_id', '').strip()]
    if not rows:
        sys.exit(f'no usable rows in {a.pairs_csv}')
    required = {'pdb_id', 'center_x', 'center_y', 'center_z', 'smiles'}
    missing = required - set(rows[0])
    if missing:
        sys.exit(f'{a.pairs_csv} is missing column(s): {", ".join(sorted(missing))}')
    print(f'{len(rows)} rows in {a.pairs_csv}')

    records, failures = [], []
    for row in rows:
        pdb_id = row['pdb_id'].strip().lower()
        smiles = row['smiles'].strip()
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            failures.append((pdb_id, f'unparseable SMILES: {smiles[:40]}'))
            continue
        canonical = Chem.MolToSmiles(mol)
        center = np.asarray([float(row['center_x']), float(row['center_y']),
                             float(row['center_z'])])
        try:
            sequence, coords, per_chain = extract_pocket(pdb_id, center, a.threshold, pdb_path)
        except Exception as exc:                       # noqa: BLE001 - report and continue
            failures.append((pdb_id, f'{type(exc).__name__}: {exc}'))
            continue

        sequence, coords = sequence[:a.max_len], coords[:a.max_len]
        if len(sequence) != coords.shape[0]:
            failures.append((pdb_id, f'residue/coordinate length mismatch: '
                                     f'{len(sequence)} vs {coords.shape[0]}'))
            continue
        records.append({
            'pdb_id': pdb_id, 'sequence': sequence, 'coords': coords,
            'smiles': canonical, 'center': center,
            'split': (row.get('split') or '').strip().lower(),
            'chains': ';'.join(f'{c}:{n}' for c, n in per_chain.items()),
        })
        print(f'  {pdb_id}: {len(sequence)} pocket residues across {len(per_chain)} chain(s)')

    if failures:
        print(f'\n{len(failures)} row(s) failed:')
        for pdb_id, why in failures:
            print(f'  {pdb_id}: {why}')
    if not records:
        sys.exit('no rows survived; nothing to write')

    # Assign splits. Explicit per-row splits win; the rest are divided by fraction.
    named = {s: [r for r in records if r['split'] == s] for s in ('train', 'valid', 'test')}
    unnamed = [r for r in records if r['split'] not in ('train', 'valid', 'test')]
    if unnamed:
        random.Random(a.seed).shuffle(unnamed)
        ftr, fva, _ = (float(x) for x in a.split_frac.split(','))
        n = len(unnamed)
        n_tr, n_va = int(ftr * n), int(fva * n)
        # With few rows, rounding can starve valid/test. Guarantee one row each
        # when there is enough to go round, so training does not crash on an
        # empty validation set.
        if n >= 3:
            n_tr = max(1, min(n_tr, n - 2))
            n_va = max(1, min(n_va, n - n_tr - 1))
        named['train'] += unnamed[:n_tr]
        named['valid'] += unnamed[n_tr:n_tr + n_va]
        named['test'] += unnamed[n_tr + n_va:]

    src = a.output / 'src'
    src.mkdir(parents=True, exist_ok=True)
    print()
    for split, items in named.items():
        if not items:
            print(f'{split}: EMPTY')
            continue
        with open(src / f'{split}.tg', 'w') as f_tg, \
             open(src / f'{split}.m1', 'w') as f_m1, \
             open(src / f'{split}.tg.orig', 'w') as f_tg_orig, \
             open(src / f'{split}.m1.orig', 'w') as f_m1_orig:
            for r in items:
                f_tg.write(' '.join(r['sequence']) + '\n')
                f_tg_orig.write(r['sequence'] + '\n')
                f_m1.write(tokenize_smiles(r['smiles']) + '\n')
                f_m1_orig.write(r['smiles'] + '\n')

        # Row index is the join key between the text files and the coordinates.
        # Order here must match the .tg line order exactly.
        with open(src / f'{split}-coordinates.pkl', 'wb') as f:
            pickle.dump({i: r['coords'] for i, r in enumerate(items)}, f)

        with open(src / f'{split}-info.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['row_index', 'pdb_id', 'n_pocket_residues', 'chains',
                        'center_x', 'center_y', 'center_z', 'smiles'])
            for i, r in enumerate(items):
                w.writerow([i, r['pdb_id'], len(r['sequence']), r['chains'],
                            *(f'{v:.3f}' for v in r['center']), r['smiles']])
        lens = [len(r['sequence']) for r in items]
        print(f'{split}: {len(items)} pairs, pocket {min(lens)}-{max(lens)} residues')

    if a.no_binarize:
        print(f'\nwrote {src}/ (skipped binarization)')
        return
    binarize(a.output, named)


def binarize(output, named):
    """Run preprocess.py, then pack the coordinate pickles as indexed datasets."""
    from fairseq.data import indexed_dataset

    src, binary = output / 'src', output / 'bin'
    binary.mkdir(parents=True, exist_ok=True)
    python = str(REPO / '.venv' / 'bin' / 'python')

    cmd = [python, str(REPO / 'preprocess.py'), '-s', 'tg', '-t', 'm1', '--workers', '4',
           '--destdir', str(binary),
           '--srcdict', str(REPO / 'dict' / 'dict.tg.txt'),
           '--tgtdict', str(REPO / 'dict' / 'dict.m1.txt')]
    for split, flag in (('train', '--trainpref'), ('valid', '--validpref'), ('test', '--testpref')):
        if named.get(split):
            cmd += [flag, str(src / split)]
    print('\n$ ' + ' '.join(cmd))
    if subprocess.call(cmd, cwd=REPO) != 0:
        sys.exit('preprocess.py failed')

    # The task looks for <split>.<src>-<tgt>.<src>.coord; anything else is ignored
    # silently and the pocket geometry never reaches the model.
    for split, items in named.items():
        if not items:
            continue
        pkl = src / f'{split}-coordinates.pkl'
        with open(pkl, 'rb') as f:
            data = pickle.load(f)
        dest = binary / f'{split}.tg-m1.tg.coord'
        indexed_dataset.binarize_data(data, str(dest), dtype=np.float32, dim=(3,))
        print(f'| binarized {pkl} -> {dest}.{{bin,idx}}')

    print(f'\nwrote {binary}/ -- next: DATA={binary} bash pipeline/train_protein.sh')


if __name__ == '__main__':
    main()
