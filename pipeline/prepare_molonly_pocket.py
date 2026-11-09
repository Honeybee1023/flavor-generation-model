#!/usr/bin/env python
"""Re-pack molecule-only data so it loads into the POCKET-CONDITIONED architecture.

Why this exists
---------------
The original molecule-only path builds a decoder that does not match the pretrained
GPT (see ENGINEERING_NOTES.md: pre-norm vs post-norm, gelu vs relu, positional embeddings on vs
off). Loading the GPT into it scrambles the weights, and the resulting model generates
0% valid molecules before training even starts.

The fix is to stop initialising from the GPT and start from the released
protein-conditioned checkpoint instead, which is already 95% valid and already has a
trained pocket encoder. But that checkpoint's architecture requires `--use-src-coord`
and `--dist-attn`, which means the data has to carry coordinates.

So we give every molecule a one-residue placeholder pocket at the origin. The encoder
runs, the architecture matches, and the decoder gets a constant (uninformative) pocket
exactly as it did before — but now on top of weights that work.

Usage
-----
    python pipeline/prepare_molonly_pocket.py -i molonly/src -o molonly_pocket \
        --max-n 20000
"""
import argparse
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SPLITS = ('train', 'valid', 'test')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-i', '--input', type=Path, default=REPO / 'molonly' / 'src',
                    help='folder holding <split>.m1 (and <split>.tg) from prepare_data.py')
    ap.add_argument('-o', '--output', type=Path, required=True)
    ap.add_argument('--max-n', type=int, default=0,
                    help='cap the TRAIN split at N molecules (0 = all). valid/test are untouched.')
    ap.add_argument('--no-binarize', action='store_true')
    a = ap.parse_args()

    src_out = a.output / 'src'
    src_out.mkdir(parents=True, exist_ok=True)

    present = {}
    for split in SPLITS:
        m1 = a.input / f'{split}.m1'
        if not m1.exists():
            print(f'{split}: no {m1}, skipping')
            continue
        lines = [ln.rstrip('\n') for ln in open(m1) if ln.strip()]
        if a.max_n and split == 'train' and len(lines) > a.max_n:
            print(f'train: capping {len(lines):,} -> {a.max_n:,}')
            lines = lines[:a.max_n]

        # One placeholder residue per molecule. 'A' matches what prepare_data.py
        # already writes, so the source vocabulary is unchanged.
        with open(src_out / f'{split}.m1', 'w') as f_m1, \
             open(src_out / f'{split}.tg', 'w') as f_tg:
            for ln in lines:
                f_m1.write(ln + '\n')
                f_tg.write('A\n')

        # The pocket is a single point at the origin. --move-to-origin would centre
        # it there anyway, and --random-rotation leaves a single point unchanged,
        # so this carries no information and no spurious signal either.
        coords = {i: np.zeros((1, 3), dtype=np.float32) for i in range(len(lines))}
        with open(src_out / f'{split}-coordinates.pkl', 'wb') as f:
            pickle.dump(coords, f)

        present[split] = len(lines)
        print(f'{split}: {len(lines):,} molecules, 1-residue placeholder pocket')

    if not present:
        sys.exit(f'nothing found under {a.input}')
    if a.no_binarize:
        print(f'\nwrote {src_out}/ (skipped binarization)')
        return

    from fairseq.data import indexed_dataset
    binary = a.output / 'bin'
    binary.mkdir(parents=True, exist_ok=True)
    cmd = [str(REPO / '.venv' / 'bin' / 'python'), str(REPO / 'preprocess.py'),
           '-s', 'tg', '-t', 'm1', '--workers', '4', '--destdir', str(binary),
           '--srcdict', str(REPO / 'dict' / 'dict.tg.txt'),
           '--tgtdict', str(REPO / 'dict' / 'dict.m1.txt')]
    for split, flag in (('train', '--trainpref'), ('valid', '--validpref'), ('test', '--testpref')):
        if split in present:
            cmd += [flag, str(src_out / split)]
    print('\n$ ' + ' '.join(cmd[:6]) + ' ...')
    if subprocess.call(cmd, cwd=REPO) != 0:
        sys.exit('preprocess.py failed')

    for split in present:
        with open(src_out / f'{split}-coordinates.pkl', 'rb') as f:
            data = pickle.load(f)
        dest = binary / f'{split}.tg-m1.tg.coord'
        indexed_dataset.binarize_data(data, str(dest), dtype=np.float32, dim=(3,))
        print(f'| binarized -> {dest}.{{bin,idx}}')

    print(f'\nwrote {binary}/')
    print(f'next: DATA={binary} INIT=checkpoints/crossdock_pdb_A10/checkpoint_best.pt \\\n'
          f'        bash pipeline/train_protein.sh --fp16')


if __name__ == '__main__':
    main()
