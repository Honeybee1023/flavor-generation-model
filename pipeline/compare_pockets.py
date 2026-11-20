#!/usr/bin/env python
"""Does the pocket actually change what the model generates?

Why this exists
---------------
Generating for several pockets is easy -- each row of pairs.csv is an independent pocket,
so the model will happily emit molecules for all of them. The question that matters is
whether the output is *conditioned* on the pocket or merely sampled near it, and that is
not obvious from looking at the molecules.

The tempting test, "how many molecules do two pockets have in common", does not work.
Generation draws a few dozen molecules from an enormous space, so two runs rarely coincide
whatever the pocket is. Measured on this repo: two runs of the *same* pocket with
different seeds share about 10% of their molecules, and two *different* pockets share
about 8%. The gap is well inside the noise, so a low overlap between pockets demonstrates
nothing at all.

What does work is comparing distributions. Pool every seed for each pocket and ask whether
molecules generated for the same pocket resemble each other more than molecules generated
for different pockets, using Tanimoto distance over Morgan fingerprints. The null
hypothesis -- the pocket label carries no information -- is tested directly by shuffling
the labels, so no distributional assumptions are needed.

Pass several seeds. One run per pocket cannot separate the pocket's effect from sampling.

Usage
-----
    python pipeline/compare_pockets.py receptor/src/test-info.csv receptor/gen_seed*.log

Note this measures only that generation responds to the pocket. It is not evidence that
any molecule binds anything.
"""
import argparse
import csv
import random
import statistics
import sys
from collections import defaultdict


def load_log(path, per):
    for line in open(path, errors='replace'):
        if line.startswith('H-'):
            parts = line.split('\t')
            if len(parts) >= 3:
                per[int(parts[0][2:])].append(parts[2].strip().replace(' ', ''))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('info', help='<split>-info.csv written by prepare_receptor.py')
    ap.add_argument('logs', nargs='+', help='one generation log per seed')
    ap.add_argument('--permutations', type=int, default=200)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed)

    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import Descriptors, rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')

    with open(a.info) as f:
        labels = list(csv.DictReader(f))

    raw = defaultdict(list)
    for path in a.logs:
        load_log(path, raw)
    if not raw:
        sys.exit('no H- lines found in the logs')

    mols, stats = {}, {}
    for sid, smis in raw.items():
        ok = [m for m in (Chem.MolFromSmiles(s) for s in smis) if m is not None]
        mols[sid] = ok
        stats[sid] = (len(smis), len(ok), len({Chem.MolToSmiles(m) for m in ok}),
                      sum(1 for m in ok if m.GetRingInfo().NumRings() > 0))

    def name(sid):
        if sid < len(labels):
            r = labels[sid]
            return f'{r.get("pdb_id", "?")} @ {float(r.get("center_x", 0)):.0f},' \
                   f'{float(r.get("center_y", 0)):.0f},{float(r.get("center_z", 0)):.0f}'
        return f'row {sid}'

    ids = sorted(mols)
    print(f'{len(a.logs)} log(s), {len(ids)} pocket(s)\n')
    print(f'{"pocket":<34}{"gen":>6}{"valid":>7}{"uniq":>6}{"ring":>6}'
          f'{"MW":>8}{"logP":>7}{"TPSA":>7}')
    for sid in ids:
        n, nv, nu, nr = stats[sid]
        ms = mols[sid]
        mean = lambda fn: statistics.mean(fn(m) for m in ms) if ms else float('nan')
        print(f'{name(sid):<34}{n:>6}{100 * nv / n:>6.0f}%{nu:>6}'
              f'{100 * nr / max(nv, 1):>5.0f}%{mean(Descriptors.MolWt):>8.1f}'
              f'{mean(Descriptors.MolLogP):>7.2f}{mean(Descriptors.TPSA):>7.1f}')

    if len(ids) < 2:
        return
    if len(a.logs) < 2:
        print('\nOnly one log given. Per-pocket numbers above are usable, but the test '
              'below needs several seeds to separate the pocket from sampling noise.')

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = {sid: [gen.GetFingerprint(m) for m in mols[sid]] for sid in ids}

    def mean_distance(A, B, same):
        total = count = 0.0
        for i, fp in enumerate(A):
            for j, sim in enumerate(DataStructs.BulkTanimotoSimilarity(fp, B)):
                if same and j <= i:
                    continue
                total += 1.0 - sim
                count += 1
        return total / count if count else 0.0

    def separation(groups, detail=False):
        keys = sorted(groups)
        within = [mean_distance(groups[k], groups[k], True) for k in keys if len(groups[k]) > 1]
        between = [mean_distance(groups[keys[i]], groups[keys[j]], False)
                   for i in range(len(keys)) for j in range(i + 1, len(keys))]
        w, b = statistics.mean(within), statistics.mean(between)
        return (b - w, w) if detail else b - w

    observed, within_spread = separation(fps, detail=True)
    pooled = [fp for sid in ids for fp in fps[sid]]
    sizes = [len(fps[sid]) for sid in ids]
    null = []
    for _ in range(a.permutations):
        random.shuffle(pooled)
        shuffled, off = {}, 0
        for sid, size in zip(ids, sizes):
            shuffled[sid] = pooled[off:off + size]
            off += size
        null.append(separation(shuffled))

    at_least = sum(1 for v in null if v >= observed)
    p = (at_least + 1) / (len(null) + 1)
    print(f'\nbetween-pocket minus within-pocket mean Tanimoto distance')
    print(f'  observed  {observed:+.5f}')
    print(f'  shuffled  {statistics.mean(null):+.5f} +/- {statistics.stdev(null):.5f}'
          f'   ({a.permutations} label permutations)')
    print(f'  p = {p:.4f}')
    # The raw separation is an absolute distance, so it cannot be compared between
    # decoding settings that differ in how spread out their output is to begin with.
    # Dividing by the within-pocket spread gives a figure that can be.
    print(f'  separation as a fraction of within-pocket spread: '
          f'{100 * observed / within_spread:.2f}%   (within-pocket mean {within_spread:.3f})')
    print('\n  ' + ('the pocket changes the distribution of generated molecules'
                    if p < 0.05 else
                    'no detectable effect of the pocket at this sample size'))


if __name__ == '__main__':
    main()
